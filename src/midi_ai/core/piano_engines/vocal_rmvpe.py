"""RMVPE 人声主旋律专精转写引擎（纯 PyTorch 内嵌 E2E DeepUnet + BiGRU）。

参考上游开源架构（Dream-High/RMVPE & RVC/Applio，MIT）：
- 严格对齐 ``rmvpe.pt``（~181 MB）的层名与 16kHz / 128-bin Mel 提取；
- 对提取出的 F0 曲线进行中值平滑、有声片段切分与起音斜率分音，输出干净的单声部人声旋律 MIDI。
"""

from __future__ import annotations

import math
import os
import pathlib
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...exceptions import ModelLoadError, TaskCancelled, TranscriptionError
from ...logging_setup import get_logger
from ..audio import decode_float
from ..gpu import empty_cache, is_gpu_device, is_oom_error, resolve_device
from ..midi_project import MidiNote, MidiProject, MidiTrack

log = get_logger("vocal_rmvpe")

ProgressCb = Callable[[float, str], None]
CancelCb = Callable[[], bool]

_RMVPE_SAMPLE_RATE = 16000
_RMVPE_HOP = 160
_N_MELS = 128
_N_CLASS = 360


class ConvBlockRes(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, momentum: float = 0.01) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, (1, 1))
            self.is_shortcut = True
        else:
            self.is_shortcut = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_shortcut:
            return self.conv(x) + self.shortcut(x)
        return self.conv(x) + x


class ResEncoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int] | None,
        n_blocks: int = 1,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.n_blocks = n_blocks
        self.conv = nn.ModuleList([ConvBlockRes(in_channels, out_channels, momentum)])
        for _ in range(n_blocks - 1):
            self.conv.append(ConvBlockRes(out_channels, out_channels, momentum))
        self.kernel_size = kernel_size
        if kernel_size is not None:
            self.pool = nn.AvgPool2d(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> Any:
        for i in range(self.n_blocks):
            x = self.conv[i](x)
        if self.kernel_size is not None:
            return x, self.pool(x)
        return x


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        in_size: int,
        n_encoders: int,
        kernel_size: tuple[int, int],
        n_blocks: int,
        out_channels: int = 16,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.n_encoders = n_encoders
        self.bn = nn.BatchNorm2d(in_channels, momentum=momentum)
        self.layers = nn.ModuleList()
        for _ in range(self.n_encoders):
            self.layers.append(ResEncoderBlock(in_channels, out_channels, kernel_size, n_blocks, momentum))
            in_channels = out_channels
            out_channels *= 2
            in_size //= 2
        self.out_size = in_size
        self.out_channel = out_channels

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        concat_tensors: list[torch.Tensor] = []
        x = self.bn(x)
        for i in range(self.n_encoders):
            t, x = self.layers[i](x)
            concat_tensors.append(t)
        return x, concat_tensors


class Intermediate(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_inters: int,
        n_blocks: int,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.n_inters = n_inters
        self.layers = nn.ModuleList([ResEncoderBlock(in_channels, out_channels, None, n_blocks, momentum)])
        for _ in range(self.n_inters - 1):
            self.layers.append(ResEncoderBlock(out_channels, out_channels, None, n_blocks, momentum))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i in range(self.n_inters):
            x = self.layers[i](x)
        return x


class ResDecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int],
        n_blocks: int = 1,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        out_padding = (0, 1) if stride == (1, 2) else (1, 1)
        self.n_blocks = n_blocks
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=(3, 3),
                stride=stride,
                padding=(1, 1),
                output_padding=out_padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        self.conv2 = nn.ModuleList([ConvBlockRes(out_channels * 2, out_channels, momentum)])
        for _ in range(n_blocks - 1):
            self.conv2.append(ConvBlockRes(out_channels, out_channels, momentum))

    def forward(self, x: torch.Tensor, concat_tensor: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = torch.cat((x, concat_tensor), dim=1)
        for i in range(self.n_blocks):
            x = self.conv2[i](x)
        return x


class Decoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        n_decoders: int,
        stride: tuple[int, int],
        n_blocks: int,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.n_decoders = n_decoders
        for _ in range(self.n_decoders):
            out_channels = in_channels // 2
            self.layers.append(ResDecoderBlock(in_channels, out_channels, stride, n_blocks, momentum))
            in_channels = out_channels

    def forward(self, x: torch.Tensor, concat_tensors: list[torch.Tensor]) -> torch.Tensor:
        for i in range(self.n_decoders):
            x = self.layers[i](x, concat_tensors[-1 - i])
        return x


class DeepUnet(nn.Module):
    def __init__(
        self,
        kernel_size: tuple[int, int],
        n_blocks: int,
        en_de_layers: int = 5,
        inter_layers: int = 4,
        in_channels: int = 1,
        en_out_channels: int = 16,
    ) -> None:
        super().__init__()
        self.encoder = Encoder(in_channels, 128, en_de_layers, kernel_size, n_blocks, en_out_channels)
        self.intermediate = Intermediate(
            self.encoder.out_channel // 2, self.encoder.out_channel, inter_layers, n_blocks
        )
        self.decoder = Decoder(self.encoder.out_channel, en_de_layers, kernel_size, n_blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, concat_tensors = self.encoder(x)
        x = self.intermediate(x)
        return self.decoder(x, concat_tensors)


class BiGRU(nn.Module):
    def __init__(self, input_features: int, hidden_features: int, num_layers: int) -> None:
        super().__init__()
        self.gru = nn.GRU(input_features, hidden_features, num_layers=num_layers, batch_first=True, bidirectional=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gru(x)[0]


class E2E(nn.Module):
    """官方 RMVPE ``E2E(4, 1, (2, 2))`` 模型骨架。"""

    def __init__(
        self,
        n_blocks: int = 4,
        n_gru: int = 1,
        kernel_size: tuple[int, int] = (2, 2),
        en_de_layers: int = 5,
        inter_layers: int = 4,
        in_channels: int = 1,
        en_out_channels: int = 16,
    ) -> None:
        super().__init__()
        self.unet = DeepUnet(kernel_size, n_blocks, en_de_layers, inter_layers, in_channels, en_out_channels)
        self.cnn = nn.Conv2d(en_out_channels, 3, (3, 3), padding=(1, 1))
        if n_gru:
            self.fc = nn.Sequential(
                BiGRU(3 * _N_MELS, 256, n_gru),
                nn.Linear(512, _N_CLASS),
                nn.Dropout(0.25),
                nn.Sigmoid(),
            )
        else:
            self.fc = nn.Sequential(nn.Linear(3 * _N_MELS, _N_CLASS), nn.Dropout(0.25), nn.Sigmoid())

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        mel = mel.transpose(-1, -2).unsqueeze(1)
        x = self.cnn(self.unet(mel)).transpose(1, 2).flatten(-2)
        return self.fc(x)


class MelSpectrogram(nn.Module):
    def __init__(
        self,
        n_mel_channels: int = _N_MELS,
        sample_rate: int = _RMVPE_SAMPLE_RATE,
        win_length: int = 1024,
        hop_length: int = _RMVPE_HOP,
        n_fft: int = 1024,
        mel_fmin: float = 30.0,
        mel_fmax: float = 8000.0,
        clamp: float = 1e-5,
    ) -> None:
        super().__init__()
        from librosa.filters import mel as librosa_mel  # noqa: PLC0415

        mel_basis = librosa_mel(
            sr=sample_rate,
            n_fft=n_fft,
            n_mels=n_mel_channels,
            fmin=mel_fmin,
            fmax=mel_fmax,
            htk=True,
        )
        self.register_buffer("mel_basis", torch.from_numpy(mel_basis).float())
        self.register_buffer("window", torch.hann_window(win_length).float())
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.clamp = clamp

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        fft = torch.stft(
            audio.float(),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            return_complex=True,
        )
        mag = torch.sqrt(fft.real.pow(2) + fft.imag.pow(2) + 1e-12)
        mel_out = torch.matmul(self.mel_basis, mag)
        return torch.log(torch.clamp(mel_out, min=self.clamp))


class RmvpeBundle:
    """已加载的 RMVPE 人声主旋律 F0 推理器。"""

    def __init__(self, model: E2E, mel_extractor: MelSpectrogram, device: str) -> None:
        self.model = model
        self.mel_extractor = mel_extractor
        self.device = device
        cents = 20.0 * np.arange(_N_CLASS, dtype=np.float64) + 1997.3794084376191
        self.cents_mapping = np.pad(cents, (4, 4))

    @torch.inference_mode()
    def infer_f0(
        self,
        audio_16k: np.ndarray,
        *,
        thred: float = 0.03,
        chunk_seconds: float = 12.0,
    ) -> np.ndarray:
        wav = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if wav.size == 0:
            return np.zeros(0, dtype=np.float32)

        chunk_frames = max(64, int(chunk_seconds * _RMVPE_SAMPLE_RATE) // _RMVPE_HOP)
        if wav.size <= chunk_frames * _RMVPE_HOP:
            return self._infer_window(wav, thred=thred)

        context = max(1, _RMVPE_SAMPLE_RATE // _RMVPE_HOP)
        frame_count = wav.size // _RMVPE_HOP + 1
        out = np.zeros(frame_count, dtype=np.float32)
        for start in range(0, frame_count - 1, chunk_frames):
            end = min(start + chunk_frames, frame_count - 1)
            if end == frame_count - 1:
                end = frame_count
            left = max(0, start - context)
            right = min(wav.size, (end + context) * _RMVPE_HOP)
            vals = self._infer_window(wav[left * _RMVPE_HOP : right], thred=thred)
            offset = start - left
            take = min(end - start, max(0, vals.size - offset))
            if take > 0:
                out[start : start + take] = vals[offset : offset + take]
        return out

    @torch.inference_mode()
    def _infer_window(self, audio_win: np.ndarray, *, thred: float = 0.03) -> np.ndarray:
        t_wav = torch.from_numpy(np.ascontiguousarray(audio_win)).to(device=self.device, dtype=torch.float32).unsqueeze(0)
        mel = self.mel_extractor(t_wav)
        n_frames = mel.shape[-1]
        pad_len = (32 - (n_frames % 32)) % 32
        if pad_len > 0:
            mel = F.pad(mel, (0, pad_len), mode="reflect" if n_frames > pad_len else "constant")
        hidden = self.model(mel)[:, :n_frames].squeeze(0).detach().float().cpu().numpy()

        center = np.argmax(hidden, axis=1)
        sal = np.pad(hidden, ((0, 0), (4, 4)))
        c_idx = center + 4
        offsets = np.arange(-4, 5)
        idx = c_idx[:, None] + offsets[None, :]
        local_sal = sal[np.arange(sal.shape[0])[:, None], idx]
        w_sum = np.maximum(np.sum(local_sal, axis=1), 1e-8)
        cents_pred = np.sum(local_sal * self.cents_mapping[idx], axis=1) / w_sum
        maxx = np.max(sal, axis=1)
        cents_pred[maxx <= thred] = 0.0
        f0 = 10.0 * (2.0 ** (cents_pred / 1200.0))
        f0[cents_pred <= 0.0] = 0.0
        return f0.astype(np.float32, copy=False)


def load_rmvpe_model(weight_path: str | pathlib.Path, device: str = "cpu") -> RmvpeBundle:
    """加载 ``rmvpe.pt`` 权重并实例化 ``E2E(4, 1, (2, 2))``。"""
    p = pathlib.Path(weight_path)
    if not p.is_file():
        raise ModelLoadError(f"RMVPE 模型权重不存在：{p}")
    try:
        model = E2E(4, 1, (2, 2))
        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(sd, strict=True)
        model.to(device)
        model.eval()
        mel_ext = MelSpectrogram().to(device)
        return RmvpeBundle(model=model, mel_extractor=mel_ext, device=device)
    except Exception as exc:  # noqa: BLE001
        raise ModelLoadError(f"RMVPE 模型加载失败：{exc}") from exc


def f0_to_vocal_notes(
    f0_hz: np.ndarray,
    wav_16k: np.ndarray | None = None,
    *,
    hop_sec: float = _RMVPE_HOP / float(_RMVPE_SAMPLE_RATE),
    min_note_sec: float = 0.06,
    max_gap_sec: float = 0.04,
) -> list[MidiNote]:
    """将 10ms 步长的 F0 序列中值平滑、消除短暂颤音波动并切分为单声部人声 MIDI 音符。"""
    f0 = np.asarray(f0_hz, dtype=np.float64).reshape(-1)
    if f0.size == 0:
        return []

    midi_float = np.zeros_like(f0)
    voiced = f0 > 45.0
    midi_float[voiced] = 69.0 + 12.0 * np.log2(f0[voiced] / 440.0)

    # 5 帧有声中值平滑，抑制滑音与单帧八度毛刺
    smoothed = midi_float.copy()
    for i in range(f0.size):
        if not voiced[i]:
            continue
        win = midi_float[max(0, i - 2) : min(f0.size, i + 3)]
        valid = win[win > 0]
        if valid.size:
            smoothed[i] = float(np.median(valid))

    # 弥合 <= max_gap_sec 的极短无声缝隙（如辅音瞬态）
    gap_frames = max(0, int(round(max_gap_sec / hop_sec)))
    if gap_frames > 0:
        idx = 0
        while idx < smoothed.size:
            if smoothed[idx] > 0:
                idx += 1
                continue
            j = idx
            while j < smoothed.size and smoothed[j] <= 0:
                j += 1
            if idx > 0 and j < smoothed.size and (j - idx) <= gap_frames:
                if abs(smoothed[idx - 1] - smoothed[j]) <= 0.8:
                    smoothed[idx:j] = 0.5 * (smoothed[idx - 1] + smoothed[j])
            idx = j

    # 按半音跃迁切分连续音符，结合帧 RMS 估算自然力度
    frame_rms: np.ndarray | None = None
    if wav_16k is not None and wav_16k.size >= _RMVPE_HOP:
        w = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        rms_list = []
        for fi in range(smoothed.size):
            c = fi * _RMVPE_HOP
            seg = w[max(0, c - 160) : min(w.size, c + 160)]
            rms_list.append(float(np.sqrt(np.mean(seg * seg))) if seg.size else 0.0)
        frame_rms = np.asarray(rms_list, dtype=np.float32)

    notes: list[MidiNote] = []
    cur_start: int | None = None
    cur_pitches: list[float] = []

    def _flush(end_idx: int) -> None:
        if cur_start is None or not cur_pitches:
            return
        dur = (end_idx - cur_start) * hop_sec
        if dur < min_note_sec:
            return
        pitch = int(round(float(np.median(cur_pitches))))
        if not (24 <= pitch <= 108):
            return
        vel = 88
        if frame_rms is not None and end_idx > cur_start:
            seg_r = float(np.max(frame_rms[cur_start:end_idx]))
            vel = max(32, min(122, int(round(45.0 + min(1.0, seg_r * 3.8) * 75.0))))
        notes.append(
            MidiNote(
                start=round(cur_start * hop_sec, 4),
                end=round(end_idx * hop_sec, 4),
                pitch=pitch,
                velocity=vel,
            )
        )

    for i in range(smoothed.size):
        val = smoothed[i]
        if val <= 0.0:
            _flush(i)
            cur_start = None
            cur_pitches = []
            continue
        if cur_start is None:
            cur_start = i
            cur_pitches = [val]
            continue
        cur_med = float(np.median(cur_pitches[-min(len(cur_pitches), 8) :]))
        if abs(val - cur_med) >= 0.72:
            _flush(i)
            cur_start = i
            cur_pitches = [val]
        else:
            cur_pitches.append(val)
    _flush(smoothed.size)
    return notes


class RmvpeVocalTranscriber:
    """RMVPE 人声主旋律专精转写器（建议输入分离后的 vocals 轨）。"""

    name = "RMVPE 人声主旋律专精"
    key = "vocal_rmvpe"

    def __init__(self, model_manager: Any = None) -> None:
        from ..model_manager import default_model_manager  # noqa: PLC0415

        self._mm = model_manager or default_model_manager()

    def transcribe(
        self,
        audio_path: str | pathlib.Path,
        out_path: str | pathlib.Path,
        params: Any,
        progress_cb: ProgressCb | None = None,
        cancel_cb: CancelCb | None = None,
    ) -> MidiProject:
        src = pathlib.Path(audio_path)
        if not src.exists():
            raise TranscriptionError(f"音频不存在：{src}")
        out = pathlib.Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if cancel_cb is not None and cancel_cb():
            raise TaskCancelled("用户取消转写")

        device, _ = resolve_device(getattr(params, "device", "auto"))
        if progress_cb:
            progress_cb(0.05, "解码 16kHz 音频（RMVPE）")
        wav, _sr = decode_float(src, sample_rate=_RMVPE_SAMPLE_RATE, channels=1)
        mono = wav[0] if wav.ndim > 1 else wav
        if mono.size == 0:
            raise TranscriptionError(f"解码后的音频为空：{src.name}")

        if progress_cb:
            progress_cb(0.2, "加载 RMVPE 人声 F0 模型")
        bundle = self._mm.load_rmvpe(device=device, progress=progress_cb)
        if cancel_cb is not None and cancel_cb():
            raise TaskCancelled("用户取消转写")

        if progress_cb:
            progress_cb(0.45, "提取人声高精 F0 基频曲线...")
        try:
            f0 = bundle.infer_f0(mono, thred=0.03)
        except Exception as exc:  # noqa: BLE001
            if is_gpu_device(device) and is_oom_error(exc):
                log.warning("RMVPE CUDA OOM，自动回退 CPU：%s", exc)
                self._mm.unload(self.key)
                empty_cache()
                bundle = self._mm.load_rmvpe(device="cpu", progress=None)
                f0 = bundle.infer_f0(mono, thred=0.03)
            else:
                raise TranscriptionError(f"RMVPE 推理失败：{exc}") from exc

        if progress_cb:
            progress_cb(0.85, "切分人声旋律 MIDI 音符...")
        notes = f0_to_vocal_notes(f0, mono)
        tempo = float(getattr(params, "midi_tempo", 120.0) or 120.0)
        proj = MidiProject(
            name=out.stem,
            tempo=tempo,
            tracks=[
                MidiTrack(
                    name="Vocals (RMVPE)",
                    program=52,  # Choir Aahs / Lead Vocal friendly GM
                    is_drum=False,
                    source=self.key,
                    color="#fb923c",
                    notes=notes,
                )
            ],
        )
        proj.save(out)
        if progress_cb:
            progress_cb(1.0, f"RMVPE 转写完成（{proj.note_count} 音符）")
        log.info("RMVPE 完成：%s → %d 音符", src.name, proj.note_count)
        return proj
