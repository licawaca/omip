"""纯 PyTorch 内嵌 ByteDance High-Res Piano Transcription 引擎（MIT 代码 / CC BY 4.0 权重）。

权重署名：Qiuqiang Kong, Bochen Li, Xuchen Song, Yuan Wan, Yuxuan Wang,
"High-resolution Piano Transcription with Pedals by Regressing Onset and Offset Times"
(IEEE/ACM TASLP 2021)。

工程设计：
- 不引入上游 ``piano_transcription_inference`` / ``torchlibrosa`` / ``matplotlib`` 依赖，
  避免与 ``librosa>=0.10`` 产生冲突；
- 纯 PyTorch 实现 STFT（``conv_real`` / ``conv_imag``）与 Log-Mel 滤波器组（``melW``），
  完整兼容官方 ``CRNN_note_F1=0.9677_pedal_F1=0.9186.pth`` 权重；
- 物理键长与 CC64 延音踏板分离输出，供 ``Ensemble Pro`` 精确融合。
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

from ...config import bytedance_weight_path, torch_zip_integrity
from ...exceptions import ModelLoadError, TaskCancelled, TranscriptionError
from ...logging_setup import get_logger
from ..audio import decode_float
from ..gpu import empty_cache, is_gpu_device, is_oom_error, resolve_device
from ..midi_project import MidiControlChange, MidiNote, MidiProject, MidiTrack

log = get_logger("bytedance_hr")

SAMPLE_RATE = 16000
FRAMES_PER_SECOND = 100
CLASSES_NUM = 88
BEGIN_NOTE = 21
SEGMENT_SECONDS = 10.0
SEGMENT_SAMPLES = int(SAMPLE_RATE * SEGMENT_SECONDS)  # 160,000

ProgressCb = Callable[[float, str], None]
CancelCb = Callable[[], bool]


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def _mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    """Slaney-free HTK/librosa 兼容 Mel 滤波器矩阵，形状 ``(n_fft // 2 + 1, n_mels)``。"""
    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0.0, float(sr) / 2.0, n_freqs, endpoint=True)
    mels = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2, endpoint=True)
    mel_f = _mel_to_hz(mels)
    fdiff = np.diff(mel_f)
    ramps = mel_f[..., None] - fftfreqs[None, ...]
    weights = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        lower = -ramps[i] / max(fdiff[i], 1e-12)
        upper = ramps[i + 2] / max(fdiff[i + 1], 1e-12)
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / np.maximum(mel_f[2 : n_mels + 2] - mel_f[:n_mels], 1e-12)
    weights *= enorm[:, None]
    return weights.T.astype(np.float32)


class _STFT(nn.Module):
    """兼容 ``torchlibrosa.stft.STFT`` 权重名称的纯 PyTorch STFT 层。"""

    def __init__(self, n_fft: int = 2048, hop_length: int = 160, win_length: int = 2048) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        n_bins = n_fft // 2 + 1

        win = np.hanning(win_length + 1)[:-1].astype(np.float32)
        if win_length < n_fft:
            pad_l = (n_fft - win_length) // 2
            pad_r = n_fft - win_length - pad_l
            win = np.pad(win, (pad_l, pad_r))

        fourier_basis = np.fft.fft(np.eye(n_fft, dtype=np.float32))
        fourier_basis = fourier_basis[:n_bins]
        real_kernel = np.real(fourier_basis) * win[None, :]
        imag_kernel = np.imag(fourier_basis) * win[None, :]

        self.conv_real = nn.Conv1d(1, n_bins, n_fft, stride=hop_length, bias=False)
        self.conv_imag = nn.Conv1d(1, n_bins, n_fft, stride=hop_length, bias=False)
        self.conv_real.weight.data.copy_(torch.from_numpy(real_kernel[:, None, :]).float())
        self.conv_imag.weight.data.copy_(torch.from_numpy(imag_kernel[:, None, :]).float())
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L)
        pad = self.n_fft // 2
        x = F.pad(x.unsqueeze(1), (pad, pad), mode="reflect")
        real = self.conv_real(x).transpose(1, 2).unsqueeze(1)
        imag = self.conv_imag(x).transpose(1, 2).unsqueeze(1)
        return real, imag


class _Spectrogram(nn.Module):
    def __init__(self, n_fft: int = 2048, hop_length: int = 160, win_length: int = 2048) -> None:
        super().__init__()
        self.stft = _STFT(n_fft=n_fft, hop_length=hop_length, win_length=win_length)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        real, imag = self.stft(x)
        return real.square() + imag.square()


class _LogmelFilterBank(nn.Module):
    def __init__(
        self,
        sr: int = 16000,
        n_fft: int = 2048,
        n_mels: int = 229,
        fmin: float = 30.0,
        fmax: float = 8000.0,
        ref: float = 1.0,
        amin: float = 1e-10,
        top_db: float | None = 80.0,
    ) -> None:
        super().__init__()
        self.ref = float(ref)
        self.amin = float(amin)
        self.top_db = None if top_db is None else float(top_db)
        mel_w = _mel_filterbank(sr, n_fft, n_mels, fmin, fmax)
        self.register_buffer("melW", torch.from_numpy(mel_w).float())

    def forward(self, power_spec: torch.Tensor) -> torch.Tensor:
        # power_spec: (B, 1, T, F)
        mel = torch.matmul(power_spec, self.melW)
        log_spec = 10.0 * torch.log10(torch.clamp(mel, min=self.amin))
        log_spec -= 10.0 * math.log10(max(self.amin, self.ref))
        if self.top_db is not None:
            max_val = log_spec.amax(dim=(-2, -1), keepdim=True)
            log_spec = torch.maximum(log_spec, max_val - self.top_db)
        return log_spec


def _init_bn(bn: nn.BatchNorm2d) -> None:
    bn.bias.data.fill_(0.0)
    bn.weight.data.fill_(1.0)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, momentum: float = 0.01) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels, momentum=momentum)
        self.bn2 = nn.BatchNorm2d(out_channels, momentum=momentum)
        _init_bn(self.bn1)
        _init_bn(self.bn2)

    def forward(self, x: torch.Tensor, pool_size: tuple[int, int] = (2, 2), pool_type: str = "avg") -> torch.Tensor:
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        if pool_type == "avg":
            return F.avg_pool2d(x, kernel_size=pool_size)
        if pool_type == "max":
            return F.max_pool2d(x, kernel_size=pool_size)
        raise ValueError(f"不支持的池化类型：{pool_type}")


class AcousticModelCRnn8Dropout(nn.Module):
    def __init__(self, classes_num: int, midfeat: int, momentum: float = 0.01) -> None:
        super().__init__()
        self.conv_block1 = ConvBlock(1, 48, momentum=momentum)
        self.conv_block2 = ConvBlock(48, 64, momentum=momentum)
        self.conv_block3 = ConvBlock(64, 96, momentum=momentum)
        self.conv_block4 = ConvBlock(96, 128, momentum=momentum)

        self.fc5 = nn.Linear(midfeat, 768, bias=False)
        self.bn5 = nn.BatchNorm1d(768, momentum=momentum)
        _init_bn(self.bn5)

        self.gru = nn.GRU(input_size=768, hidden_size=256, num_layers=2, bias=True, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(512, classes_num, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, T, F)
        x = self.conv_block1(x, pool_size=(1, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block2(x, pool_size=(1, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block3(x, pool_size=(1, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block4(x, pool_size=(1, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)

        x = x.transpose(1, 2).flatten(2)
        x = F.relu(self.bn5(self.fc5(x).transpose(1, 2)).transpose(1, 2))
        x = F.dropout(x, p=0.5, training=self.training)
        x, _ = self.gru(x)
        x = F.dropout(x, p=0.5, training=self.training)
        return torch.sigmoid(self.fc(x))


class Regress_onset_offset_frame_velocity_CRNN(nn.Module):
    def __init__(self, frames_per_second: int = FRAMES_PER_SECOND, classes_num: int = CLASSES_NUM) -> None:
        super().__init__()
        sample_rate = SAMPLE_RATE
        window_size = 2048
        hop_size = sample_rate // frames_per_second
        mel_bins = 229
        fmin = 30.0
        fmax = float(sample_rate) / 2.0
        midfeat = 1792
        momentum = 0.01

        self.spectrogram_extractor = _Spectrogram(n_fft=window_size, hop_length=hop_size, win_length=window_size)
        self.logmel_extractor = _LogmelFilterBank(
            sr=sample_rate, n_fft=window_size, n_mels=mel_bins, fmin=fmin, fmax=fmax, ref=1.0, amin=1e-10, top_db=None
        )
        self.bn0 = nn.BatchNorm2d(mel_bins, momentum=momentum)
        _init_bn(self.bn0)

        self.frame_model = AcousticModelCRnn8Dropout(classes_num, midfeat, momentum=momentum)
        self.reg_onset_model = AcousticModelCRnn8Dropout(classes_num, midfeat, momentum=momentum)
        self.reg_offset_model = AcousticModelCRnn8Dropout(classes_num, midfeat, momentum=momentum)
        self.velocity_model = AcousticModelCRnn8Dropout(classes_num, midfeat, momentum=momentum)

        self.reg_onset_gru = nn.GRU(input_size=classes_num * 2, hidden_size=256, num_layers=1, bias=True, batch_first=True, bidirectional=True)
        self.reg_onset_fc = nn.Linear(512, classes_num, bias=True)

        self.frame_gru = nn.GRU(input_size=classes_num * 3, hidden_size=256, num_layers=1, bias=True, batch_first=True, bidirectional=True)
        self.frame_fc = nn.Linear(512, classes_num, bias=True)

    def forward(self, audio: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.spectrogram_extractor(audio)
        x = self.logmel_extractor(x)
        x = x.transpose(1, 3)
        x = self.bn0(x)
        x = x.transpose(1, 3)

        frame_output = self.frame_model(x)
        reg_onset_output = self.reg_onset_model(x)
        reg_offset_output = self.reg_offset_model(x)
        velocity_output = self.velocity_model(x)

        concat_onset = torch.cat((reg_onset_output, reg_onset_output * velocity_output.detach()), dim=2)
        x_onset, _ = self.reg_onset_gru(concat_onset)
        reg_onset_output = torch.sigmoid(self.reg_onset_fc(x_onset))

        concat_frame = torch.cat((frame_output, reg_onset_output.detach(), reg_offset_output.detach()), dim=2)
        x_frame, _ = self.frame_gru(concat_frame)
        frame_output = torch.sigmoid(self.frame_fc(x_frame))

        return {
            "reg_onset_output": reg_onset_output,
            "reg_offset_output": reg_offset_output,
            "frame_output": frame_output,
            "velocity_output": velocity_output,
        }


class Regress_pedal_CRNN(nn.Module):
    def __init__(self, frames_per_second: int = FRAMES_PER_SECOND, classes_num: int = CLASSES_NUM) -> None:
        super().__init__()
        sample_rate = SAMPLE_RATE
        window_size = 2048
        hop_size = sample_rate // frames_per_second
        mel_bins = 229
        fmin = 30.0
        fmax = float(sample_rate) / 2.0
        midfeat = 1792
        momentum = 0.01

        self.spectrogram_extractor = _Spectrogram(n_fft=window_size, hop_length=hop_size, win_length=window_size)
        self.logmel_extractor = _LogmelFilterBank(
            sr=sample_rate, n_fft=window_size, n_mels=mel_bins, fmin=fmin, fmax=fmax, ref=1.0, amin=1e-10, top_db=None
        )
        self.bn0 = nn.BatchNorm2d(mel_bins, momentum=momentum)
        _init_bn(self.bn0)

        self.reg_pedal_onset_model = AcousticModelCRnn8Dropout(1, midfeat, momentum=momentum)
        self.reg_pedal_offset_model = AcousticModelCRnn8Dropout(1, midfeat, momentum=momentum)
        self.reg_pedal_frame_model = AcousticModelCRnn8Dropout(1, midfeat, momentum=momentum)

    def forward(self, audio: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.spectrogram_extractor(audio)
        x = self.logmel_extractor(x)
        x = x.transpose(1, 3)
        x = self.bn0(x)
        x = x.transpose(1, 3)

        return {
            "reg_pedal_onset_output": self.reg_pedal_onset_model(x),
            "reg_pedal_offset_output": self.reg_pedal_offset_model(x),
            "pedal_frame_output": self.reg_pedal_frame_model(x),
        }


class NotePedalModel(nn.Module):
    """对齐 ByteDance ``Note_pedal``（含 ``note_model`` 与 ``pedal_model``）。"""

    def __init__(self, frames_per_second: int = FRAMES_PER_SECOND, classes_num: int = CLASSES_NUM) -> None:
        super().__init__()
        self.note_model = Regress_onset_offset_frame_velocity_CRNN(frames_per_second, classes_num)
        self.pedal_model = Regress_pedal_CRNN(frames_per_second, classes_num)

    def forward(self, audio: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.note_model(audio)
        out.update(self.pedal_model(audio))
        return out


def load_bytedance_model(weight_path: str | pathlib.Path, device: str = "cuda") -> NotePedalModel:
    ok, reason = torch_zip_integrity(weight_path)
    if not ok:
        raise ModelLoadError(f"ByteDance High-Res 权重不完整（{reason}）：{weight_path}")
    try:
        ckpt = torch.load(str(weight_path), map_location="cpu", weights_only=False)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        if not isinstance(sd, dict):
            raise ModelLoadError("ByteDance checkpoint 格式无效")
        model = NotePedalModel()
        if (
            "note_model" in sd
            and "pedal_model" in sd
            and isinstance(sd["note_model"], dict)
            and isinstance(sd["pedal_model"], dict)
        ):
            note_sd = {
                (k[7:] if k.startswith("module.") else k): v
                for k, v in sd["note_model"].items()
                if isinstance(v, torch.Tensor)
            }
            pedal_sd = {
                (k[7:] if k.startswith("module.") else k): v
                for k, v in sd["pedal_model"].items()
                if isinstance(v, torch.Tensor)
            }
            model.note_model.load_state_dict(note_sd, strict=True)
            model.pedal_model.load_state_dict(pedal_sd, strict=True)
        else:
            cleaned = {
                (k[7:] if k.startswith("module.") else k): v
                for k, v in sd.items()
                if isinstance(v, torch.Tensor)
            }
            model.load_state_dict(cleaned, strict=True)
        model.to(device)
        model.eval()
        return model
    except ModelLoadError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ModelLoadError(f"ByteDance High-Res 加载失败：{exc}") from exc


def _regression_note_decode(
    output_dict: dict[str, np.ndarray],
    *,
    frames_per_second: int = FRAMES_PER_SECOND,
    onset_threshold: float = 0.3,
    offset_threshold: float = 0.3,
    frame_threshold: float = 0.3,
    pedal_offset_threshold: float = 0.2,
    max_hold_seconds: float = 8.0,
) -> tuple[list[MidiNote], list[MidiControlChange]]:
    """Kong et al. 亚帧回归解码：生成物理键长音符与 CC64 延音踏板控制事件。"""
    reg_onset = output_dict["reg_onset_output"]
    reg_offset = output_dict["reg_offset_output"]
    frame_out = output_dict["frame_output"]
    vel_out = output_dict["velocity_output"]

    n_frames, n_pitches = frame_out.shape
    dt = 1.0 / float(frames_per_second)
    max_hold_frames = max(10, int(round(max_hold_seconds * frames_per_second)))
    short_cap_frames = max(4, int(round(0.45 * frames_per_second)))
    short_fallback_frames = max(3, int(round(0.25 * frames_per_second)))
    notes: list[MidiNote] = []

    for p in range(n_pitches):
        midi_pitch = BEGIN_NOTE + p
        onset_col = reg_onset[:, p]
        offset_col = reg_offset[:, p]
        frame_col = frame_out[:, p]
        vel_col = vel_out[:, p]

        # 局部极大值起音检测 + 亚帧线性偏移微调
        bgn_frames: list[int] = []
        for t in range(1, n_frames - 1):
            if onset_col[t] >= onset_threshold and onset_col[t] >= onset_col[t - 1] and onset_col[t] > onset_col[t + 1]:
                bgn_frames.append(t)

        # 若无明确局部极值但帧激活明显，也从上升沿补起音
        if not bgn_frames and float(frame_col.max()) >= 0.5:
            above = frame_col >= frame_threshold
            for t in range(1, n_frames):
                if above[t] and not above[t - 1]:
                    bgn_frames.append(t)

        for idx_b, bgn in enumerate(bgn_frames):
            next_bgn = bgn_frames[idx_b + 1] if idx_b + 1 < len(bgn_frames) else n_frames
            win_end = min(n_frames, bgn + 4)
            peak_frame = float(np.max(frame_col[bgn:win_end])) if win_end > bgn else 0.0

            # 过滤无帧支撑、无显著释放峰值且起音置信度偏低的噪声毛刺
            if peak_frame < 0.12 and float(onset_col[bgn]) < 0.45:
                off_lim = min(n_frames, bgn + 10)
                if float(np.max(offset_col[bgn:off_lim])) < offset_threshold:
                    continue

            # 亚帧偏移估计
            shift_on = 0.0
            if 1 <= bgn < n_frames - 1:
                denom = onset_col[bgn - 1] - 2.0 * onset_col[bgn] + onset_col[bgn + 1]
                if abs(denom) > 1e-6:
                    shift_on = max(-0.5, min(0.5, 0.5 * (onset_col[bgn - 1] - onset_col[bgn + 1]) / denom))
            start_sec = max(0.0, (bgn + shift_on) * dt)

            search_limit = min(next_bgn, n_frames, bgn + max_hold_frames)
            end_frame = min(n_frames - 1, bgn + 2)
            found_end = False

            if peak_frame >= frame_threshold:
                active_start = bgn
                for t in range(bgn, win_end):
                    if frame_col[t] >= frame_threshold:
                        active_start = t
                        break
                for t in range(active_start + 1, search_limit):
                    if offset_col[t] >= offset_threshold and (t + 1 >= n_frames or offset_col[t] >= offset_col[t + 1]):
                        end_frame = t
                        found_end = True
                        break
                    if frame_col[t] < frame_threshold:
                        end_frame = t
                        found_end = True
                        break
                if not found_end:
                    end_frame = max(bgn + 2, search_limit - 1)
            else:
                # 起音邻域 frame_col 全程未达阈值（高音/断奏/弱瞬态）：限定在短窗内找释放或衰减点，绝不拉到 next_bgn-1 造出几十秒死键
                short_limit = min(search_limit, bgn + short_cap_frames)
                decay_thresh = max(0.08, peak_frame * 0.5)
                for t in range(bgn + 1, short_limit):
                    if offset_col[t] >= offset_threshold and (t + 1 >= n_frames or offset_col[t] >= offset_col[t + 1]):
                        end_frame = t
                        found_end = True
                        break
                    if t >= bgn + 2 and frame_col[t] < decay_thresh:
                        end_frame = t
                        found_end = True
                        break
                if not found_end:
                    end_frame = max(bgn + 2, min(short_limit - 1, bgn + short_fallback_frames))

            end_sec = max(start_sec + 0.03, end_frame * dt)
            vel_norm = float(np.max(vel_col[max(0, bgn - 1) : min(n_frames, bgn + 2)]))
            vel = int(max(12, min(127, round(vel_norm * 127.0))))
            notes.append(MidiNote(start=start_sec, end=end_sec, pitch=midi_pitch, velocity=vel))

    # CC64 延音踏板解码
    ccs: list[MidiControlChange] = []
    pedal_onset = output_dict.get("reg_pedal_onset_output")
    pedal_offset = output_dict.get("reg_pedal_offset_output")
    pedal_frame = output_dict.get("pedal_frame_output")
    if pedal_frame is not None:
        pf = pedal_frame[:, 0]
        po = pedal_onset[:, 0] if pedal_onset is not None else pf
        pe = pedal_offset[:, 0] if pedal_offset is not None else (1.0 - pf)
        active = False
        for t in range(n_frames):
            is_down = pf[t] >= 0.5 or po[t] >= 0.4
            is_up = (not is_down and pf[t] < 0.35) or (active and pe[t] >= pedal_offset_threshold and pf[t] < 0.5)
            if not active and is_down:
                active = True
                ccs.append(MidiControlChange(time=t * dt, number=64, value=127))
            elif active and is_up:
                active = False
                ccs.append(MidiControlChange(time=t * dt, number=64, value=0))
        if active:
            ccs.append(MidiControlChange(time=n_frames * dt, number=64, value=0))

    return notes, ccs


class ByteDanceHrTranscriber:
    """ByteDance High-Res 钢琴转写器（纯 PyTorch 内嵌实现）。"""

    name = "ByteDance High-Res"
    key = "bytedance_hr"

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

        if progress_cb:
            progress_cb(0.02, "解码音频（16 kHz 单声道）")
        try:
            data, _sr = decode_float(src, sample_rate=SAMPLE_RATE, channels=1)
            audio = np.asarray(data[0] if data.ndim == 2 else data, dtype=np.float32)
        except Exception as exc:
            raise TranscriptionError(f"ByteDance 读取音频失败：{exc}") from exc

        if audio.size == 0:
            raise TranscriptionError(f"音频内容为空：{src.name}")

        device, _note = resolve_device(getattr(params, "device", "auto"))
        try:
            model = self._mm.load_bytedance_hr(device=device, progress=progress_cb)
        except ModelLoadError as exc:
            if is_gpu_device(device) and is_oom_error(exc):
                log.warning("ByteDance 加载显存不足，回退 CPU：%s", exc)
                self._mm.unload("bytedance_hr")
                empty_cache()
                device = "cpu"
                model = self._mm.load_bytedance_hr(device="cpu", progress=progress_cb)
            else:
                raise

        def _infer(run_model: NotePedalModel, run_dev: str) -> dict[str, np.ndarray]:
            total_len = int(audio.shape[0])
            seg_frames = int(round(SEGMENT_SECONDS * FRAMES_PER_SECOND))  # 1000
            hop_samples = SEGMENT_SAMPLES // 2  # 80,000 (5.0s, 50% 重叠)
            hop_frames = seg_frames // 2  # 500
            quarter_frames = seg_frames // 4  # 250
            target_frames = max(1, int(round(total_len * FRAMES_PER_SECOND / SAMPLE_RATE)))

            if total_len <= SEGMENT_SAMPLES:
                pad_tail = SEGMENT_SAMPLES - total_len
                padded = np.pad(audio, (0, pad_tail), mode="constant") if pad_tail > 0 else audio
                with torch.inference_mode():
                    if cancel_cb is not None and cancel_cb():
                        raise TaskCancelled("用户取消转写")
                    x = torch.from_numpy(np.ascontiguousarray(padded)).unsqueeze(0).to(device=run_dev, dtype=torch.float32)
                    res = run_model(x)
                    out = {
                        k: v[0, :seg_frames].detach().float().cpu().numpy()[:target_frames]
                        for k, v in res.items()
                    }
                    del x, res
                if progress_cb:
                    progress_cb(0.9, "ByteDance 转写中 1/1 段")
                return out

            rem = (total_len - SEGMENT_SAMPLES) % hop_samples
            pad_tail = (hop_samples - rem) % hop_samples
            padded = np.pad(audio, (0, pad_tail), mode="constant") if pad_tail > 0 else audio
            padded_len = int(padded.shape[0])
            n_segs = (padded_len - SEGMENT_SAMPLES) // hop_samples + 1
            total_padded_frames = (n_segs - 1) * hop_frames + seg_frames
            out_bufs: dict[str, np.ndarray] = {}

            with torch.inference_mode():
                for idx in range(n_segs):
                    if cancel_cb is not None and cancel_cb():
                        raise TaskCancelled("用户取消转写")
                    start_samp = idx * hop_samples
                    seg = padded[start_samp : start_samp + SEGMENT_SAMPLES]
                    x = torch.from_numpy(np.ascontiguousarray(seg)).unsqueeze(0).to(device=run_dev, dtype=torch.float32)
                    res = run_model(x)
                    base = idx * hop_frames
                    for k, v in res.items():
                        # 严格截取前 seg_frames=1000 帧（丢弃 reflect pad 多出的第 1001 帧），消除每 10s +10ms 累计漂移
                        arr = v[0, :seg_frames].detach().float().cpu().numpy()
                        if k not in out_bufs:
                            out_bufs[k] = np.zeros((total_padded_frames, *arr.shape[1:]), dtype=np.float32)
                        if idx == 0:
                            end_f = seg_frames - quarter_frames
                            out_bufs[k][:end_f] = arr[:end_f]
                        elif idx == n_segs - 1:
                            out_bufs[k][base + quarter_frames : base + seg_frames] = arr[quarter_frames:seg_frames]
                        else:
                            # 仅取远离 10s 切边的中心 5s 稳定区 [250:750)
                            out_bufs[k][base + quarter_frames : base + seg_frames - quarter_frames] = arr[
                                quarter_frames : seg_frames - quarter_frames
                            ]
                    del x, res
                    if progress_cb:
                        progress_cb(0.1 + 0.8 * ((idx + 1) / n_segs), f"ByteDance 转写中 {idx + 1}/{n_segs} 段")
            return {k: buf[:target_frames] for k, buf in out_bufs.items()}

        try:
            out_dict = _infer(model, device)
        except TaskCancelled:
            raise
        except Exception as exc:
            if is_gpu_device(device) and is_oom_error(exc):
                log.warning("ByteDance CUDA OOM，自动回退 CPU：%s", exc)
                model = None
                self._mm.unload("bytedance_hr")
                empty_cache()
                cpu_model = self._mm.load_bytedance_hr(device="cpu", progress=None)
                try:
                    out_dict = _infer(cpu_model, "cpu")
                except TaskCancelled:
                    raise
                except Exception as exc2:
                    raise TranscriptionError(f"ByteDance CPU 回退推理失败：{exc2}") from exc2
            else:
                raise TranscriptionError(f"ByteDance 推理失败：{exc}") from exc

        notes, ccs = _regression_note_decode(out_dict)
        track = MidiTrack(
            name="Acoustic Grand Piano",
            notes=notes,
            control_changes=ccs,
            program=0,
            source=self.key,
            color="#5b9dff",
        )
        track.sort()
        project = MidiProject(tracks=[track], name=out.stem)
        project.save(out)
        log.info("ByteDance High-Res 完成：%s → %d 音符, %d CC", src.name, project.note_count, len(ccs))
        if progress_cb:
            progress_cb(1.0, "转写完成")
        return project
