"""ADTOF Frame-RNN 鼓组专精转写引擎（纯 PyTorch 内嵌实现）。

参考上游开源实现（xavriley/ADTOF-pytorch / MZehren/ADTOF，CC BY-NC-SA 4.0 权重）：
- 严格对齐 ``adtof_frame_rnn_pytorch_weights.pth``（~3.6 MB）的网络层名与无 madmom 对数滤波组特征；
- 识别 5 类核心架子鼓组件（Kick 35 / Snare 38 / Tom 47 / Hi-Hat 42 / Cymbal 49）并输出标准 GM Channel 10 鼓轨。
"""

from __future__ import annotations

import pathlib
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...exceptions import ModelLoadError, TaskCancelled, TranscriptionError
from ...logging_setup import get_logger
from ..audio import decode_float
from ..gpu import empty_cache, is_gpu_device, is_oom_error, resolve_device
from ..midi_project import MidiNote, MidiProject, MidiTrack

log = get_logger("drum_adtof")

ProgressCb = Callable[[float, str], None]
CancelCb = Callable[[], bool]

_ADTOF_SAMPLE_RATE = 44100
_ADTOF_FPS = 100
_ADTOF_FRAME_SIZE = 2048

# 与官方 ADTOF-pytorch LABELS_5 及 FRAME_RNN_THRESHOLDS 保持 1:1 对齐
LABELS_5: tuple[int, ...] = (35, 38, 47, 42, 49)
FRAME_RNN_THRESHOLDS: tuple[float, ...] = (0.22, 0.24, 0.32, 0.22, 0.30)


class SamePadWidthMaxPool(nn.Module):
    """沿频率轴做与 Keras 'same' 对齐的 1x3 MaxPool。"""

    def __init__(self, kernel_width: int = 3, stride_width: int = 3) -> None:
        super().__init__()
        self.kernel_width = kernel_width
        self.stride_width = stride_width
        self.pool = nn.MaxPool2d(kernel_size=(1, kernel_width), stride=(1, stride_width), padding=(0, 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        freq = x.shape[-1]
        out_w = (freq + self.stride_width - 1) // self.stride_width
        pad_needed = max(0, (out_w - 1) * self.stride_width + self.kernel_width - freq)
        pad_left = pad_needed // 2
        pad_right = pad_needed - pad_left
        if pad_left or pad_right:
            x = F.pad(x, (pad_left, pad_right, 0, 0))
        return self.pool(x)


class ContextLayer(nn.Module):
    def __init__(self, context_frames: int) -> None:
        super().__init__()
        self.context_frames = context_frames

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _b, time_steps, _f = x.shape
        to_concat = []
        for offset in range(self.context_frames - 1):
            end_idx = time_steps - (self.context_frames - offset - 1)
            to_concat.append(x[:, offset:end_idx, :])
        to_concat.append(x[:, (self.context_frames - 1) :, :])
        return torch.cat(to_concat, dim=2)


class ADTOFFrameRNN(nn.Module):
    """与 ``adtof_frame_rnn_pytorch_weights.pth`` 严格对齐的 CNN + 3xBiGRU 架构。"""

    def __init__(
        self,
        n_bins: int = 168,
        n_channels: int = 1,
        conv_filters: Sequence[int] = (32, 64),
        gru_units: Sequence[int] = (60, 60, 60),
        context: int = 9,
        output_classes: int = 5,
        same_padding: bool = True,
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__()
        self.n_bins = n_bins
        self.n_channels = n_channels
        self.context = context
        self.same_padding = same_padding

        self.cnn_blocks = nn.ModuleList()
        in_ch = n_channels
        for filters in conv_filters:
            pad = 1 if same_padding else 0
            block = nn.Sequential(
                nn.Conv2d(in_ch, filters, kernel_size=3, padding=pad),
                nn.ReLU(),
                nn.BatchNorm2d(filters, eps=1e-3),
                nn.Conv2d(filters, filters, kernel_size=3, padding=pad),
                nn.ReLU(),
                nn.BatchNorm2d(filters, eps=1e-3),
                SamePadWidthMaxPool(kernel_width=3),
                nn.Dropout2d(dropout_rate),
            )
            self.cnn_blocks.append(block)
            in_ch = filters

        with torch.no_grad():
            dummy = torch.zeros(1, 1, 32, n_bins)
            for b in self.cnn_blocks:
                dummy = b(dummy)
            self.cnn_output_features = int(dummy.shape[1] * dummy.shape[3])

        cnn_rf = len(conv_filters) * 4 + 1
        context_frames = context - cnn_rf + 1 if context > 1 else 1
        if context_frames > 1:
            self.context_layer: ContextLayer | None = ContextLayer(context_frames)
            self.context_multiplier = context_frames
        else:
            self.context_layer = None
            self.context_multiplier = 1

        rnn_in = self.cnn_output_features * self.context_multiplier
        self.gru_layers = nn.ModuleList()
        for i, units in enumerate(gru_units):
            inp = rnn_in if i == 0 else gru_units[i - 1] * 2
            self.gru_layers.append(nn.GRU(inp, units, batch_first=True, bidirectional=True))

        self.output_layer = nn.Linear(gru_units[-1] * 2, output_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, time_steps, _freq, _ch = x.shape
        x = x.permute(0, 3, 1, 2)
        for block in self.cnn_blocks:
            x = block(x)
        x = x.permute(0, 2, 3, 1)
        x = x.reshape(batch_size, time_steps, x.shape[2] * x.shape[3])
        if self.context_layer is not None:
            x = self.context_layer(x)
        for gru in self.gru_layers:
            x, _ = gru(x)
        return torch.sigmoid(self.output_layer(x))


class AdtofAudioProcessor:
    """无 madmom 依赖的 ADTOF 对数滤波组频谱处理器。"""

    def __init__(
        self,
        sample_rate: int = _ADTOF_SAMPLE_RATE,
        fps: int = _ADTOF_FPS,
        frame_size: int = _ADTOF_FRAME_SIZE,
        bands_per_octave: int = 12,
        fmin: float = 20.0,
        fmax: float = 20000.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.fps = fps
        self.frame_size = frame_size
        self.hop_length = int(round(sample_rate / fps))
        self.n_fft = frame_size

        freqs: list[float] = []
        factor = 2.0 ** (1.0 / bands_per_octave)
        f = fmin
        while f <= fmax * (1.0 + 1e-12):
            freqs.append(f)
            f *= factor
        target_freqs = np.asarray(freqs, dtype=float)
        fft_freqs = np.fft.fftfreq(self.n_fft, 1.0 / sample_rate)[: self.n_fft // 2]

        bins = []
        last_bin = -1
        for tf in target_freqs:
            b = int(np.argmin(np.abs(fft_freqs - tf)))
            if b > last_bin:
                bins.append(b)
                last_bin = b
        bins_arr = np.asarray(bins, dtype=int)
        n_filters = len(bins_arr) - 2
        n_fft_bins = len(fft_freqs)
        fb = np.zeros((n_filters, n_fft_bins), dtype=np.float32)
        for i in range(n_filters):
            l_b, c_b, r_b = int(bins_arr[i]), int(bins_arr[i + 1]), int(bins_arr[i + 2])
            if r_b - l_b < 2:
                if 0 <= l_b < n_fft_bins:
                    fb[i, l_b] = 1.0
                continue
            if c_b > l_b:
                for b in range(l_b, c_b):
                    fb[i, b] = (b - l_b) / float(c_b - l_b)
            if 0 <= c_b < n_fft_bins:
                fb[i, c_b] = 1.0
            if r_b > c_b:
                for b in range(c_b + 1, min(r_b, n_fft_bins)):
                    fb[i, b] = (r_b - b) / float(r_b - c_b)
        sums = np.sum(fb, axis=1, keepdims=True)
        sums[sums == 0] = 1.0
        self.filterbank = (fb / sums).astype(np.float32, copy=False)
        self.n_bins = int(self.filterbank.shape[0])

    def process_mono(self, wav_44k: np.ndarray) -> np.ndarray:
        import librosa  # noqa: PLC0415

        stft = librosa.stft(
            np.asarray(wav_44k, dtype=np.float32).reshape(-1),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=np.hanning(self.n_fft).astype(np.float32),
            center=True,
            pad_mode="constant",
        )
        mag = np.abs(stft)[: self.n_fft // 2, :].astype(np.float32, copy=False)
        filtered = np.log10(1.0 + (self.filterbank @ mag)).astype(np.float32, copy=False)
        return filtered.T[:, :, np.newaxis]


class AdtofBundle:
    """已加载的 ADTOF 鼓组专精模型与处理器。"""

    def __init__(self, model: ADTOFFrameRNN, processor: AdtofAudioProcessor, device: str) -> None:
        self.model = model
        self.processor = processor
        self.device = device

    @torch.inference_mode()
    def predict_activations(self, mono_44k: np.ndarray, *, chunk_frames: int = 3000) -> np.ndarray:
        spec = self.processor.process_mono(mono_44k)  # (T, n_bins, 1)
        t_total = spec.shape[0]
        if t_total < 8:
            spec = np.pad(spec, ((0, 8 - t_total), (0, 0), (0, 0)), mode="edge")

        # 分段带前导上下文推理，避免极长音频下 BiGRU 占用过大显存
        ctx_pad = 8
        out_parts: list[np.ndarray] = []
        for s in range(0, t_total, chunk_frames):
            e = min(t_total, s + chunk_frames)
            w_s = max(0, s - ctx_pad)
            w_e = min(spec.shape[0], e + ctx_pad)
            seg = torch.from_numpy(np.ascontiguousarray(spec[w_s:w_e])).unsqueeze(0).to(
                device=self.device, dtype=torch.float32
            )
            pred = self.model(seg).squeeze(0).detach().float().cpu().numpy()  # (T', 5)
            # ContextLayer(context_frames=5) 在时间尾端/首端缩短了 4 帧，取中心切片对齐
            trim_left = max(0, s - w_s)
            need = e - s
            if trim_left + need <= pred.shape[0]:
                out_parts.append(pred[trim_left : trim_left + need])
            else:
                avail = pred[trim_left:]
                if avail.shape[0] < need:
                    avail = np.pad(avail, ((0, need - avail.shape[0]), (0, 0)), mode="edge")
                out_parts.append(avail[:need])
        return np.concatenate(out_parts, axis=0) if out_parts else np.zeros((0, 5), dtype=np.float32)


def load_adtof_model(weight_path: str | pathlib.Path, device: str = "cpu") -> AdtofBundle:
    """加载 ``adtof_frame_rnn_pytorch_weights.pth`` 并适配标准 ``nn.GRU``。"""
    p = pathlib.Path(weight_path)
    if not p.is_file():
        raise ModelLoadError(f"ADTOF 鼓组模型权重不存在：{p}")
    try:
        proc = AdtofAudioProcessor()
        model = ADTOFFrameRNN(n_bins=proc.n_bins)
        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        raw_sd = ckpt["model_weights"] if isinstance(ckpt, dict) and "model_weights" in ckpt else ckpt
        remapped: dict[str, Any] = {}
        for k, v in raw_sd.items():
            # 兼容 KerasGRUCell 别名 (gru_layers.i.fw.weight_ih -> gru_layers.i.weight_ih_l0)
            nk = k
            if ".fw." in nk:
                nk = nk.replace(".fw.", ".") + "_l0"
            elif ".bw." in nk:
                nk = nk.replace(".bw.", ".") + "_l0_reverse"
            remapped[nk] = v
        model.load_state_dict(remapped, strict=False)
        model.to(device)
        model.eval()
        return AdtofBundle(model=model, processor=proc, device=device)
    except Exception as exc:  # noqa: BLE001
        raise ModelLoadError(f"ADTOF 鼓组模型加载失败：{exc}") from exc


def pick_drum_notes_from_activations(
    activations: np.ndarray,
    *,
    thresholds: Sequence[float] = FRAME_RNN_THRESHOLDS,
    labels: Sequence[int] = LABELS_5,
    fps: int = _ADTOF_FPS,
    pre_avg_sec: float = 0.1,
    post_avg_sec: float = 0.01,
    pre_max_sec: float = 0.02,
    post_max_sec: float = 0.01,
    combine_sec: float = 0.035,
) -> list[MidiNote]:
    """从 5 通道鼓点激活曲线拾取峰值并转为 GM 鼓 MIDI 音符。"""
    act = np.asarray(activations, dtype=np.float32)
    if act.ndim != 2 or act.shape[0] == 0 or act.shape[1] != len(labels):
        return []

    pre_a = int(round(pre_avg_sec * fps))
    post_a = int(round(post_avg_sec * fps))
    pre_m = int(round(pre_max_sec * fps))
    post_m = int(round(post_max_sec * fps))
    comb_f = max(1, int(round(combine_sec * fps)))

    notes: list[MidiNote] = []
    for col_idx, (pitch, thresh) in enumerate(zip(labels, thresholds)):
        col = act[:, col_idx]
        if pre_a > 0 or post_a > 0:
            kern = np.ones(pre_a + 1 + post_a, dtype=np.float32)
            kern /= kern.size
            avg = np.convolve(np.pad(col, (pre_a, post_a), mode="edge"), kern, mode="valid")
            proc = np.maximum(0.0, col - avg)
        else:
            proc = col

        if pre_m > 0 or post_m > 0:
            padded = np.pad(proc, (pre_m, post_m), mode="edge")
            win_max = np.stack([padded[k : k + len(proc)] for k in range(pre_m + 1 + post_m)], axis=0).max(axis=0)
            peaks = np.where((proc >= win_max) & (proc >= float(thresh)))[0]
        else:
            peaks = np.where(proc >= float(thresh))[0]

        if peaks.size == 0:
            continue

        groups: list[list[int]] = [[int(peaks[0])]]
        for p_idx in peaks[1:]:
            if int(p_idx) - groups[-1][-1] <= comb_f:
                groups[-1].append(int(p_idx))
            else:
                groups.append([int(p_idx)])
        for grp in groups:
            best = max(grp, key=lambda idx: float(proc[idx]))
            t0 = best / float(fps)
            strength = float(col[best])
            vel = max(48, min(124, int(round(62.0 + min(1.0, strength) * 58.0))))
            notes.append(MidiNote(start=round(t0, 4), end=round(t0 + 0.09, 4), pitch=int(pitch), velocity=vel))

    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


class AdtofDrumTranscriber:
    """ADTOF Frame-RNN 鼓组专精转写器（输出 GM Channel 10 标准鼓轨）。"""

    name = "ADTOF 鼓组专精"
    key = "drum_adtof"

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
            progress_cb(0.05, "解码 44.1kHz 鼓组音频（ADTOF）")
        wav, _sr = decode_float(src, sample_rate=_ADTOF_SAMPLE_RATE, channels=1)
        mono = wav[0] if wav.ndim > 1 else wav
        if mono.size == 0:
            raise TranscriptionError(f"解码后的音频为空：{src.name}")

        if progress_cb:
            progress_cb(0.22, "加载 ADTOF Frame-RNN 鼓组模型")
        bundle = self._mm.load_adtof(device=device, progress=progress_cb)
        if cancel_cb is not None and cancel_cb():
            raise TaskCancelled("用户取消转写")

        if progress_cb:
            progress_cb(0.50, "识别底鼓/军鼓/踩镲/桶鼓/吊镲...")
        try:
            acts = bundle.predict_activations(mono)
        except Exception as exc:  # noqa: BLE001
            if is_gpu_device(device) and is_oom_error(exc):
                log.warning("ADTOF CUDA OOM，自动回退 CPU：%s", exc)
                self._mm.unload(self.key)
                empty_cache()
                bundle = self._mm.load_adtof(device="cpu", progress=None)
                acts = bundle.predict_activations(mono)
            else:
                raise TranscriptionError(f"ADTOF 推理失败：{exc}") from exc

        if progress_cb:
            progress_cb(0.85, "拾取鼓点峰值生成 GM 鼓轨...")
        notes = pick_drum_notes_from_activations(acts)
        tempo = float(getattr(params, "midi_tempo", 120.0) or 120.0)
        proj = MidiProject(
            name=out.stem,
            tempo=tempo,
            tracks=[
                MidiTrack(
                    name="Drums (ADTOF)",
                    program=0,
                    is_drum=True,
                    source=self.key,
                    color="#e87979",
                    notes=notes,
                )
            ],
        )
        proj.save(out)
        if progress_cb:
            progress_cb(1.0, f"ADTOF 鼓组转写完成（{proj.note_count} 击）")
        log.info("ADTOF 完成：%s → %d 鼓点", src.name, proj.note_count)
        return proj
