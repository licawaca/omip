"""Aria-AMT 双分辨率 512 维 Log-Mel 特征提取与无 ffmpeg 音频切片。

与 EleutherAI/aria-amt ``amt/audio.py`` 与 ``amt/data.py`` 的推理数值语义严格一致：
- 采样率 16000 Hz、30 秒窗口（480,000 采样点）、10 秒步长（stride_factor=3）；
- 大窗 STFT（n_fft=2048, hop=160, 384 Mel, 30–8000 Hz）拼接
  小窗 STFT（n_fft=800, hop=160, 128 Mel, 30–4000 Hz）→ 512 × 3000 特征；
- 切片直接基于 float32 波形数组完成，不依赖 ``torchaudio.io.StreamReader`` / ffmpeg。
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

SAMPLE_RATE = 16000
HOP_LENGTH = 160
CHUNK_LENGTH = 30
STRIDE_FACTOR = 3
N_SAMPLES = CHUNK_LENGTH * SAMPLE_RATE  # 480,000
N_FRAMES = N_SAMPLES // HOP_LENGTH  # 3,000
STRIDE_SAMPLES = N_SAMPLES // STRIDE_FACTOR  # 160,000 (10s)


def slice_audio_segments(
    wav: np.ndarray | torch.Tensor,
    *,
    stride_factor: int = STRIDE_FACTOR,
    pad_last: bool = True,
) -> list[torch.Tensor]:
    """将 16 kHz 单声道波形按 30s 窗口 + 10s 步长切分为与上游一致的片段列表。"""
    if int(stride_factor) < 1:
        raise ValueError(f"非法步长因子：{stride_factor}")
    chunk_samples = N_SAMPLES
    stride_samples = chunk_samples // int(stride_factor)
    if stride_samples <= 0 or chunk_samples % stride_samples != 0:
        raise ValueError(f"非法步长因子：{stride_factor}")

    if isinstance(wav, np.ndarray):
        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim > 2:
            raise ValueError(f"不支持超过 2 维的音频数组：{arr.shape}")
        if arr.ndim == 2:
            axis = 0 if (arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]) else 1
            arr = arr.mean(axis=axis)
        tensor = torch.from_numpy(np.ascontiguousarray(arr))
    else:
        tensor = wav.detach().to(dtype=torch.float32, device="cpu")
        if tensor.ndim > 2:
            raise ValueError(f"不支持超过 2 维的音频张量：{tuple(tensor.shape)}")
        if tensor.ndim == 2:
            dim = 0 if (tensor.shape[0] <= 8 and tensor.shape[1] > tensor.shape[0]) else -1
            tensor = tensor.mean(dim=dim)

    total = int(tensor.shape[0])
    if total == 0:
        return []

    if total <= chunk_samples:
        if pad_last:
            segs = [
                F.pad(tensor, (0, chunk_samples - total), value=0.0)
                if total < chunk_samples
                else tensor
            ]
            # 20s..30s 音频只切片 1 次会在 _update_seq_end_idxs_(>=20s) 截断，需补滑窗尾段覆盖 20-30s
            if total > (chunk_samples - stride_samples):
                tail = tensor[stride_samples:]
                segs.append(
                    F.pad(tail, (0, chunk_samples - tail.shape[0]), mode="constant", value=0.0)
                )
            return segs
        return [tensor]

    segments: list[torch.Tensor] = []
    buffer = torch.empty((0,), dtype=torch.float32)
    pos = 0
    while pos < total:
        seg_chunk = tensor[pos : pos + stride_samples]
        pos += stride_samples
        if seg_chunk.shape[0] < stride_samples:
            seg_chunk = F.pad(
                seg_chunk,
                (0, stride_samples - seg_chunk.shape[0]),
                mode="constant",
                value=0.0,
            )
        if buffer.shape[0] < chunk_samples:
            buffer = torch.cat((buffer, seg_chunk), dim=0)
        else:
            buffer = torch.cat((buffer[stride_samples:], seg_chunk), dim=0)

        if buffer.shape[0] == chunk_samples:
            segments.append(buffer)

    if pad_last and buffer.shape[0] > stride_samples:
        tail = buffer[stride_samples:]
        segments.append(
            F.pad(tail, (0, chunk_samples - tail.shape[0]), mode="constant", value=0.0)
        )

    return segments


class AriaAudioTransform(torch.nn.Module):
    """Aria-AMT 推理用双分辨率 512-bin Log-Mel 变换（无磁盘副作用）。"""

    def __init__(self) -> None:
        super().__init__()
        self.sample_rate = SAMPLE_RATE
        self.hop_len = HOP_LENGTH
        self.n_fft_large = 2048
        self.n_fft_small = 800
        self.n_mels_large = 384
        self.n_mels_small = 128

        self.spec_transform_large = torchaudio.transforms.Spectrogram(
            n_fft=self.n_fft_large,
            hop_length=self.hop_len,
        )
        self.mel_transform_large = torchaudio.transforms.MelScale(
            n_mels=self.n_mels_large,
            sample_rate=self.sample_rate,
            n_stft=self.n_fft_large // 2 + 1,
            f_min=30.0,
            f_max=8000.0,
        )
        self.spec_transform_small = torchaudio.transforms.Spectrogram(
            n_fft=self.n_fft_small,
            hop_length=self.hop_len,
        )
        self.mel_transform_small = torchaudio.transforms.MelScale(
            n_mels=self.n_mels_small,
            sample_rate=self.sample_rate,
            n_stft=self.n_fft_small // 2 + 1,
            f_min=30.0,
            f_max=4000.0,
        )

    @staticmethod
    def norm_mel(mel_spec: torch.Tensor) -> torch.Tensor:
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()
        max_over_mels = log_spec.max(dim=1, keepdim=True)[0]
        max_log_spec = max_over_mels.max(dim=2, keepdim=True)[0]
        log_spec = torch.maximum(log_spec, max_log_spec - 8.0)
        return (log_spec + 4.0) / 4.0

    def log_mel(self, wav: torch.Tensor) -> torch.Tensor:
        """输入 ``(B, 480000)`` float32 波形，返回 ``(B, 512, 3000)`` 特征。"""
        spec_large = self.spec_transform_large(wav)[..., :-1]
        spec_small = self.spec_transform_small(wav)[..., :-1]
        mel_large = self.mel_transform_large(spec_large)
        mel_small = self.mel_transform_small(spec_small)
        concat_mel = torch.cat((mel_large, mel_small), dim=1)
        return self.norm_mel(concat_mel)


def iter_audio_segments(
    wav: np.ndarray | torch.Tensor,
    *,
    stride_factor: int = STRIDE_FACTOR,
    pad_last: bool = True,
) -> Iterator[torch.Tensor]:
    yield from slice_audio_segments(wav, stride_factor=stride_factor, pad_last=pad_last)
