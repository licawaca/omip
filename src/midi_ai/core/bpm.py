"""BPM 自动估算（原曲）。

设计原则（对应任务书第 6 节）：

- 结果永远标记为「估算」，不伪装成精确值。
- 同时给出半拍 / 双倍拍 / 3:2 候选，供用户校正。
- 只在后台线程调用，绝不阻塞 GUI 主线程。
- 只影响「原曲检测 BPM」；用户手动值由 ``ImportedFile.bpm_user`` 保护，
  自动结果写在 ``bpm_detected``，两者互不覆盖。

实现用 librosa（项目已依赖，不引入新库）：先解码单声道 22.05 kHz，
取前 ``max_seconds`` 秒做 onset strength → beat track，再用拍间隔变异系数
估计可信度。
"""

from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass, field

import numpy as np

from .audio import _read_with_soundfile, decode_float

_SAMPLE_RATE = 22050
_MAX_SECONDS = 120.0


@dataclass
class BpmEstimate:
    bpm: float
    confidence: float = 0.0
    alternatives: list[float] = field(default_factory=list)
    method: str = "librosa.beat"
    note: str = ""

    def describe(self) -> str:
        base = f"{self.bpm:.1f} BPM（估算）"
        if self.confidence:
            base += f" · 可信度 {self.confidence * 100:.0f}%"
        return base


def _round_bpm(value: float) -> float:
    return round(float(value), 1)


def _clamp_bpm(value: float) -> float:
    return max(20.0, min(400.0, float(value)))


def detect_bpm(
    path: str | pathlib.Path,
    *,
    max_seconds: float = _MAX_SECONDS,
    start_bpm: float = 120.0,
) -> BpmEstimate:
    """估算音频 BPM。

    失败时抛异常（调用方负责转成用户可见提示），不返回伪造值。
    """
    import librosa  # 延迟导入：只有真正检测时才加载（首次 ~1s）

    audio_path = pathlib.Path(path)
    fast = _read_with_soundfile(
        audio_path, sample_rate=_SAMPLE_RATE, channels=1, max_seconds=max_seconds
    )
    if fast is not None:
        y, sr = fast
    else:
        y, sr = decode_float(audio_path, sample_rate=_SAMPLE_RATE, channels=1)
    if y is None:
        raise ValueError(f"无法解码音频：{audio_path.name}")
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if y.size == 0:
        raise ValueError(f"无法解码音频：{audio_path.name}")
    if not np.isfinite(y).all():
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    limit = int(max_seconds * sr)
    if limit > 0 and y.size > limit:
        y = y[:limit]

    # 去掉直流与整体响度过低的片段影响
    y = y - float(np.mean(y))
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if not math.isfinite(peak) or peak < 1e-5:
        raise ValueError("音频接近静音，无法估算 BPM")
    y = y / peak

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512)
    if onset_env.size < 8:
        raise ValueError("音频过短，无法估算 BPM")

    tempo, beats = librosa.beat.beat_track(
        onset_envelope=onset_env, sr=sr, hop_length=512, start_bpm=start_bpm, units="frames"
    )
    tempo_value = float(np.atleast_1d(tempo)[0])
    if not math.isfinite(tempo_value) or tempo_value <= 0:
        raise ValueError("BPM 估算失败：未检测到稳定节拍")

    bpm = _clamp_bpm(tempo_value)
    confidence = _beat_confidence(beats, sr=sr)

    alternatives = []
    for cand in (bpm * 0.5, bpm * 2.0, bpm * 2.0 / 3.0, bpm * 1.5):
        value = _round_bpm(_clamp_bpm(cand))
        if 30.0 <= value <= 300.0 and all(abs(value - a) > 0.6 for a in alternatives):
            alternatives.append(value)

    note = ""
    if confidence < 0.45:
        note = "节拍不够稳定，可能是半拍或双倍拍，请手动校正"
    elif bpm < 60.0:
        note = "估算值偏低，可能被识别为半拍"
    elif bpm > 190.0:
        note = "估算值偏高，可能被识别为双倍拍"

    return BpmEstimate(
        bpm=_round_bpm(bpm),
        confidence=confidence,
        alternatives=alternatives[:4],
        method="librosa.beat",
        note=note,
    )


def _beat_confidence(beats, *, sr: int) -> float:
    """用拍间隔的变异系数粗略衡量节拍稳定性，映射到 0~1。"""
    if beats is None or len(beats) < 4:
        return 0.0
    times = np.asarray(beats, dtype=np.float64) * 512.0 / float(sr)
    intervals = np.diff(times)
    intervals = intervals[intervals > 1e-3]
    if intervals.size < 3:
        return 0.0
    mean = float(np.mean(intervals))
    if mean <= 0:
        return 0.0
    cv = float(np.std(intervals)) / mean
    return float(max(0.0, min(1.0, 1.0 - cv * 1.8)))


def bpm_candidates(bpm: float | None) -> list[float]:
    """给出一个 BPM 的常见校正候选（半拍 / 双倍 / 3:2 / 2:3）。"""
    if not bpm or bpm <= 0:
        return []
    out: list[float] = []
    for cand in (bpm, bpm * 0.5, bpm * 2.0, bpm * 2.0 / 3.0, bpm * 1.5):
        value = _round_bpm(_clamp_bpm(cand))
        if 30.0 <= value <= 300.0 and all(abs(value - v) > 0.6 for v in out):
            out.append(value)
    return out
