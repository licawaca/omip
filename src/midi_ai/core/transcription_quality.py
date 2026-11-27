"""转写质量客观统计与对比（P0-10）。

设计原则：
- 不伪造「准确率 95%」这类指标：没有 Ground Truth 时只输出可复核的
  客观统计（音符数、音高分布、时长/力度分布、复音度、模型间一致性）。
- 有 Ground Truth 时可用 ``compare_projects`` 计算 Note Precision /
  Recall / F1 与 onset / offset 误差。
- 所有函数都是纯函数，不修改输入工程。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .midi_project import MidiNote, MidiProject


def iter_notes(project: MidiProject):
    for track in project.tracks:
        for note in track.notes:
            yield note


def note_summary(project: MidiProject) -> dict:
    """单遍轻量统计（O(N)，无排序、无复音采样），供 GUI 热路径使用。"""
    count = 0
    pitch_min: int | None = None
    pitch_max: int | None = None
    horizon = 0.0
    for track in project.tracks:
        for note in track.notes:
            count += 1
            if pitch_min is None or note.pitch < pitch_min:
                pitch_min = note.pitch
            if pitch_max is None or note.pitch > pitch_max:
                pitch_max = note.pitch
            if note.end > horizon:
                horizon = note.end
    if count == 0:
        return {
            "notes": 0,
            "tracks": project.track_count,
            "duration_s": round(project.duration, 3),
            "pitch_min": 0,
            "pitch_max": 0,
        }
    return {
        "notes": count,
        "tracks": project.track_count,
        "duration_s": round(horizon, 3),
        "pitch_min": int(pitch_min),
        "pitch_max": int(pitch_max),
    }


def note_stats(project: MidiProject) -> dict:
    """单个工程的客观统计。"""
    notes = list(iter_notes(project))
    if not notes:
        return {
            "notes": 0, "tracks": project.track_count,
            "duration_s": round(project.duration, 3),
            "pitch_min": 0, "pitch_max": 0,
            "velocity_min": 0, "velocity_max": 0, "velocity_mean": 0.0,
            "note_len_p05_s": 0.0, "note_len_p50_s": 0.0, "note_len_p95_s": 0.0,
            "polyphony_max": 0, "polyphony_mean": 0.0,
            "short_lt_50ms": 0, "short_lt_30ms": 0,
        }
    durations = sorted(n.duration for n in notes)
    pitches = [n.pitch for n in notes]
    velocities = [n.velocity for n in notes]

    def pct(values: list[float], p: float) -> float:
        k = min(len(values) - 1, max(0, int(round(p * (len(values) - 1)))))
        return round(values[k], 4)

    # 复音度：常规时长（<=7200s）走 10ms 差分数组采样；异常超长工程改用 O(N log N) 扫描线避免 OOM
    horizon = max(n.end for n in notes)
    if not math.isfinite(horizon) or horizon <= 0.0:
        poly_max = len(notes) if notes else 0
        poly_mean = 0.0
    elif horizon > 7200.0:
        events: list[tuple[float, int]] = []
        for n in notes:
            if math.isfinite(n.start) and math.isfinite(n.end) and n.end > n.start:
                events.append((n.start, 1))
                events.append((n.end, -1))
        events.sort(key=lambda e: (e[0], e[1]))
        cur = 0
        poly_max = 0
        area = 0.0
        prev_t = events[0][0] if events else 0.0
        for t, delta in events:
            if t > prev_t:
                area += cur * (t - prev_t)
                prev_t = t
            cur += delta
            if cur > poly_max:
                poly_max = cur
        poly_mean = round(area / horizon, 3)
    else:
        step = 0.01
        n_steps = int(horizon / step) + 2
        ts = np.arange(n_steps, dtype=np.float64) * step
        ts = ts[ts < horizon]
        if ts.size:
            starts = np.fromiter((n.start for n in notes), dtype=np.float64, count=len(notes))
            ends = np.fromiter((n.end for n in notes), dtype=np.float64, count=len(notes))
            lo = np.searchsorted(ts, starts, side="left")
            hi = np.searchsorted(ts, ends, side="left")
            diff = np.zeros(ts.size + 1, dtype=np.int32)
            np.add.at(diff, lo, 1)
            np.add.at(diff, hi, -1)
            poly = np.cumsum(diff[:-1])
            poly_max = int(poly.max())
            poly_mean = round(float(poly.mean()), 3)
        else:
            poly_max = 0
            poly_mean = 0.0
    return {
        "notes": len(notes),
        "tracks": project.track_count,
        "duration_s": round(horizon, 3),
        "pitch_min": min(pitches),
        "pitch_max": max(pitches),
        "velocity_min": min(velocities),
        "velocity_max": max(velocities),
        "velocity_mean": round(sum(velocities) / len(velocities), 2),
        "note_len_p05_s": pct(durations, 0.05),
        "note_len_p50_s": pct(durations, 0.50),
        "note_len_p95_s": pct(durations, 0.95),
        "polyphony_max": poly_max,
        "polyphony_mean": poly_mean,
        "short_lt_50ms": sum(1 for d in durations if d < 0.05),
        "short_lt_30ms": sum(1 for d in durations if d < 0.03),
    }


def project_fingerprint(project: MidiProject, onset_resolution: float = 0.02) -> set[tuple[int, int]]:
    """(pitch, 量化 onset) 集合，用于模型间一致性比较。"""
    return {
        (int(n.pitch), int(round(n.start / onset_resolution)))
        for n in iter_notes(project)
    }


def agreement(a: MidiProject, b: MidiProject, onset_resolution: float = 0.02) -> dict:
    """两个转写结果的交集/差集统计（无 GT 时的客观对比）。"""
    fa = project_fingerprint(a, onset_resolution)
    fb = project_fingerprint(b, onset_resolution)
    inter = fa & fb
    union = fa | fb
    return {
        "a_notes": len(fa),
        "b_notes": len(fb),
        "common": len(inter),
        "only_a": len(fa - fb),
        "only_b": len(fb - fa),
        "jaccard": round(len(inter) / len(union), 4) if union else 1.0,
    }


def compare_projects(
    reference: MidiProject,
    candidate: MidiProject,
    onset_tol: float = 0.05,
    offset_tol: float = 0.10,
    pitch_tol: int = 0,
) -> dict:
    """有 Ground Truth 时的音符级匹配（Note Precision / Recall / F1）。

    匹配规则：同音高（允许 pitch_tol 半音误差）且 onset 差 <= onset_tol。
    采用贪心最近匹配，避免一对多重复计数。
    """
    ref = sorted(iter_notes(reference), key=lambda n: (n.start, n.pitch))
    cand = sorted(iter_notes(candidate), key=lambda n: (n.start, n.pitch))
    used = [False] * len(cand)
    matched = 0
    onset_errors: list[float] = []
    offset_errors: list[float] = []
    for r in ref:
        best = -1
        best_err = None
        for i, c in enumerate(cand):
            if used[i]:
                continue
            if abs(c.pitch - r.pitch) > pitch_tol:
                continue
            err = abs(c.start - r.start)
            if err <= onset_tol and (best_err is None or err < best_err):
                best = i
                best_err = err
        if best >= 0:
            used[best] = True
            matched += 1
            onset_errors.append(abs(cand[best].start - r.start))
            offset_errors.append(abs(cand[best].end - r.end))
    ref_n = len(ref)
    cand_n = len(cand)
    precision = matched / cand_n if cand_n else (1.0 if ref_n == 0 else 0.0)
    recall = matched / ref_n if ref_n else (1.0 if cand_n == 0 else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    def mean(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    return {
        "reference_notes": ref_n,
        "candidate_notes": cand_n,
        "matched": matched,
        "missed": ref_n - matched,
        "extra": cand_n - matched,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "onset_mae_s": mean(onset_errors),
        "offset_mae_s": mean(offset_errors),
        "onset_tol_s": onset_tol,
        "offset_tol_s": offset_tol,
    }


def evaluate_postprocess(raw: MidiProject, final: MidiProject) -> dict:
    """量化后处理前后的音符变化（用于 GUI 展示与回归测试）。"""
    raw_stats = note_stats(raw)
    final_stats = note_stats(final)
    raw_n = raw_stats["notes"]
    final_n = final_stats["notes"]
    return {
        "raw_notes": raw_n,
        "final_notes": final_n,
        "removed": raw_n - final_n,
        "change_ratio": round((raw_n - final_n) / raw_n, 4) if raw_n else 0.0,
        "raw": raw_stats,
        "final": final_stats,
    }


@dataclass
class QualityReport:
    """一次转写的质量报告（可序列化到 JSON）。"""

    label: str = ""
    stats: dict = field(default_factory=dict)
    postprocess: dict = field(default_factory=dict)
    comparisons: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "stats": self.stats,
            "postprocess": self.postprocess,
            "comparisons": self.comparisons,
        }
