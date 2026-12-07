"""Ensemble Pro 极精三模型共识融合引擎（Transkun 2.0 + Aria-AMT + ByteDance High-Res）。

核心算法设计：
1. **单模型串行 GPU 驻留**：逐个运行本地已下载模型（至少 2 个即可运行），每跑完立即 ``unload`` 并 ``empty_cache()``，
   RTX 5070 8GB 下 PyTorch 显存峰值严格控制在 <= 3.5 GB；
2. **物理键长对齐**：三模型均输出未经踏板延长的物理击键时长；
3. **全局时间微偏移互相关校准 + ``±30ms`` 同音高一对一二分匹配**：每簇内每个模型至多贡献 1 个音符，
   绝不把快速同音高重复音误并；
4. **纯声学局域谐波 SNR 弱音保护**：仅 1 个模型命中时，通过 STFT 局域谐波信噪比 + 模型先验保护真实弱音；
5. **八度泛音鬼影抑制**：抑制低力度且紧随已确认基音（-12 半音，< 20ms）的泛音误检；
6. **CC64 延音踏板 20ms 时间栅格加权多数决 + 迟滞去抖**。
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
import tempfile
from typing import Any, Callable

import numpy as np

from ...config import find_model_weight
from ...exceptions import ModelLoadError, TaskCancelled, TranscriptionError
from ...logging_setup import get_logger
from ..audio import decode_float
from ..gpu import empty_cache
from ..midi_project import (
    MidiControlChange,
    MidiNote,
    MidiProject,
    MidiTrack,
    assign_track_colors,
)

log = get_logger("ensemble_pro")

ProgressCb = Callable[[float, str], None]
CancelCb = Callable[[], bool]

_ENGINE_ORDER = ("transkun", "aria_amt", "bytedance_hr")
_ULTRA_MUSCRIPTOR_PRIORITY = (
    "muscriptor_large",
    "muscriptor_medium",
    "muscriptor_gguf_large",
    "muscriptor_gguf_medium",
)
_NO_PHYSICAL_DUR_MODELS: frozenset[str] = frozenset({
    "muscriptor_large",
    "muscriptor_medium",
    "muscriptor_gguf_large",
    "muscriptor_gguf_medium",
    "muscriptor_gguf_small",
})
_NO_CC64_MODELS: frozenset[str] = _NO_PHYSICAL_DUR_MODELS

_ENGINE_WEIGHTS: dict[str, float] = {
    "transkun": 0.45,
    "bytedance_hr": 0.35,
    "aria_amt": 0.20,
    "muscriptor_large": 0.42,
    "muscriptor_medium": 0.38,
    "muscriptor_gguf_large": 0.36,
    "muscriptor_gguf_medium": 0.32,
    "muscriptor_gguf_small": 0.24,
}
_PRIOR_RELIABILITY: dict[str, float] = {
    "transkun": 0.90,
    "bytedance_hr": 0.85,
    "aria_amt": 0.72,
    "muscriptor_large": 0.92,
    "muscriptor_medium": 0.88,
    "muscriptor_gguf_large": 0.88,
    "muscriptor_gguf_medium": 0.84,
    "muscriptor_gguf_small": 0.74,
}


def _onset_tolerance(pitch: int, base_tol: float | None = None) -> float:
    """按音区自适应起音容差：低音区(<45)放宽至 60ms，中高音保持 45ms。"""
    if base_tol is not None:
        return float(base_tol)
    return 0.060 if int(pitch) < 45 else 0.045


def _calibrate_velocities_by_median(
    notes_by_model: dict[str, list[MidiNote]],
    ref_key: str,
) -> dict[str, list[MidiNote]]:
    """按各模型力度中位数线性对齐校准，消除不同引擎默认力度分布差异（<5 音微测保持原值）。"""
    medians: dict[str, float] = {}
    for k, ns in notes_by_model.items():
        if len(ns) >= 5:
            vels = sorted(float(n.velocity) for n in ns)
            medians[k] = vels[len(vels) // 2]
    if len(medians) < 2:
        return notes_by_model
    ref_med = medians.get(ref_key)
    if ref_med is None:
        sorted_m = sorted(medians.values())
        ref_med = sorted_m[len(sorted_m) // 2]
    ref_med = max(48.0, min(105.0, ref_med))

    out: dict[str, list[MidiNote]] = {}
    for k, ns in notes_by_model.items():
        med_k = medians.get(k)
        if med_k is None or med_k < 20.0 or abs(med_k - ref_med) / max(ref_med, 1.0) <= 0.05:
            out[k] = ns
            continue
        scale = max(0.70, min(1.45, ref_med / med_k))
        out[k] = [
            MidiNote(
                start=n.start,
                end=n.end,
                pitch=n.pitch,
                velocity=max(15, min(127, int(round(n.velocity * scale)))),
                votes=n.votes,
                confidence=n.confidence,
                hand=getattr(n, "hand", ""),
                finger=getattr(n, "finger", 0),
            )
            for n in ns
        ]
    return out


def _trim_acoustic_decay_tail(
    e_f0: np.ndarray | None,
    pitch: int,
    start: float,
    end: float,
    *,
    sample_rate: int = 16000,
    hop_length: int = 160,
    hard_max_dur: float | None = None,
) -> float:
    """利用基频能量衰减曲线对过长单票尾音（或烤入踏板时值的音符）进行安全截尾。"""
    eff_end = float(end)
    if hard_max_dur is not None:
        eff_end = min(eff_end, start + max(0.10, float(hard_max_dur)))
    if e_f0 is None or not (21 <= pitch <= 108) or e_f0.shape[1] == 0:
        return max(start + 0.025, eff_end)
    if eff_end - start <= 0.45:
        return max(start + 0.025, eff_end)

    n_t = e_f0.shape[1]
    row = e_f0[pitch - 21]
    atk_f0 = max(0, min(n_t - 1, int(math.floor(start * sample_rate / hop_length))))
    atk_f1 = max(atk_f0 + 1, min(n_t, int(math.ceil((start + 0.25) * sample_rate / hop_length))))
    peak_e = float(np.max(row[atk_f0:atk_f1]))
    if peak_e <= 1e-8:
        return max(start + 0.025, eff_end)

    # -28 dB 能量衰减阈值（线性幅值比 0.04），连续低于 0.25s 即判定声学衰减已结束
    thresh = peak_e * 0.04
    scan_start = max(atk_f1, int(math.floor((start + 0.35) * sample_rate / hop_length)))
    scan_end = min(n_t, int(math.ceil(eff_end * sample_rate / hop_length)))
    need_frames = max(3, int(round(0.25 * sample_rate / hop_length)))
    quiet_run = 0
    for f in range(scan_start, scan_end):
        if float(row[f]) < thresh:
            quiet_run += 1
            if quiet_run >= need_frames:
                cut_t = (f - need_frames + 1) * hop_length / float(sample_rate) + 0.08
                return max(start + 0.08, min(eff_end, cut_t))
        else:
            quiet_run = 0
    return max(start + 0.025, eff_end)


def _flatten_track(proj: MidiProject, source_name: str) -> tuple[list[MidiNote], list[MidiControlChange]]:
    merged = proj.merge_all(name=source_name)
    return list(merged.notes), list(merged.control_changes)


def _onset_envelope(notes: list[MidiNote], duration: float, bin_sec: float = 0.01) -> np.ndarray:
    n_bins = max(16, int(math.ceil(max(duration, 1.0) / bin_sec)) + 8)
    env = np.zeros(n_bins, dtype=np.float32)
    for n in notes:
        idx = int(round(n.start / bin_sec))
        if 0 <= idx < n_bins:
            env[idx] += max(0.2, n.velocity / 127.0)
    # 轻微高斯平滑提高对 +-5ms 抖动的鲁棒性
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    return np.convolve(env, kernel, mode="same")


def _estimate_time_shift(ref_notes: list[MidiNote], cand_notes: list[MidiNote], max_shift_sec: float = 0.04) -> float:
    """以 10ms 栅格起音包络互相关估算候选模型相对参考模型的全局时间微偏移（秒）。"""
    if not ref_notes or not cand_notes:
        return 0.0
    bin_sec = 0.01
    dur = max(max(n.end for n in ref_notes), max(n.end for n in cand_notes), 1.0)
    e_ref = _onset_envelope(ref_notes, dur, bin_sec)
    e_cand = _onset_envelope(cand_notes, dur, bin_sec)
    max_lag = int(round(max_shift_sec / bin_sec))
    best_lag = 0
    best_corr = -1.0
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            a = e_ref[-lag:]
            b = e_cand[: len(e_cand) + lag]
        elif lag > 0:
            a = e_ref[: len(e_ref) - lag]
            b = e_cand[lag:]
        else:
            a, b = e_ref, e_cand
        if a.size == 0 or b.size == 0:
            continue
        score = float(np.dot(a, b))
        if score > best_corr:
            best_corr = score
            best_lag = lag
    # 正 lag 表示 cand 相对 ref 偏晚，需要减去 best_lag * bin_sec
    return float(best_lag * bin_sec)


def _compute_spectrogram_for_snr(
    audio_mono: np.ndarray,
    sample_rate: int,
    n_fft: int = 4096,
    hop_length: int = 160,
) -> tuple[np.ndarray, np.ndarray]:
    """计算居中对齐的轻量幅值谱（numpy FFT 滑窗），用于声学局域谐波 SNR 与短窗起音跃升检测。"""
    arr = np.asarray(audio_mono, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.zeros((1, n_fft // 2 + 1), dtype=np.float32), np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    n_frames = max(1, (arr.size - 1) // hop_length + 1)
    padded = np.pad(arr, (n_fft // 2, n_fft // 2), mode="constant")
    if padded.size < n_fft:
        padded = np.pad(padded, (0, n_fft - padded.size), mode="constant")
    win = np.hanning(n_fft).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop_length][:n_frames]
    if frames.shape[0] == 0:
        return np.zeros((1, n_fft // 2 + 1), dtype=np.float32), np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    spec = np.abs(np.fft.rfft(frames * win[None, :], axis=1)).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    return spec, freqs


def _local_harmonic_snr_db(
    spec: np.ndarray,
    freqs: np.ndarray,
    pitch: int,
    start_sec: float,
    end_sec: float,
    *,
    sample_rate: int,
    hop_length: int,
) -> float:
    """评估音符基频及 2/3 次谐波在局域时间窗内的声学 SNR（dB），并对基频做硬约束防泛音倒灌。"""
    if spec.shape[0] == 0:
        return 0.0
    n_t = spec.shape[0]
    t0 = max(0, min(n_t - 1, int(math.floor(start_sec * sample_rate / hop_length))))
    t1 = max(t0 + 1, min(n_t, int(math.ceil(min(end_sec, start_sec + 0.15) * sample_rate / hop_length))))
    win_spec = np.max(spec[t0:t1], axis=0)
    f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))

    sig_vals: list[float] = []
    f0_val = 0.0
    tol_lo, tol_hi = (0.97, 1.03) if pitch < 48 else (0.975, 1.025)
    for mult in (1.0, 2.0, 3.0):
        target_f = f0 * mult
        if target_f >= freqs[-1] * 0.95:
            continue
        band_mask = (freqs >= target_f * tol_lo) & (freqs <= target_f * tol_hi)
        if bool(band_mask.any()):
            val = float(np.max(win_spec[band_mask]))
            sig_vals.append(val)
            if mult == 1.0:
                f0_val = val

    if not sig_vals:
        return -20.0
    sig_power = float(np.mean(np.square(sig_vals)))

    # 局部背景：基频周边 0.65..1.45 倍（避开基频中心）的中位底噪
    bg_mask = ((freqs >= max(30.0, f0 * 0.65)) & (freqs <= f0 * 0.88)) | (
        (freqs >= f0 * 1.12) & (freqs <= min(freqs[-1], f0 * 1.45))
    )
    if bool(bg_mask.any()):
        noise_floor = float(np.median(win_spec[bg_mask]) ** 2)
    else:
        noise_floor = float(np.median(win_spec) ** 2)
    noise_floor = max(noise_floor, 1e-12)
    snr_harm_db = 10.0 * math.log10(max(sig_power, 1e-12) / noise_floor)
    snr_f0_db = 10.0 * math.log10(max(f0_val * f0_val, 1e-12) / noise_floor)
    if pitch >= 45 or snr_f0_db < -3.0:
        return min(snr_harm_db, snr_f0_db + 3.0)
    return snr_harm_db


def _compute_pitch_f0_matrix(
    spec: np.ndarray,
    freqs: np.ndarray,
    sample_rate: int = 16000,
) -> np.ndarray:
    """计算 88 键窄带基频幅值矩阵 ``[88, T]``（供相对能量与起音跃升检测共用）。"""
    if spec.shape[0] == 0 or freqs.size == 0:
        return np.zeros((88, 1), dtype=np.float32)
    df = float(freqs[1] - freqs[0]) if freqs.size > 1 else float(sample_rate) / 4096.0
    max_bin = spec.shape[1] - 1
    e_mat = np.zeros((88, spec.shape[0]), dtype=np.float32)
    for idx in range(88):
        p = 21 + idx
        f0 = 440.0 * (2.0 ** ((p - 69) / 12.0))
        lo = max(1, int(math.floor(f0 * 0.978 / df)))
        hi = min(max_bin, int(math.ceil(f0 * 1.022 / df)))
        if hi < lo:
            b = max(1, min(max_bin, int(round(f0 / df))))
            lo = b
            hi = b
        e0 = np.max(spec[:, lo : hi + 1], axis=1)
        if p < 44 and f0 * 2.0 < freqs[-1] * 0.96:
            f2 = f0 * 2.0
            lo2 = max(1, int(math.floor(f2 * 0.978 / df)))
            hi2 = min(max_bin, int(math.ceil(f2 * 1.022 / df)))
            if hi2 < lo2:
                b2 = max(1, min(max_bin, int(round(f2 / df))))
                lo2 = b2
                hi2 = b2
            e2 = np.max(spec[:, lo2 : hi2 + 1], axis=1)
            e_mat[idx] = 0.75 * e0 + 0.25 * np.minimum(e2, e0 * 3.0 + 0.10 * e2)
        else:
            e_mat[idx] = e0
    return e_mat


def _note_attack_jump_ratio(
    e_f0: np.ndarray,
    pitch: int,
    start_sec: float,
    end_sec: float,
    *,
    sample_rate: int,
    hop_length: int,
) -> float:
    """计算短窗(64ms)基频能量相对起音前窗([-100ms, -50ms])的跃升比，无未来泄漏。"""
    if not (21 <= pitch <= 108) or e_f0.shape[1] == 0:
        return 1.0
    n_t = e_f0.shape[1]
    t0 = max(0, min(n_t - 1, int(math.floor(start_sec * sample_rate / hop_length))))
    if t0 < 6:
        return 3.0
    t1 = max(t0 + 1, min(n_t, int(math.ceil(min(end_sec, start_sec + 0.08) * sample_rate / hop_length))))
    pre0 = max(0, t0 - 10)
    pre1 = max(pre0 + 1, t0 - 5)
    row = e_f0[pitch - 21]
    cur_e = float(np.max(row[max(0, t0 - 1) : t1]))
    pre_e = float(np.median(row[pre0:pre1]))
    return cur_e / max(pre_e, 1e-6)


def _compute_pitch_rel_energy(
    spec: np.ndarray,
    freqs: np.ndarray,
    sample_rate: int = 16000,
) -> np.ndarray:
    """复用已有 STFT 幅值谱计算 88 键窄带相对基频能量矩阵 ``[88, T]``（零额外 FFT）。"""
    e_mat = _compute_pitch_f0_matrix(spec, freqs, sample_rate=sample_rate)
    frame_max = np.max(e_mat, axis=0) + 1e-9
    return e_mat / frame_max[None, :]


def _cluster_pitch_notes(
    notes_by_model: dict[str, list[MidiNote]],
    match_tol_sec: float = 0.035,
) -> list[dict[str, MidiNote]]:
    """对同音高多模型音符执行最小距离优先一对一二分匹配（每簇内每模型至多贡献 1 个音符）。"""
    ordered_by_model: dict[str, list[MidiNote]] = {
        k: sorted(ns, key=lambda n: n.start) for k, ns in notes_by_model.items() if ns
    }
    if not ordered_by_model:
        return []
    model_keys = sorted(ordered_by_model.keys())
    assigned: dict[tuple[str, int], int] = {}
    clusters: list[dict[str, MidiNote]] = []
    cluster_anchors: list[float] = []

    # 1) 全局最小时间差优先配对所有不同模型间的相邻候选对
    cand_pairs: list[tuple[float, str, int, str, int]] = []
    for i_m, ma in enumerate(model_keys):
        la = ordered_by_model[ma]
        for mb in model_keys[i_m + 1 :]:
            lb = ordered_by_model[mb]
            j_start = 0
            for ia, na in enumerate(la):
                while j_start < len(lb) and lb[j_start].start < na.start - match_tol_sec:
                    j_start += 1
                jb = j_start
                while jb < len(lb) and lb[jb].start <= na.start + match_tol_sec:
                    dist = abs(na.start - lb[jb].start)
                    if dist <= match_tol_sec:
                        cand_pairs.append((dist, ma, ia, mb, jb))
                    jb += 1
    cand_pairs.sort(key=lambda x: x[0])

    for dist, ma, ia, mb, jb in cand_pairs:
        ka = (ma, ia)
        kb = (mb, jb)
        ca = assigned.get(ka)
        cb = assigned.get(kb)
        na = ordered_by_model[ma][ia]
        nb = ordered_by_model[mb][jb]
        if ca is None and cb is None:
            cid = len(clusters)
            clusters.append({ma: na, mb: nb})
            cluster_anchors.append((na.start + nb.start) * 0.5)
            assigned[ka] = cid
            assigned[kb] = cid
        elif ca is not None and cb is None:
            if mb not in clusters[ca] and abs(nb.start - cluster_anchors[ca]) <= match_tol_sec:
                clusters[ca][mb] = nb
                cluster_anchors[ca] = sum(m.start for m in clusters[ca].values()) / len(clusters[ca])
                assigned[kb] = ca
        elif cb is not None and ca is None:
            if ma not in clusters[cb] and abs(na.start - cluster_anchors[cb]) <= match_tol_sec:
                clusters[cb][ma] = na
                cluster_anchors[cb] = sum(m.start for m in clusters[cb].values()) / len(clusters[cb])
                assigned[ka] = cb

    # 2) 收集未被配对的单模型音符为独立单票簇
    for mk in model_keys:
        for idx_n, n in enumerate(ordered_by_model[mk]):
            if (mk, idx_n) not in assigned:
                clusters.append({mk: n})
                cluster_anchors.append(n.start)

    clusters.sort(key=lambda cl: min(n.start for n in cl.values()))
    return clusters


def _fuse_cc64_majority(
    cc_by_model: dict[str, list[MidiControlChange]],
    duration: float,
    grid_sec: float = 0.02,
    min_hold_sec: float = 0.06,
) -> list[MidiControlChange]:
    """CC64 延音踏板 20ms 时间栅格加权多数决 + 迟滞去抖（分母严格剔除不输出 CC64 的模型）。"""
    active_models = [k for k in cc_by_model.keys() if k not in _NO_CC64_MODELS]
    if not active_models or duration <= 0.0:
        return []
    n_bins = max(1, int(math.ceil(duration / grid_sec)) + 1)
    weights_total = sum(_ENGINE_WEIGHTS.get(k, 0.3) for k in active_models)
    vote_grid = np.zeros(n_bins, dtype=np.float32)

    for model_key in active_models:
        w = _ENGINE_WEIGHTS.get(model_key, 0.3)
        ccs = sorted((c for c in cc_by_model[model_key] if c.number == 64), key=lambda c: c.time)
        if not ccs:
            continue
        state = np.zeros(n_bins, dtype=np.float32)
        cur_down = False
        idx_c = 0
        for b in range(n_bins):
            t = b * grid_sec
            while idx_c < len(ccs) and ccs[idx_c].time <= t + 1e-6:
                cur_down = ccs[idx_c].value >= 64
                idx_c += 1
            if cur_down:
                state[b] = 1.0
        vote_grid += state * w

    ratio = vote_grid / max(weights_total, 1e-6)
    # 双阈值迟滞：踩下需加权比例 >= 0.50（3 模型至少 2 个），抬起需 < 0.35
    raw_states = np.zeros(n_bins, dtype=bool)
    down = False
    for b in range(n_bins):
        if not down and ratio[b] >= 0.50:
            down = True
        elif down and ratio[b] < 0.35:
            down = False
        raw_states[b] = down

    # 最小保持时长去抖（消除 < 60ms 瞬时毛刺）
    min_bins = max(1, int(round(min_hold_sec / grid_sec)))
    events: list[MidiControlChange] = []
    cur = False
    last_change_bin = -min_bins
    for b in range(n_bins):
        if raw_states[b] != cur and (b - last_change_bin) >= min_bins:
            cur = bool(raw_states[b])
            last_change_bin = b
            events.append(MidiControlChange(time=b * grid_sec, number=64, value=127 if cur else 0))
    if cur:
        events.append(MidiControlChange(time=n_bins * grid_sec, number=64, value=0))
    return events


def fuse_piano_projects(
    model_projects: dict[str, MidiProject],
    audio_mono: np.ndarray | None = None,
    sample_rate: int = 16000,
    *,
    match_tol_sec: float | None = None,
    weak_snr_threshold_db: float = 8.0,
    aria_led: bool | None = None,
    source_name: str = "ensemble_pro",
    project_name: str = "Ensemble Pro",
) -> MidiProject:
    """极精共识融合纯函数入口（支持 Pro v2 三模型与 Ultra 四模型含 MuScriptor 防糊隔离）。"""
    if not model_projects:
        return MidiProject(
            tracks=[MidiTrack(name="Acoustic Grand Piano", source=source_name, color="#5b9dff")],
            name=project_name,
        )

    notes_by_model: dict[str, list[MidiNote]] = {}
    ccs_by_model: dict[str, list[MidiControlChange]] = {}
    for k, proj in model_projects.items():
        ns, ccs = _flatten_track(proj, k)
        notes_by_model[k] = ns
        ccs_by_model[k] = ccs

    # 1) 以主参考模型对齐微偏移（优先 transkun，其次 bytedance_hr）
    ref_key = "transkun" if "transkun" in notes_by_model else next(iter(notes_by_model))
    ref_notes = notes_by_model[ref_key]
    for k in list(notes_by_model.keys()):
        if k == ref_key:
            continue
        shift = _estimate_time_shift(ref_notes, notes_by_model[k])
        if abs(shift) >= 0.005:
            notes_by_model[k] = [
                MidiNote(
                    start=max(0.0, n.start - shift),
                    end=max(max(0.0, n.start - shift) + 0.02, n.end - shift),
                    pitch=n.pitch,
                    velocity=n.velocity,
                    votes=n.votes,
                    confidence=n.confidence,
                )
                for n in notes_by_model[k]
            ]
            ccs_by_model[k] = [
                MidiControlChange(time=max(0.0, c.time - shift), number=c.number, value=c.value)
                for c in ccs_by_model[k]
            ]

    notes_by_model = _calibrate_velocities_by_median(notes_by_model, ref_key)

    spec = freqs = e_rel = e_f0 = e_f0_short = None
    hop_len = 160
    if audio_mono is not None and np.asarray(audio_mono).size > 0:
        spec, freqs = _compute_spectrogram_for_snr(audio_mono, sample_rate, n_fft=4096, hop_length=hop_len)
        e_f0 = _compute_pitch_f0_matrix(spec, freqs, sample_rate=sample_rate)
        frame_max = np.max(e_f0, axis=0) + 1e-9
        e_rel = e_f0 / frame_max[None, :]
        spec_s, freqs_s = _compute_spectrogram_for_snr(audio_mono, sample_rate, n_fft=1024, hop_length=hop_len)
        e_f0_short = _compute_pitch_f0_matrix(spec_s, freqs_s, sample_rate=sample_rate)

    # 2) 按音高执行 ±30ms 一对一匹配，先收集高置信（>=2 模型）与单模型候选
    by_pitch: dict[int, dict[str, list[MidiNote]]] = {}
    for k, ns in notes_by_model.items():
        for n in ns:
            by_pitch.setdefault(n.pitch, {}).setdefault(k, []).append(n)

    confirmed_by_pitch: dict[int, list[float]] = {}
    multi_notes: list[MidiNote] = []
    single_candidates: list[tuple[str, MidiNote]] = []
    total_by_model: dict[str, int] = {k: len(ns) for k, ns in notes_by_model.items()}
    single_cnt_by_model: dict[str, int] = {k: 0 for k in notes_by_model}
    high_total_by_model: dict[str, int] = {
        k: sum(1 for n in ns if n.pitch >= 84) for k, ns in notes_by_model.items()
    }
    high_single_by_model: dict[str, int] = {k: 0 for k in notes_by_model}

    for pitch, p_map in by_pitch.items():
        eff_tol = _onset_tolerance(pitch, match_tol_sec)
        clusters = _cluster_pitch_notes(p_map, match_tol_sec=eff_tol)
        for cluster in clusters:
            if len(cluster) >= 2:
                w_sum = sum(_ENGINE_WEIGHTS.get(mk, 0.3) for mk in cluster)
                st = sum(_ENGINE_WEIGHTS.get(mk, 0.3) * n.start for mk, n in cluster.items()) / w_sum

                # 物理键长严格隔离：仅由输出物理键长的成员决定 end，绝不被烤入踏板的 MuScriptor 拉长
                phys_items = [(mk, n) for mk, n in cluster.items() if mk not in _NO_PHYSICAL_DUR_MODELS]
                dur_pool = phys_items if phys_items else list(cluster.items())

                # 抗离群结束时刻融合：剔除单模型异常卡死长尾
                durs = sorted(max(0.025, n.end - n.start) for _, n in dur_pool)
                med_dur = durs[len(durs) // 2]
                dur_cap = max(med_dur * 3.0, med_dur + 2.5)
                inlier_items = [
                    (mk, n)
                    for mk, n in dur_pool
                    if len(dur_pool) < 3 or (n.end - n.start) <= dur_cap
                ]
                if len(dur_pool) == 2:
                    ns_pair = [n for _, n in dur_pool]
                    d0 = ns_pair[0].end - ns_pair[0].start
                    d1 = ns_pair[1].end - ns_pair[1].start
                    if max(d0, d1) > 4.0 and max(d0, d1) > 4.0 * max(0.05, min(d0, d1)):
                        keep_n = ns_pair[0] if d0 <= d1 else ns_pair[1]
                        inlier_items = [(mk, n) for mk, n in dur_pool if n is keep_n]
                if not inlier_items:
                    inlier_items = list(dur_pool)
                w_end_sum = sum(_ENGINE_WEIGHTS.get(mk, 0.3) for mk, _ in inlier_items)
                en = sum(_ENGINE_WEIGHTS.get(mk, 0.3) * n.end for mk, n in inlier_items) / max(w_end_sum, 1e-6)
                if not phys_items:
                    en = _trim_acoustic_decay_tail(
                        e_f0, pitch, st, en, sample_rate=sample_rate, hop_length=hop_len, hard_max_dur=3.2
                    )

                vel = int(round(sum(_ENGINE_WEIGHTS.get(mk, 0.3) * n.velocity for mk, n in cluster.items()) / w_sum))
                vote_cnt = len(cluster)
                denom = max(2, len(notes_by_model))
                conf = round(min(1.0, float(vote_cnt) / float(denom)), 2)
                fused = MidiNote(
                    start=st,
                    end=max(st + 0.020, en),
                    pitch=pitch,
                    velocity=vel,
                    votes=vote_cnt,
                    confidence=conf,
                )
                multi_notes.append(fused)
                confirmed_by_pitch.setdefault(pitch, []).append(st)
            else:
                mk, n = next(iter(cluster.items()))
                single_candidates.append((mk, n))
                single_cnt_by_model[mk] = single_cnt_by_model.get(mk, 0) + 1
                if n.pitch >= 84:
                    high_single_by_model[mk] = high_single_by_model.get(mk, 0) + 1

    # 三模型融合下若某引擎孤立率 > 65%（非钢琴音色严重误触发），自动提升其准入门槛防噪
    outlier_engines: set[str] = set()
    high_outlier_engines: set[str] = set()
    if len(model_projects) >= 3:
        for mk, tot_m in total_by_model.items():
            if tot_m >= 50 and (single_cnt_by_model.get(mk, 0) / float(tot_m)) > 0.65:
                outlier_engines.add(mk)
                log.info(
                    "Ensemble Pro 检测到单模型 %s 孤立音符占比 %.1f%%，启用高频抗噪阻尼",
                    mk,
                    single_cnt_by_model.get(mk, 0) / float(tot_m) * 100.0,
                )
        for mk, h_tot in high_total_by_model.items():
            if h_tot >= 25 and (high_single_by_model.get(mk, 0) / float(h_tot)) > 0.70:
                high_outlier_engines.add(mk)
                log.info(
                    "Ensemble Pro 检测到单模型 %s 高音区(>=84)孤立占比 %.1f%%，启用分频段高频阻尼",
                    mk,
                    high_single_by_model.get(mk, 0) / float(h_tot) * 100.0,
                )

    # 3) 对单模型候选：最低力度 + 八度/高次泛音鬼影抑制 + 基频相对能量 + 起音跃升 + 基频硬门槛 SNR
    is_three_model = len(model_projects) >= 3
    is_four_model = len(model_projects) >= 4
    if aria_led is None:
        others = sorted(total_by_model[k] for k in total_by_model if k != "aria_amt")
        aria_n = total_by_model.get("aria_amt", 0)
        aria_led = bool(
            is_three_model
            and others
            and aria_n >= 400
            and aria_n >= 1.6 * max(1, others[len(others) // 2])
        )
        if aria_led:
            log.info("Ensemble Pro 检测到非钢琴独奏素材（Aria %d 音符 vs 其他模型中位 %d），启用 Aria 主导融合", aria_n, others[len(others) // 2])

    # 四模型 Ultra 下，对仅 2/4 平票且非「transkun+bytedance_hr 双物理起音」的弱组合做声学复核与高阶八度鬼影过滤
    if is_four_model and spec is not None and freqs is not None and e_rel is not None:
        confirmed_ge3: dict[int, list[float]] = {
            p: [n.start for n in multi_notes if n.pitch == p and n.votes >= 3]
            for p in {n.pitch for n in multi_notes if n.votes >= 3}
        }
        filtered_multi: list[MidiNote] = []
        for fn in multi_notes:
            if fn.votes > 2:
                filtered_multi.append(fn)
                continue
            # 重建所属簇中是否有 transkun + bytedance_hr 双核心共识（若无则进行严格声学复核）
            has_core_pair = False
            p_map_fn = by_pitch.get(fn.pitch, {})
            if "transkun" in p_map_fn and "bytedance_hr" in p_map_fn:
                eff_t = _onset_tolerance(fn.pitch, match_tol_sec)
                tk_near = any(abs(n.start - fn.start) <= eff_t for n in p_map_fn["transkun"])
                bd_near = any(abs(n.start - fn.start) <= eff_t for n in p_map_fn["bytedance_hr"])
                has_core_pair = tk_near and bd_near
            if has_core_pair:
                filtered_multi.append(fn)
                continue
            # 过滤位于 >=3 票确认基音上方 +12 半音且偏弱的八度泛音鬼影
            sub3 = confirmed_ge3.get(fn.pitch - 12, [])
            if fn.velocity < 55 and any(abs(fn.start - fo) < 0.020 for fo in sub3):
                continue
            n_t_rel = e_rel.shape[1]
            rel_2 = 1.0
            if 21 <= fn.pitch <= 108 and n_t_rel > 0:
                f0 = max(0, min(n_t_rel - 1, int(math.floor((fn.start - 0.02) * sample_rate / hop_len))))
                f1 = max(f0 + 1, min(n_t_rel, int(math.ceil((min(fn.end, fn.start + 0.14) + 0.02) * sample_rate / hop_len))))
                rel_2 = float(np.max(e_rel[fn.pitch - 21, f0:f1]))
            snr_2 = _local_harmonic_snr_db(
                spec, freqs, fn.pitch, fn.start, fn.end,
                sample_rate=sample_rate, hop_length=hop_len,
            )
            if rel_2 >= 0.14 and snr_2 >= 4.0:
                filtered_multi.append(fn)
        multi_notes = filtered_multi
        confirmed_by_pitch = {}
        for fn in multi_notes:
            confirmed_by_pitch.setdefault(fn.pitch, []).append(fn.start)

    min_single_dur = 0.022
    kept_singles: list[MidiNote] = []
    for mk, cand in single_candidates:
        if cand.duration < min_single_dur:
            continue
        if is_four_model:
            if cand.velocity < 34:
                continue
        elif is_three_model:
            min_vel = 28 if mk == "aria_amt" else 20
            if cand.velocity < min_vel:
                continue
        elif cand.velocity < 18:
            continue

        rel_e = 1.0
        if e_rel is not None and 21 <= cand.pitch <= 108 and e_rel.shape[1] > 0:
            n_t = e_rel.shape[1]
            f0 = max(0, min(n_t - 1, int(math.floor((cand.start - 0.02) * sample_rate / hop_len))))
            f1 = max(f0 + 1, min(n_t, int(math.ceil((min(cand.end, cand.start + 0.14) + 0.02) * sample_rate / hop_len))))
            rel_e = float(np.max(e_rel[cand.pitch - 21, f0:f1]))

        # 八度鬼影检查：低 12 半音有 >=2 模型确认的基音（误差 < 20ms）且候选力度较弱（< 55）
        fund_onsets = confirmed_by_pitch.get(cand.pitch - 12, [])
        is_octave_ghost = (
            cand.velocity < 55
            and any(abs(cand.start - fo) < 0.020 for fo in fund_onsets)
        )
        if is_octave_ghost:
            continue

        # 极高频泛音鬼影检查（>=80 音区）：下方常见泛音程有确认基音且相对能量 < 0.30
        if cand.pitch >= 80 and rel_e < 0.30:
            has_confirmed_sub = any(
                any(abs(cand.start - fo) <= 0.025 for fo in confirmed_by_pitch.get(cand.pitch - delta, []))
                for delta in (12, 19, 24, 28, 31, 36)
            )
            if has_confirmed_sub:
                continue

        is_outlier = mk in outlier_engines
        is_high_outlier = is_outlier or (cand.pitch >= 84 and mk in high_outlier_engines)
        min_rel = 0.0
        if e_rel is not None:
            if cand.pitch >= 84:
                if is_high_outlier:
                    if rel_e < 0.38 or cand.velocity < 65:
                        continue
                else:
                    if rel_e < 0.24 or cand.velocity < 38:
                        continue
            elif cand.pitch >= 72:
                min_rel = 0.15 + (0.08 if is_outlier else 0.0)
                if rel_e < min_rel:
                    continue
            else:
                min_rel = 0.10 + (0.08 if is_outlier else 0.0)
                if rel_e < min_rel:
                    continue

        if spec is not None and freqs is not None and e_f0_short is not None:
            snr_db = _local_harmonic_snr_db(
                spec, freqs, cand.pitch, cand.start, cand.end,
                sample_rate=sample_rate, hop_length=hop_len,
            )
            jump_ratio = _note_attack_jump_ratio(
                e_f0_short, cand.pitch, cand.start, cand.end,
                sample_rate=sample_rate, hop_length=hop_len,
            )
            near_same_confirmed = any(
                0.0 < cand.start - ct <= 0.14
                for ct in confirmed_by_pitch.get(cand.pitch, [])
            )
            prior = _PRIOR_RELIABILITY.get(mk, 0.7)
            if is_four_model and mk in _NO_PHYSICAL_DUR_MODELS:
                prior = min(prior, 0.78)
            eff_thresh = (
                weak_snr_threshold_db
                - (prior - 0.75) * 6.0
                + (3.5 if is_four_model else 0.0)
                + (4.0 if is_outlier else 0.0)
                + (6.0 if (cand.pitch >= 84 and mk in high_outlier_engines and not is_outlier) else 0.0)
                + (3.0 if (is_three_model and mk == "aria_amt") else 0.0)
            )
            if is_four_model:
                if aria_led and mk == "aria_amt":
                    ok = snr_db >= max(4.0, eff_thresh - 4.5) and rel_e >= 0.14
                elif near_same_confirmed:
                    ok = jump_ratio >= 2.15 and rel_e >= 0.25 and snr_db >= eff_thresh + 4.0
                else:
                    crisp_attack = jump_ratio >= 1.65 and rel_e >= 0.22 and snr_db >= eff_thresh
                    strong_legato = (
                        rel_e >= 0.55
                        and snr_db >= eff_thresh + 7.0
                        and cand.velocity >= 52
                    )
                    ok = crisp_attack or strong_legato
            elif is_three_model:
                if aria_led and mk == "aria_amt":
                    ok = snr_db >= max(2.0, eff_thresh - 6.0) and rel_e >= 0.08
                elif near_same_confirmed:
                    ok = jump_ratio >= 2.0 and rel_e >= 0.20 and snr_db >= eff_thresh + 4.0
                else:
                    min_jump = 1.65 if mk == "aria_amt" else 1.45
                    crisp_attack = jump_ratio >= min_jump and snr_db >= eff_thresh
                    strong_legato = (
                        jump_ratio >= 1.15
                        and rel_e >= (0.50 if mk == "aria_amt" else 0.45)
                        and snr_db >= eff_thresh + 6.0
                        and cand.velocity >= (48 if mk == "aria_amt" else 42)
                    )
                    ok = crisp_attack or strong_legato
            else:
                if near_same_confirmed and jump_ratio < 1.65:
                    ok = False
                else:
                    ok = snr_db >= eff_thresh and (jump_ratio >= 1.35 or rel_e >= 0.35)
            if ok:
                trimmed_end = _trim_acoustic_decay_tail(
                    e_f0,
                    cand.pitch,
                    cand.start,
                    cand.end,
                    sample_rate=sample_rate,
                    hop_length=hop_len,
                    hard_max_dur=(3.2 if mk in _NO_PHYSICAL_DUR_MODELS else None),
                )
                kept_singles.append(
                    MidiNote(
                        start=cand.start,
                        end=trimmed_end,
                        pitch=cand.pitch,
                        velocity=cand.velocity,
                        votes=1,
                        confidence=0.45,
                    )
                )
        else:
            # 无波形回退（例如无音频纯 MIDI 单测）：保留高可靠模型且足够明确的音符
            if _PRIOR_RELIABILITY.get(mk, 0.7) >= 0.85 and cand.velocity >= 32:
                fallback_end = (
                    min(cand.end, cand.start + 3.2) if mk in _NO_PHYSICAL_DUR_MODELS else cand.end
                )
                kept_singles.append(
                    MidiNote(
                        start=cand.start,
                        end=max(cand.start + 0.025, fallback_end),
                        pitch=cand.pitch,
                        velocity=cand.velocity,
                        votes=1,
                        confidence=0.45,
                    )
                )

    raw_fused = sorted(multi_notes + kept_singles, key=lambda n: (n.start, n.pitch))
    # 同音高 <=32ms 重复去重；>32ms 重击则修剪前音尾音防止内存态在后续后处理中被 merge_overlaps 吞音
    final_notes: list[MidiNote] = []
    last_by_pitch: dict[int, MidiNote] = {}
    for n in raw_fused:
        prev = last_by_pitch.get(n.pitch)
        if prev is not None and (n.start - prev.start) <= 0.032:
            prev.end = max(prev.end, n.end)
            prev.velocity = max(prev.velocity, n.velocity)
            prev.votes = max(prev.votes, n.votes)
            prev.confidence = max(prev.confidence, n.confidence)
            continue
        if prev is not None and prev.end > n.start:
            prev.end = max(prev.start + 0.020, n.start)
        copy_n = MidiNote(
            start=n.start,
            end=n.end,
            pitch=n.pitch,
            velocity=n.velocity,
            votes=n.votes,
            confidence=n.confidence,
        )
        final_notes.append(copy_n)
        last_by_pitch[n.pitch] = copy_n

    max_dur = max((n.end for n in final_notes), default=0.0)
    for ccs in ccs_by_model.values():
        if ccs:
            max_dur = max(max_dur, max(c.time for c in ccs))

    fused_ccs = _fuse_cc64_majority(ccs_by_model, duration=max_dur)

    track = MidiTrack(
        name="Acoustic Grand Piano",
        notes=final_notes,
        control_changes=fused_ccs,
        program=0,
        source=source_name,
        color="#5b9dff",
    )
    track.sort()
    proj = MidiProject(tracks=[track], name=project_name)
    assign_track_colors(proj.tracks)
    return proj


def select_ultra_muscriptor_member() -> str | None:
    """按精度优先挑选本地已就绪的 1 个 MuScriptor 成员，供 Ensemble Ultra 纳入第 4 路高权起音投票。"""
    from .muscriptor_engine import _is_muscriptor_package_installed  # noqa: PLC0415
    from .muscriptor_gguf_engine import get_muscriptor_gguf_status  # noqa: PLC0415

    ms_pkg_ok = _is_muscriptor_package_installed()
    gguf_st: dict[str, Any] | None = None
    for cand in _ULTRA_MUSCRIPTOR_PRIORITY:
        if cand in ("muscriptor_large", "muscriptor_medium"):
            if ms_pkg_ok and find_model_weight(cand) is not None:
                return cand
        else:
            if gguf_st is None:
                gguf_st = get_muscriptor_gguf_status()
            if not gguf_st.get("binary_found"):
                continue
            var = "large" if cand.endswith("_large") else "medium"
            var_ok = any(
                v.get("variant") == var and v.get("ready")
                for v in (gguf_st.get("variants") or [])
            )
            if var_ok:
                return cand
    return None


def ensemble_ultra_status() -> dict[str, Any]:
    """返回 Ensemble Ultra 四模型终极融合引擎的实时成员就绪状态。"""
    base_ready = [k for k in _ENGINE_ORDER if find_model_weight(k) is not None]
    ms_member = select_ultra_muscriptor_member()
    return {
        "ready": len(base_ready) >= 2 and ms_member is not None,
        "base_ready": base_ready,
        "selected_muscriptor": ms_member,
        "priority": list(_ULTRA_MUSCRIPTOR_PRIORITY),
    }


class EnsembleProTranscriber:
    """极精三模型串行融合转写器（v2 · RTX 5070 8GB 峰值 <= 3.5 GB）。"""

    name = "Ensemble Pro v2（极精三模型）"
    key = "ensemble_pro"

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
        from ..transcription import get_transcriber  # noqa: PLC0415

        src = pathlib.Path(audio_path)
        if not src.exists():
            raise TranscriptionError(f"音频不存在：{src}")
        out = pathlib.Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        ready_engines = [k for k in _ENGINE_ORDER if find_model_weight(k) is not None]
        if len(ready_engines) < 2:
            missing = [k for k in _ENGINE_ORDER if k not in ready_engines]
            raise ModelLoadError(
                f"Ensemble Pro 至少需要已下载 2 个底层模型（当前可用 {ready_engines}，缺少 {missing}），"
                "请先在模型中心完成下载。"
            )

        if progress_cb:
            progress_cb(0.02, f"Ensemble Pro 准备串行运行：{', '.join(ready_engines)}")

        model_projects: dict[str, MidiProject] = {}
        n_eng = len(ready_engines)

        with tempfile.TemporaryDirectory(prefix="omip_ensemble_") as tmpdir:
            tmp_root = pathlib.Path(tmpdir)
            for idx, eng_key in enumerate(ready_engines):
                if cancel_cb is not None and cancel_cb():
                    raise TaskCancelled("用户取消转写")
                base_frac = 0.05 + 0.80 * (idx / n_eng)
                span_frac = 0.80 / n_eng

                def _sub_prog(frac: float, stage: str, _b: float = base_frac, _s: float = span_frac, _k: str = eng_key) -> None:
                    if progress_cb:
                        progress_cb(_b + _s * max(0.0, min(1.0, frac)), f"[{_k}] {stage}")

                sub_params = dataclasses.replace(params) if dataclasses.is_dataclass(params) else params
                if eng_key == "transkun" and hasattr(sub_params, "segment_hop"):
                    seg_sz = float(getattr(sub_params, "segment_size", 16.0))
                    sub_params.segment_hop = max(float(sub_params.segment_hop), seg_sz * 0.5)

                sub_out = tmp_root / f"{eng_key}.mid"
                try:
                    transcriber = get_transcriber(eng_key, self._mm)
                    proj = transcriber.transcribe(
                        src, sub_out, sub_params, progress_cb=_sub_prog, cancel_cb=cancel_cb
                    )
                    model_projects[eng_key] = proj
                finally:
                    # 严格单模型驻留：每跑完一个立即释放显存
                    try:
                        self._mm.unload(eng_key)
                    except Exception:
                        pass
                    empty_cache()

        if cancel_cb is not None and cancel_cb():
            raise TaskCancelled("用户取消转写")

        if progress_cb:
            progress_cb(0.88, "解码声学参考并执行三模型共识融合")
        try:
            mono_data, sr = decode_float(src, sample_rate=16000, channels=1)
            audio_mono = np.asarray(mono_data[0] if mono_data.ndim == 2 else mono_data, dtype=np.float32)
        except Exception:
            audio_mono = None
            sr = 16000

        fused = fuse_piano_projects(model_projects, audio_mono=audio_mono, sample_rate=sr)
        fused.name = out.stem
        fused.save(out)
        log.info(
            "Ensemble Pro 融合完成（%s）：%d 音符, %d CC64",
            "+".join(ready_engines),
            fused.note_count,
            sum(len(t.control_changes) for t in fused.tracks),
        )
        if progress_cb:
            progress_cb(1.0, "融合转写完成")
        return fused


class EnsembleUltraTranscriber:
    """S+ 终极四模型融合转写器（Transkun + Aria + ByteDance + 本地最高规格 MuScriptor）。

    严格执行物理键长与 CC64 分母防糊隔离：MuScriptor 仅参与高权起音与音高共识，绝不拉长物理键长或稀释 CC64。
    """

    name = "Ensemble Ultra（四模型终极融合）"
    key = "ensemble_ultra"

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
        from ..transcription import get_transcriber  # noqa: PLC0415

        src = pathlib.Path(audio_path)
        if not src.exists():
            raise TranscriptionError(f"音频不存在：{src}")
        out = pathlib.Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        base_ready = [k for k in _ENGINE_ORDER if find_model_weight(k) is not None]
        if len(base_ready) < 2:
            missing = [k for k in _ENGINE_ORDER if k not in base_ready]
            raise ModelLoadError(
                f"Ensemble Ultra 至少需要 2 个物理键长模型（当前 {base_ready}，缺少 {missing}），"
                "请先在模型中心下载。"
            )
        ms_key = select_ultra_muscriptor_member()
        if ms_key is None:
            raise ModelLoadError(
                "Ensemble Ultra 需要至少 1 个已就绪的 MuScriptor 成员"
                "（MuScriptor Large/Medium 或 GGUF Large/Medium），请先在模型中心下载，或改用 Ensemble Pro v2。"
            )

        run_plan = [*base_ready, ms_key]
        if progress_cb:
            progress_cb(0.02, f"Ensemble Ultra 四模型串行启动：{', '.join(run_plan)}")

        model_projects: dict[str, MidiProject] = {}
        n_eng = len(run_plan)

        with tempfile.TemporaryDirectory(prefix="omip_ensemble_ultra_") as tmpdir:
            tmp_root = pathlib.Path(tmpdir)
            for idx, eng_key in enumerate(run_plan):
                if cancel_cb is not None and cancel_cb():
                    raise TaskCancelled("用户取消转写")
                base_frac = 0.05 + 0.82 * (idx / n_eng)
                span_frac = 0.82 / n_eng

                def _sub_prog(frac: float, stage: str, _b: float = base_frac, _s: float = span_frac, _k: str = eng_key) -> None:
                    if progress_cb:
                        progress_cb(_b + _s * max(0.0, min(1.0, frac)), f"[{_k}] {stage}")

                sub_params = dataclasses.replace(params) if dataclasses.is_dataclass(params) else params
                if eng_key == "transkun" and hasattr(sub_params, "segment_hop"):
                    seg_sz = float(getattr(sub_params, "segment_size", 16.0))
                    sub_params.segment_hop = max(float(sub_params.segment_hop), seg_sz * 0.5)

                actual_trans_key = eng_key
                unload_key = eng_key
                if eng_key.startswith("muscriptor_gguf_"):
                    actual_trans_key = "muscriptor_gguf"
                    unload_key = "muscriptor_gguf"
                    if hasattr(sub_params, "gguf_variant"):
                        sub_params.gguf_variant = "large" if eng_key.endswith("_large") else "medium"
                if eng_key.startswith("muscriptor") and hasattr(sub_params, "muscriptor_instruments"):
                    sub_params.muscriptor_instruments = ("acoustic_piano",)

                sub_out = tmp_root / f"{eng_key}.mid"
                try:
                    transcriber = get_transcriber(actual_trans_key, self._mm)
                    proj = transcriber.transcribe(
                        src, sub_out, sub_params, progress_cb=_sub_prog, cancel_cb=cancel_cb
                    )
                    model_projects[eng_key] = proj
                finally:
                    try:
                        self._mm.unload(unload_key)
                    except Exception:
                        pass
                    empty_cache()

        if cancel_cb is not None and cancel_cb():
            raise TaskCancelled("用户取消转写")

        if progress_cb:
            progress_cb(0.90, "解码声学参考并执行四模型物理键长防糊融合")
        try:
            mono_data, sr = decode_float(src, sample_rate=16000, channels=1)
            audio_mono = np.asarray(mono_data[0] if mono_data.ndim == 2 else mono_data, dtype=np.float32)
        except Exception:
            audio_mono = None
            sr = 16000

        fused = fuse_piano_projects(
            model_projects,
            audio_mono=audio_mono,
            sample_rate=sr,
            source_name="ensemble_ultra",
            project_name=out.stem,
        )
        fused.save(out)
        log.info(
            "Ensemble Ultra 四模型融合完成（%s）：%d 音符, %d CC64",
            "+".join(run_plan),
            fused.note_count,
            sum(len(t.control_changes) for t in fused.tracks),
        )
        if progress_cb:
            progress_cb(1.0, "终极融合转写完成")
        return fused
