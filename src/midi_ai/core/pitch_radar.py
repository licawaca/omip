"""透视眼扒谱引擎：原曲 88 键 CQT 频谱热力图 + 错音/漏音自动雷达分析。"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import pathlib
import threading
from typing import Any

import numpy as np

from ..config import CACHE_DIR
from ..logging_setup import get_logger
from .audio import decode_float
from .midi_project import MidiProject

log = get_logger("pitch_radar")

SPEC_MIN_PITCH = 21  # A0
SPEC_MAX_PITCH = 108  # C8
SPEC_N_BINS = SPEC_MAX_PITCH - SPEC_MIN_PITCH + 1  # 88
SPEC_SCHEMA_VERSION = 1


def _spec_cache_path(audio_path: pathlib.Path, *, fps: int, min_pitch: int, max_pitch: int) -> pathlib.Path:
    st = audio_path.stat()
    sig = f"{SPEC_SCHEMA_VERSION}:{audio_path.resolve()}:{st.st_size}:{int(st.st_mtime_ns)}:{fps}:{min_pitch}:{max_pitch}"
    digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:24]
    return CACHE_DIR / "spectrograms" / f"{digest}.json"


def compute_piano_spectrogram(
    audio_path: str | pathlib.Path,
    *,
    fps: int = 20,
    min_pitch: int = SPEC_MIN_PITCH,
    max_pitch: int = SPEC_MAX_PITCH,
    max_frames: int = 6000,
    use_cache: bool = True,
) -> dict[str, Any]:
    """计算 88 键 CQT 音高能量热力图并压缩为 uint8 base64 矩阵（按文件缓存）。"""
    src = pathlib.Path(audio_path)
    if not src.is_file():
        raise FileNotFoundError(f"音频不存在：{src}")

    n_bins = max(12, int(max_pitch) - int(min_pitch) + 1)
    cache_file = _spec_cache_path(src, fps=int(fps), min_pitch=int(min_pitch), max_pitch=int(max_pitch))
    if use_cache and cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if (
                isinstance(cached, dict)
                and cached.get("version") == SPEC_SCHEMA_VERSION
                and cached.get("n_bins") == n_bins
                and cached.get("data_b64")
            ):
                return cached
        except Exception:  # noqa: BLE001
            pass

    sr = 22050
    y, actual_sr = decode_float(src, sample_rate=sr, channels=1)
    arr = np.asarray(y, dtype=np.float32).reshape(-1)
    sr = int(actual_sr or sr)
    duration = float(arr.shape[0]) / float(sr) if sr > 0 else 0.0

    if arr.size == 0 or duration <= 0.0:
        empty = np.zeros((n_bins, 1), dtype=np.uint8)
        return {
            "version": SPEC_SCHEMA_VERSION,
            "min_pitch": int(min_pitch),
            "max_pitch": int(max_pitch),
            "n_bins": n_bins,
            "n_frames": 1,
            "time_step": 1.0 / max(1, int(fps)),
            "duration": duration,
            "data_b64": base64.b64encode(empty.tobytes()).decode("ascii"),
        }

    # librosa.cqt 的 hop_length 需整除 2^(n_octaves-1)=64 以确保多尺度下采样精准对齐
    target_step = 1.0 / max(4, min(50, int(fps)))
    min_step_for_cap = duration / float(max(200, int(max_frames)))
    eff_step = max(target_step, min_step_for_cap)
    raw_hop = max(256, int(round(eff_step * sr)))
    align = 64
    hop_length = max(align, int(math.ceil(raw_hop / align)) * align)
    time_step = float(hop_length) / float(sr)
    expected_frames = max(1, int(math.ceil(arr.shape[0] / float(hop_length))))

    # 极短音频保证足够长度以支持低频 CQT 窗
    min_samples = max(arr.shape[0], sr * 2)
    padded = np.pad(arr, (0, min_samples - arr.shape[0])) if arr.shape[0] < min_samples else arr

    import librosa  # noqa: PLC0415

    fmin = float(librosa.midi_to_hz(int(min_pitch)))
    cqt = librosa.cqt(
        padded,
        sr=sr,
        hop_length=hop_length,
        fmin=fmin,
        n_bins=n_bins,
        bins_per_octave=12,
    )
    mag = np.abs(cqt)[:, :expected_frames]
    if mag.shape[1] == 0:
        mag = np.zeros((n_bins, 1), dtype=np.float32)

    peak = float(np.percentile(mag, 99.5)) if mag.size else 0.0
    if peak <= 1e-8:
        peak = float(np.max(mag)) if mag.size else 1.0
    peak = max(peak, 1e-6)
    db = 20.0 * np.log10(np.maximum(mag, 1e-7) / peak)
    # [-45dB, 0dB] -> [0, 255]
    norm = np.clip((db + 45.0) / 45.0, 0.0, 1.0)
    u8 = np.ascontiguousarray(np.round(norm * 255.0).astype(np.uint8))

    result = {
        "version": SPEC_SCHEMA_VERSION,
        "min_pitch": int(min_pitch),
        "max_pitch": int(max_pitch),
        "n_bins": int(u8.shape[0]),
        "n_frames": int(u8.shape[1]),
        "time_step": time_step,
        "duration": duration,
        "data_b64": base64.b64encode(u8.tobytes()).decode("ascii"),
    }

    if use_cache:
        tmp = cache_file.with_name(f".{cache_file.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, cache_file)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return result


def decode_spectrogram_matrix(spec: dict[str, Any] | None) -> np.ndarray | None:
    if not isinstance(spec, dict):
        return None
    b64 = spec.get("data_b64")
    n_bins = int(spec.get("n_bins") or 0)
    n_frames = int(spec.get("n_frames") or 0)
    if not b64 or n_bins <= 0 or n_frames <= 0:
        return None
    raw = base64.b64decode(b64)
    if len(raw) != n_bins * n_frames:
        return None
    return np.frombuffer(raw, dtype=np.uint8).reshape((n_bins, n_frames))


def analyze_pitch_radar(
    project: MidiProject,
    spec: dict[str, Any] | None = None,
    *,
    max_missed: int = 60,
) -> dict[str, Any]:
    """结合三模型共识投票与原曲 CQT 频谱热力图，生成错音/漏音可疑雷达报告。"""
    mat = decode_spectrogram_matrix(spec)
    min_pitch = int(spec.get("min_pitch", SPEC_MIN_PITCH)) if isinstance(spec, dict) else SPEC_MIN_PITCH
    max_pitch = int(spec.get("max_pitch", SPEC_MAX_PITCH)) if isinstance(spec, dict) else SPEC_MAX_PITCH
    time_step = float(spec.get("time_step", 0.05)) if isinstance(spec, dict) else 0.05
    n_frames = int(mat.shape[1]) if mat is not None else 0

    suspect_notes: list[dict[str, Any]] = []
    covered = np.zeros_like(mat, dtype=bool) if mat is not None else None

    for tr_idx, tr in enumerate(project.tracks):
        if tr.is_drum:
            continue
        for n_idx, n in enumerate(tr.notes):
            votes = int(getattr(n, "votes", 0))
            conf = float(getattr(n, "confidence", 1.0))

            local_energy = 255
            neighbor_energy = 255
            if mat is not None and n_frames > 0 and min_pitch <= n.pitch <= max_pitch:
                row = n.pitch - min_pitch
                f0 = max(0, min(n_frames - 1, int(math.floor(max(0.0, n.start - 0.03) / time_step))))
                attack_end = min(n.end, n.start + 0.16) + 0.03
                f1 = max(f0 + 1, min(n_frames, int(math.ceil(attack_end / time_step))))
                local_energy = int(np.max(mat[row, f0:f1]))
                r_lo = max(0, row - 1)
                r_hi = min(mat.shape[0], row + 2)
                neighbor_energy = int(np.max(mat[r_lo:r_hi, f0:f1]))

                if covered is not None:
                    c0 = max(0, min(n_frames - 1, int(math.floor(max(0.0, n.start - 0.08) / time_step))))
                    c1 = max(c0 + 1, min(n_frames, int(math.ceil((n.end + 0.08) / time_step))))
                    covered[row, c0:c1] = True

            reason = ""
            severity = ""
            kind = ""
            if mat is not None and local_energy < 34 and neighbor_energy < 48 and votes <= 1:
                severity = "high"
                kind = "ghost_note"
                reason = "原曲对应频谱能量极弱，疑似多画鬼音/错音"
            elif votes == 1:
                severity = "warn"
                kind = "low_consensus"
                reason = "仅单模型检出（三模型意见不一致）"
            elif votes == 2 and conf < 0.68 and local_energy < 70:
                severity = "warn"
                kind = "weak_consensus"
                reason = "双模型一致但原曲能量偏弱，建议听校确认"

            if reason:
                suspect_notes.append({
                    "id": f"sus-{tr_idx}-{n_idx}",
                    "track_index": tr_idx,
                    "note_index": n_idx,
                    "start": round(float(n.start), 4),
                    "end": round(float(n.end), 4),
                    "pitch": int(n.pitch),
                    "velocity": int(n.velocity),
                    "votes": votes,
                    "confidence": round(conf, 3),
                    "energy": local_energy,
                    "severity": severity,
                    "kind": kind,
                    "reason": reason,
                })

    missed_regions: list[dict[str, Any]] = []
    if mat is not None and covered is not None and n_frames > 0:
        min_frames = max(2, int(math.ceil(0.11 / time_step)))
        gap_merge_frames = max(1, int(round(0.14 / time_step)))
        energy_thresh = 165

        raw_missed: list[dict[str, Any]] = []
        for row in range(mat.shape[0]):
            pitch = min_pitch + row
            row_e = mat[row]
            # 对显著峰值点才纳入疑似漏音（避开相邻半音旁瓣泄漏）
            up_e = mat[row + 1] if row + 1 < mat.shape[0] else np.zeros_like(row_e)
            dn_e = mat[row - 1] if row - 1 >= 0 else np.zeros_like(row_e)
            is_local_peak = (row_e >= up_e) & (row_e >= dn_e)
            cand_mask = (~covered[row]) & (row_e >= energy_thresh) & is_local_peak

            # 提取连续 True 段，并允许极短间隙合并
            spans: list[tuple[int, int]] = []
            i = 0
            while i < n_frames:
                if not cand_mask[i]:
                    i += 1
                    continue
                j = i + 1
                while j < n_frames:
                    if cand_mask[j]:
                        j += 1
                        continue
                    # 向前探测短暂间隙是否立刻复现
                    look = min(n_frames, j + gap_merge_frames + 1)
                    if np.any(cand_mask[j:look]):
                        nxt = j + int(np.argmax(cand_mask[j:look]))
                        if not covered[row, j:nxt].any():
                            j = nxt + 1
                            continue
                    break
                if (j - i) >= min_frames:
                    spans.append((i, j))
                i = j

            for s_f, e_f in spans:
                seg_e = row_e[s_f:e_f]
                mean_e = float(np.mean(seg_e))
                max_e = int(np.max(seg_e))
                # 低音区（< A2）共鸣与残留贝斯/底鼓极易触发误报，收紧阈值与连续窗要求
                if pitch < 45:
                    if (e_f - s_f) < max(min_frames + 1, int(math.ceil(0.16 / time_step))) or max_e < 195:
                        continue
                    pad_f0 = max(0, s_f - int(round(0.25 / time_step)))
                    pad_f1 = min(n_frames, e_f + int(round(0.25 / time_step)))
                    bass_neighbor_cov = any(
                        0 <= nr < mat.shape[0] and np.any(covered[nr, pad_f0:pad_f1])
                        for nr in range(row - 2, row + 3)
                    )
                    if bass_neighbor_cov and max_e < 225:
                        continue

                # 泛音过滤：若低 12 / 19 / 24 半音存在已覆盖基音且能量不低于本窗 75%，视为自然泛音而非漏音
                is_overtone = False
                for harmonic_off in (12, 19, 24):
                    if row >= harmonic_off:
                        sub_row = row - harmonic_off
                        if np.any(covered[sub_row, s_f:e_f]):
                            sub_mean = float(np.mean(mat[sub_row, s_f:e_f]))
                            thresh_ratio = 0.85 if harmonic_off == 12 else 0.75
                            if sub_mean >= mean_e * thresh_ratio:
                                is_overtone = True
                                break
                if is_overtone:
                    continue

                # 相邻半音已有覆盖音符时也提高要求（避免滑音/颤音扩展误报）
                adj_covered = False
                if row > 0 and np.any(covered[row - 1, s_f:e_f]):
                    adj_covered = True
                if row + 1 < mat.shape[0] and np.any(covered[row + 1, s_f:e_f]):
                    adj_covered = True
                if adj_covered and max_e < 205:
                    continue

                t0 = float(s_f * time_step)
                t1 = float(e_f * time_step)
                score = round((mean_e / 255.0) * min(2.0, (t1 - t0) / 0.25), 3)
                raw_missed.append({
                    "id": "",
                    "start": round(t0, 4),
                    "end": round(t1, 4),
                    "pitch": int(pitch),
                    "max_energy": max_e,
                    "mean_energy": round(mean_e, 1),
                    "score": score,
                    "reason": "原曲存在明显基频能量但该音高处暂无音符",
                })

        raw_missed.sort(key=lambda item: (-float(item["score"]), float(item["start"])))
        missed_regions = raw_missed[: max(1, int(max_missed))]
        missed_regions.sort(key=lambda item: (float(item["start"]), int(item["pitch"])))
        for idx, m in enumerate(missed_regions):
            m["id"] = f"miss-{idx}"

    suspect_notes.sort(key=lambda item: (float(item["start"]), int(item["pitch"])))

    hotspots: list[dict[str, Any]] = []
    for s in suspect_notes:
        hotspots.append({
            "id": s["id"],
            "type": "suspect",
            "severity": s["severity"],
            "start": s["start"],
            "end": s["end"],
            "pitch": s["pitch"],
            "reason": s["reason"],
        })
    for m in missed_regions:
        hotspots.append({
            "id": m["id"],
            "type": "missed",
            "severity": "high" if m["score"] >= 1.1 else "warn",
            "start": m["start"],
            "end": m["end"],
            "pitch": m["pitch"],
            "reason": m["reason"],
        })
    hotspots.sort(key=lambda item: (float(item["start"]), int(item["pitch"])))

    # 把分散或扎堆的红点自动聚团成 2.5–8 秒的问题段落，供一键选区/跳转修复使用
    hotspot_clusters: list[dict[str, Any]] = []
    if hotspots:
        groups: list[list[dict[str, Any]]] = []
        for h in hotspots:
            if not groups:
                groups.append([h])
                continue
            prev_group = groups[-1]
            prev_end = max(float(item["end"]) for item in prev_group)
            group_start = min(float(item["start"]) for item in prev_group)
            if float(h["start"]) - prev_end <= 1.6 and (float(h["end"]) - group_start) <= 6.2:
                prev_group.append(h)
            else:
                groups.append([h])

        for idx, grp in enumerate(groups):
            raw_s = min(float(item["start"]) for item in grp)
            raw_e = max(float(item["end"]) for item in grp)
            c_start = max(0.0, raw_s - 0.9)
            c_end = raw_e + 0.9
            if (c_end - c_start) < 2.5:
                mid = 0.5 * (c_start + c_end)
                c_start = max(0.0, mid - 1.25)
                c_end = c_start + 2.5
            # 对极长段落按 <= 7.0s 切分，避免局部重扒负担过重
            seg_start = c_start
            sub_idx = 0
            while seg_start < c_end - 0.25:
                seg_end = min(c_end, seg_start + 7.0)
                if (c_end - seg_end) < 1.2:
                    seg_end = c_end
                sub_items = [
                    it for it in grp if float(it["end"]) >= seg_start and float(it["start"]) <= seg_end
                ] or grp
                sus_cnt = sum(1 for it in sub_items if it["type"] == "suspect")
                miss_cnt = sum(1 for it in sub_items if it["type"] == "missed")
                sev = "high" if any(it["severity"] == "high" for it in sub_items) else "warn"
                pitches = sorted(int(it["pitch"]) for it in sub_items)
                sample_pitch = pitches[len(pitches) // 2] if pitches else 60
                hotspot_clusters.append({
                    "id": f"cluster-{idx}-{sub_idx}",
                    "start": round(seg_start, 3),
                    "end": round(seg_end, 3),
                    "hotspot_count": len(sub_items),
                    "suspect_count": sus_cnt,
                    "missed_count": miss_cnt,
                    "severity": sev,
                    "sample_pitch": sample_pitch,
                })
                if seg_end >= c_end:
                    break
                seg_start = seg_end
                sub_idx += 1

    return {
        "suspect_notes": suspect_notes,
        "missed_regions": missed_regions,
        "hotspots": hotspots,
        "hotspot_clusters": hotspot_clusters,
        "summary": {
            "suspect_count": len(suspect_notes),
            "missed_count": len(missed_regions),
            "total_hotspots": len(hotspots),
            "cluster_count": len(hotspot_clusters),
        },
    }
