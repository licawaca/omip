"""深度学习节拍追踪 (Beat This) + 可变 Tempo Map + 拍号推断 + 和弦进行自动识别。"""

from __future__ import annotations

import copy
import math
import pathlib
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..config import beat_this_weight_path, find_model_weight
from ..logging_setup import get_logger
from .audio import _read_with_soundfile, decode_float
from .gpu import is_gpu_device
from .fingering import assign_fingering
from .hand_separation import separate_hands
from .midi_project import (
    ChordEvent,
    MidiNote,
    MidiProject,
    TempoEvent,
    TimeSignatureEvent,
)

log = get_logger("beat_and_chords")

_BEAT_SR = 22050
_PC_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

_CHORD_TEMPLATES: tuple[tuple[str, frozenset[int], float], ...] = (
    ("", frozenset({0, 4, 7}), 0.0),
    ("m", frozenset({0, 3, 7}), 0.0),
    ("7", frozenset({0, 4, 7, 10}), 0.035),
    ("maj7", frozenset({0, 4, 7, 11}), 0.035),
    ("m7", frozenset({0, 3, 7, 10}), 0.035),
    ("dim", frozenset({0, 3, 6}), 0.06),
    ("aug", frozenset({0, 4, 8}), 0.08),
    ("sus4", frozenset({0, 5, 7}), 0.055),
    ("sus2", frozenset({0, 2, 7}), 0.055),
)


@dataclass
class BeatAnalysisResult:
    beats: list[float] = field(default_factory=list)
    downbeats: list[float] = field(default_factory=list)
    tempo: float = 120.0
    tempo_map: list[TempoEvent] = field(default_factory=list)
    time_signatures: list[TimeSignatureEvent] = field(default_factory=list)
    method: str = "librosa"


def _has_local_beat_this_weights() -> bool:
    if pathlib.Path(beat_this_weight_path()).is_file():
        return True
    try:
        import torch  # noqa: PLC0415

        hub_ckpt = pathlib.Path(torch.hub.get_dir()) / "checkpoints" / "beat_this-final0.ckpt"
        return hub_ckpt.is_file()
    except Exception:  # noqa: BLE001
        return False


def _load_mono_audio(audio_path: pathlib.Path, *, max_seconds: float = 480.0) -> tuple[np.ndarray, int]:
    fast = _read_with_soundfile(
        audio_path, sample_rate=_BEAT_SR, channels=1, max_seconds=max_seconds
    )
    if fast is not None:
        y, sr = fast
    else:
        y, sr = decode_float(audio_path, sample_rate=_BEAT_SR, channels=1)
    arr = np.asarray(y, dtype=np.float32).reshape(-1)
    if max_seconds > 0 and arr.size > int(max_seconds * sr):
        arr = arr[: int(max_seconds * sr)]
    return arr, int(sr)


def _postprocess_beats_and_meter(
    beats_raw: list[float],
    downbeats_raw: list[float],
    *,
    fallback_bpm: float = 120.0,
) -> tuple[list[float], list[float], float, list[TempoEvent], list[TimeSignatureEvent]]:
    beats = sorted({round(float(t), 4) for t in beats_raw if math.isfinite(t) and t >= 0.0})
    downbeats = sorted({round(float(t), 4) for t in downbeats_raw if math.isfinite(t) and t >= 0.0})

    if not beats:
        step = 60.0 / max(40.0, min(240.0, float(fallback_bpm or 120.0)))
        beats = [round(i * step, 4) for i in range(16)]
    if not downbeats and beats:
        downbeats = beats[::4]

    # 计算平滑分段 Tempo Map
    inst_bpms: list[tuple[float, float]] = []
    for i in range(len(beats) - 1):
        dt = beats[i + 1] - beats[i]
        if 0.15 <= dt <= 2.5:
            bpm_i = max(20.0, min(400.0, 60.0 / dt))
            inst_bpms.append((beats[i], bpm_i))

    if not inst_bpms:
        med_bpm = round(max(20.0, min(400.0, float(fallback_bpm or 120.0))), 1)
        tempo_map = [TempoEvent(time=0.0, bpm=med_bpm)]
    else:
        raw_vals = [b for _, b in inst_bpms]
        med_bpm = round(float(np.median(raw_vals)), 1)
        smoothed: list[tuple[float, float]] = []
        for i, (t_i, _) in enumerate(inst_bpms):
            lo = max(0, i - 1)
            hi = min(len(raw_vals), i + 2)
            val = round(float(np.median(raw_vals[lo:hi])), 1)
            smoothed.append((t_i, val))
        tempo_map = [TempoEvent(time=0.0, bpm=smoothed[0][1])]
        for t_i, val in smoothed[1:]:
            if abs(val - tempo_map[-1].bpm) >= 2.0:
                tempo_map.append(TempoEvent(time=t_i, bpm=val))

    # 从 beats / downbeats 推断真实拍号（支持段落变拍号）
    bar_counts: list[tuple[float, int]] = []
    if len(downbeats) >= 2 and len(beats) >= 3:
        for i in range(len(downbeats) - 1):
            db0 = downbeats[i] - 0.04
            db1 = downbeats[i + 1] - 0.04
            cnt = sum(1 for b in beats if db0 <= b < db1)
            if 2 <= cnt <= 8:
                bar_counts.append((downbeats[i], cnt))

    def _cnt_to_ts(cnt: int) -> tuple[int, int]:
        if cnt == 6:
            return 6, 8
        if cnt == 3:
            return (6, 8) if med_bpm >= 145.0 else (3, 4)
        if cnt == 2:
            return 2, 4
        if cnt == 5:
            return 5, 4
        return 4, 4

    if not bar_counts:
        time_signatures = [TimeSignatureEvent(time=0.0, numerator=4, denominator=4)]
    else:
        first_cnt = int(round(float(np.median([c for _, c in bar_counts[: min(4, len(bar_counts))]]))))
        n0, d0 = _cnt_to_ts(first_cnt)
        time_signatures = [TimeSignatureEvent(time=0.0, numerator=n0, denominator=d0)]
        # 检测稳定切换的新拍号（连续 >= 2 小节）
        i = 0
        while i < len(bar_counts):
            t_bar, c_bar = bar_counts[i]
            n_cur, d_cur = _cnt_to_ts(c_bar)
            last_ts = time_signatures[-1]
            if (n_cur, d_cur) != (last_ts.numerator, last_ts.denominator):
                if i + 1 < len(bar_counts) and _cnt_to_ts(bar_counts[i + 1][1]) == (n_cur, d_cur):
                    time_signatures.append(TimeSignatureEvent(time=t_bar, numerator=n_cur, denominator=d_cur))
                    i += 2
                    continue
            i += 1

    return beats, downbeats, med_bpm, tempo_map, time_signatures


def _estimate_downbeats_from_scores(beat_times: list[float], beat_scores: np.ndarray) -> list[float]:
    """给定每拍时间与强拍权重，比较 3/4 vs 4/4 (及 2/4) 相位得分选出强拍。"""
    n = len(beat_times)
    if n == 0:
        return []
    if n < 3:
        return [beat_times[0]]
    scores = np.asarray(beat_scores, dtype=np.float64).reshape(-1)
    if scores.size != n:
        scores = np.ones(n, dtype=np.float64)
    scores = scores - float(np.min(scores)) + 1e-4

    best_score = -1.0
    best_meter = 4
    best_phase = 0
    for meter in (4, 3):
        if n < meter + 1:
            continue
        for phase in range(meter):
            indices = np.arange(phase, n, meter)
            off_mask = np.ones(n, dtype=bool)
            off_mask[indices] = False
            on_mean = float(np.mean(scores[indices]))
            off_mean = float(np.mean(scores[off_mask])) if np.any(off_mask) else 0.0
            # 对 4/4 给微弱先验，除非 3/4 周期对比明显更强
            ratio = (on_mean - off_mean) / max(1e-6, float(np.std(scores)) + 1e-3)
            if meter == 4:
                ratio += 0.06
            if ratio > best_score:
                best_score = ratio
                best_meter = meter
                best_phase = phase
    return [beat_times[i] for i in range(best_phase, n, best_meter)]


def _analyze_beats_librosa(
    audio_path: pathlib.Path,
    project: MidiProject | None = None,
) -> BeatAnalysisResult:
    import librosa  # noqa: PLC0415

    y, sr = _load_mono_audio(audio_path, max_seconds=480.0)
    if y.size < sr // 2:
        raise ValueError("音频过短，无法分析节拍")
    y = y - float(np.mean(y))
    peak = float(np.max(np.abs(y)))
    if peak < 1e-5:
        raise ValueError("音频接近静音，无法分析节拍")
    y = y / peak

    hop = 512
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    start_bpm = float(project.tempo) if (project and project.tempo > 20) else 120.0
    _, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop,
        start_bpm=start_bpm,
        units="frames",
    )
    beat_times = [float(t) for t in librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)]
    if len(beat_times) < 2:
        return _analyze_beats_from_midi(project)

    # 低频能量与每拍起始加权帮助识别 3/4 与 4/4 强拍
    mel = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=hop, n_mels=32, fmax=420.0)
    low_flux = np.maximum(0.0, np.diff(np.log1p(mel.sum(axis=0)), prepend=0.0))
    bf_arr = np.clip(np.asarray(beat_frames, dtype=np.int64), 0, onset_env.size - 1)
    beat_scores = np.zeros(len(beat_times), dtype=np.float64)
    for i, bf in enumerate(bf_arr):
        lo = max(0, int(bf) - 2)
        hi = min(onset_env.size, int(bf) + 3)
        beat_scores[i] = float(np.max(onset_env[lo:hi])) + 1.4 * float(np.max(low_flux[lo:hi]))

    # 如果已有 MIDI 音符，融合低音起音权重增强强拍准确度
    if project is not None and project.note_count > 0:
        all_notes = [n for tr in project.tracks if not tr.is_drum for n in tr.notes]
        for i, bt in enumerate(beat_times):
            win = [n for n in all_notes if abs(n.start - bt) <= 0.08]
            if win:
                bass_boost = sum((1.6 if n.pitch < 60 else 0.7) * (n.velocity / 127.0) for n in win)
                beat_scores[i] += 0.45 * bass_boost

    downbeat_times = _estimate_downbeats_from_scores(beat_times, beat_scores)
    beats, downbeats, med_bpm, tempo_map, time_signatures = _postprocess_beats_and_meter(
        beat_times, downbeat_times, fallback_bpm=start_bpm
    )
    return BeatAnalysisResult(
        beats=beats,
        downbeats=downbeats,
        tempo=med_bpm,
        tempo_map=tempo_map,
        time_signatures=time_signatures,
        method="librosa",
    )


def _analyze_beats_from_midi(project: MidiProject | None) -> BeatAnalysisResult:
    if project is None or project.note_count == 0:
        bpm = float(project.tempo) if (project and project.tempo > 20) else 120.0
        beats, downbeats, med_bpm, tmap, tsig = _postprocess_beats_and_meter(
            [], [], fallback_bpm=bpm
        )
        return BeatAnalysisResult(
            beats=beats, downbeats=downbeats, tempo=med_bpm,
            tempo_map=tmap, time_signatures=tsig, method="midi",
        )

    notes = sorted(
        (n for tr in project.tracks if not tr.is_drum for n in tr.notes),
        key=lambda n: (n.start, n.pitch),
    )
    if not notes:
        bpm = float(project.tempo or 120.0)
        beats, downbeats, med_bpm, tmap, tsig = _postprocess_beats_and_meter(
            [], [], fallback_bpm=bpm
        )
        return BeatAnalysisResult(
            beats=beats, downbeats=downbeats, tempo=med_bpm,
            tempo_map=tmap, time_signatures=tsig, method="midi",
        )

    # 聚类起音，按参考 BPM 生成等距/吸附拍点
    ref_bpm = float(project.tempo) if (project.tempo and 35.0 <= project.tempo <= 240.0) else 120.0
    step = 60.0 / ref_bpm
    t0 = notes[0].start
    t_end = max(n.end for n in notes)
    beats_raw: list[float] = []
    t = t0
    while t <= t_end + 1e-4:
        beats_raw.append(t)
        t += step

    scores = np.zeros(len(beats_raw), dtype=np.float64)
    for i, bt in enumerate(beats_raw):
        win = [n for n in notes if abs(n.start - bt) <= step * 0.22]
        scores[i] = sum((1.8 if n.pitch < 60 else 0.75) * (n.velocity / 127.0) for n in win)

    downbeats_raw = _estimate_downbeats_from_scores(beats_raw, scores)
    beats, downbeats, med_bpm, tmap, tsig = _postprocess_beats_and_meter(
        beats_raw, downbeats_raw, fallback_bpm=ref_bpm
    )
    return BeatAnalysisResult(
        beats=beats,
        downbeats=downbeats,
        tempo=med_bpm,
        tempo_map=tmap,
        time_signatures=tsig,
        method="midi",
    )


def analyze_beats_and_tempo(
    audio_path: str | pathlib.Path | None,
    project: MidiProject | None = None,
    *,
    model_manager: Any = None,
    device: str = "auto",
    use_beat_this: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
) -> BeatAnalysisResult:
    """分析音频或 MIDI 的节拍、强拍、真实拍号与平滑 Tempo Map。"""
    p = pathlib.Path(audio_path) if audio_path else None
    if p is not None and p.is_file():
        if use_beat_this and _has_local_beat_this_weights():
            loaded_cuda = False
            try:
                if progress_cb:
                    progress_cb(0.15, "正在加载 Beat This 深度学习节拍模型...")
                if model_manager is not None:
                    tracker = model_manager.load_beat_this(device=device)
                    info = model_manager.info("beat_this")
                    loaded_cuda = bool(info and is_gpu_device(info.device))
                else:
                    from beat_this.inference import Audio2Beats  # noqa: PLC0415

                    ckpt = pathlib.Path(beat_this_weight_path())
                    tracker = Audio2Beats(checkpoint_path=str(ckpt), device="cpu", float16=False, dbn=False)
                if progress_cb:
                    progress_cb(0.4, "Beat This 正在追踪真实节拍与小节强拍...")
                y, sr = _load_mono_audio(p, max_seconds=600.0)
                beats_arr, downbeats_arr = tracker(y, sr)
                beats_list = [float(x) for x in beats_arr]
                downbeats_list = [float(x) for x in downbeats_arr]
                # 兜底防护：beat 数应不少于 downbeat 数
                if len(beats_list) < len(downbeats_list):
                    beats_list, downbeats_list = downbeats_list, beats_list
                fallback_bpm = float(project.tempo or 120.0) if project else 120.0
                beats, downbeats, med_bpm, tempo_map, time_signatures = _postprocess_beats_and_meter(
                    beats_list, downbeats_list, fallback_bpm=fallback_bpm
                )
                return BeatAnalysisResult(
                    beats=beats,
                    downbeats=downbeats,
                    tempo=med_bpm,
                    tempo_map=tempo_map,
                    time_signatures=time_signatures,
                    method="beat_this",
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("Beat This 推理失败，自动回退 librosa 节拍追踪：%s", exc)
            finally:
                if loaded_cuda and model_manager is not None:
                    try:
                        model_manager.unload("beat_this")
                    except Exception:
                        pass

        try:
            if progress_cb:
                progress_cb(0.35, "使用 librosa 分析音频节拍与拍号...")
            return _analyze_beats_librosa(p, project=project)
        except Exception as exc:  # noqa: BLE001
            log.warning("librosa 节拍追踪失败，回退 MIDI 节奏估计：%s", exc)

    if progress_cb:
        progress_cb(0.4, "从 MIDI 音符估算节拍网格与拍号...")
    return _analyze_beats_from_midi(project)


def detect_chords(
    project: MidiProject,
    *,
    beats: list[float] | None = None,
    downbeats: list[float] | None = None,
) -> list[ChordEvent]:
    """基于加权音级轮廓模板识别每半小节/小节和弦进行（支持斜杠转位低音）。"""
    all_notes = [n for tr in project.tracks if not tr.is_drum for n in tr.notes]
    if not all_notes:
        return []
    t_end = max(n.end for n in all_notes)
    eff_beats = list(beats if beats is not None else getattr(project, "beats", []) or [])
    eff_db = list(downbeats if downbeats is not None else getattr(project, "downbeats", []) or [])

    # 生成分析时间窗
    windows: list[tuple[float, float]] = []
    if len(eff_db) >= 2:
        for i in range(len(eff_db)):
            w0 = eff_db[i]
            w1 = eff_db[i + 1] if i + 1 < len(eff_db) else max(w0 + 0.5, t_end)
            if w1 - w0 <= 0.12:
                continue
            in_beats = [b for b in eff_beats if w0 + 0.05 < b < w1 - 0.05]
            if len(in_beats) >= 3:
                mid = in_beats[len(in_beats) // 2]
                windows.append((w0, mid))
                windows.append((mid, w1))
            else:
                windows.append((w0, w1))
    elif len(eff_beats) >= 2:
        step_beats = 2
        for i in range(0, len(eff_beats), step_beats):
            w0 = eff_beats[i]
            w1 = eff_beats[i + step_beats] if i + step_beats < len(eff_beats) else max(w0 + 0.5, t_end)
            if w1 - w0 > 0.12:
                windows.append((w0, w1))
    else:
        bpm = float(project.tempo) if (project.tempo and 20.0 <= project.tempo <= 400.0) else 120.0
        half_bar = 120.0 / bpm
        cur = 0.0
        while cur < t_end - 0.05:
            nxt = min(t_end, cur + half_bar)
            windows.append((cur, nxt))
            cur = nxt

    if not windows:
        windows = [(0.0, max(0.5, t_end))]

    raw_chords: list[ChordEvent] = []
    for w0, w1 in windows:
        pc_vec = np.zeros(12, dtype=np.float64)
        bass_scores: dict[int, float] = {}
        lowest_pitch = 999
        lowest_pc = -1

        for n in all_notes:
            if n.end <= w0 or n.start >= w1:
                continue
            ov = min(n.end, w1) - max(n.start, w0)
            if ov <= 0.01:
                continue
            onset_bonus = 1.3 if (w0 - 0.04 <= n.start < w1) else 0.8
            vel_w = 0.35 + 0.65 * (float(n.velocity) / 127.0)
            w = ov * onset_bonus * vel_w
            pc = int(n.pitch) % 12
            pc_vec[pc] += w
            if n.pitch < lowest_pitch:
                lowest_pitch = n.pitch
                lowest_pc = pc
            if n.pitch < 62 or n.hand == "L":
                bass_scores[pc] = bass_scores.get(pc, 0.0) + w * (1.4 if n.pitch < 56 else 1.0)

        total_w = float(pc_vec.sum())
        if total_w <= 1e-4:
            continue
        active_pcs = int(np.sum(pc_vec > total_w * 0.06))
        if active_pcs < 2:
            # 单音或同度旋律：仅标单音和弦提示不强行臆测七和弦
            continue

        bass_pc = max(bass_scores.items(), key=lambda kv: kv[1])[0] if bass_scores else lowest_pc
        bass_w = bass_scores.get(bass_pc, pc_vec[bass_pc] if bass_pc >= 0 else 0.0)

        best_score = -1e9
        best_root_pc = 0
        best_quality = ""
        best_pcs: frozenset[int] = frozenset({0, 4, 7})

        for r_pc in range(12):
            for qual, intervals, penalty in _CHORD_TEMPLATES:
                chord_pcs = frozenset((r_pc + iv) % 12 for iv in intervals)
                in_w = sum(pc_vec[p] for p in chord_pcs)
                out_w = total_w - in_w
                root_w = pc_vec[r_pc]
                bass_match = 0.16 * total_w if bass_pc == r_pc else 0.0
                score = (in_w - 0.78 * out_w + 0.25 * root_w + bass_match) / total_w - penalty
                # 防止缺音过多的三和弦乱报七和弦
                if len(intervals) >= 4:
                    seventh_pc = (r_pc + max(intervals)) % 12
                    if pc_vec[seventh_pc] < total_w * 0.08:
                        score -= 0.25
                if score > best_score:
                    best_score = score
                    best_root_pc = r_pc
                    best_quality = qual
                    best_pcs = chord_pcs

        if best_score < 0.22:
            continue

        root_name = _PC_NAMES[best_root_pc]
        bass_name = ""
        if (
            bass_pc >= 0
            and bass_pc != best_root_pc
            and bass_pc in best_pcs
            and bass_w >= 0.18 * total_w
        ):
            bass_name = _PC_NAMES[bass_pc]
        symbol = f"{root_name}{best_quality}" + (f"/{bass_name}" if bass_name else "")
        raw_chords.append(
            ChordEvent(
                start=round(w0, 4),
                end=round(w1, 4),
                symbol=symbol,
                root=root_name,
                quality=best_quality,
                bass=bass_name,
            )
        )

    # 合并相邻同和弦
    merged: list[ChordEvent] = []
    for ch in raw_chords:
        if merged and merged[-1].symbol == ch.symbol and ch.start - merged[-1].end <= 0.15:
            merged[-1] = ChordEvent(
                start=merged[-1].start,
                end=max(merged[-1].end, ch.end),
                symbol=ch.symbol,
                root=ch.root,
                quality=ch.quality,
                bass=ch.bass,
            )
        else:
            merged.append(ch)
    return merged


def analyze_musical_structure(
    project: MidiProject,
    *,
    audio_path: str | pathlib.Path | None = None,
    model_manager: Any = None,
    device: str = "auto",
    use_beat_this: bool = True,
    split_bias: float = 0.0,
    max_hand_span: int = 12,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[MidiProject, dict[str, Any]]:
    """一站式运行 AI 左右手分轨 + Beat This/回退节拍追踪 + 和弦进行识别。"""
    if progress_cb:
        progress_cb(0.08, "正在执行 AI 左右手智能分轨...")
    out_proj, hand_stats = separate_hands(
        copy.deepcopy(project),
        split_bias=split_bias,
        max_span=max_hand_span,
        in_place=True,
    )

    beat_res = analyze_beats_and_tempo(
        audio_path,
        project=out_proj,
        model_manager=model_manager,
        device=device,
        use_beat_this=use_beat_this,
        progress_cb=progress_cb,
    )
    out_proj.beats = list(beat_res.beats)
    out_proj.downbeats = list(beat_res.downbeats)
    out_proj.tempo = float(beat_res.tempo)
    out_proj.tempo_map = list(beat_res.tempo_map)
    out_proj.time_signatures = list(beat_res.time_signatures)

    if progress_cb:
        progress_cb(0.8, "正在分析每小节和弦进行...")
    chord_method = "midi_template"
    btc_chords = []
    if audio_path is not None:
        src_audio = pathlib.Path(audio_path)
        if src_audio.is_file() and find_model_weight("btc_chord") is not None:
            try:
                from .chord_btc import detect_chords_btc  # noqa: PLC0415

                btc_chords = detect_chords_btc(
                    src_audio,
                    model_manager=model_manager,
                    device=device,
                )
                if btc_chords:
                    chord_method = "btc_170"
            except Exception as exc:  # noqa: BLE001
                log.warning("BTC 神经网络和弦识别失败，自动回退模板匹配：%s", exc)
            finally:
                if model_manager is not None and hasattr(model_manager, "unload"):
                    try:
                        model_manager.unload("btc_chord")
                    except Exception:  # noqa: BLE001
                        pass
    if btc_chords:
        out_proj.chords = btc_chords
    else:
        out_proj.chords = detect_chords(out_proj, beats=out_proj.beats, downbeats=out_proj.downbeats)
    if progress_cb:
        progress_cb(0.9, "正在编排钢琴指法 (1-5)...")
    _, fingering_stats = assign_fingering(out_proj, in_place=True)
    if progress_cb:
        progress_cb(1.0, "乐理结构分析完成")

    first_ts = out_proj.time_signatures[0] if out_proj.time_signatures else TimeSignatureEvent(0.0, 4, 4)
    summary = {
        "hand_stats": hand_stats,
        "fingering_stats": fingering_stats,
        "beat_method": beat_res.method,
        "chord_method": chord_method,
        "tempo": out_proj.tempo,
        "tempo_changes": len(out_proj.tempo_map),
        "time_signature": f"{first_ts.numerator}/{first_ts.denominator}",
        "beat_count": len(out_proj.beats),
        "downbeat_count": len(out_proj.downbeats),
        "chord_count": len(out_proj.chords),
        "chords_preview": [c.symbol for c in out_proj.chords[:12]],
    }
    return out_proj, summary
