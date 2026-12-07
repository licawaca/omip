"""MIDI 后处理：清理短音符 / 合并重叠 / 力度归一 / 可选量化。

所有操作都是纯函数式：返回新的 ``MidiProject``，不修改输入，
方便多模型结果独立处理与对比。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..logging_setup import get_logger
from .midi_project import (
    ChordEvent,
    MidiControlChange,
    MidiNote,
    MidiProject,
    MidiTrack,
    TempoEvent,
    TimeSignatureEvent,
)

log = get_logger("postprocess")


def parse_quantize_grid(
    value: float | int | str | None,
    tempo: float = 120.0,
) -> float:
    """将量化步长（支持 ``"1/16"`` 节拍分数字符串或秒数浮点数）统一换算为秒。"""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        v = float(value)
        return v if v > 0 else 0.0
    text = str(value).strip()
    if not text:
        return 0.0
    if "/" in text:
        parts = text.split("/", 1)
        try:
            num = float(parts[0].strip())
            den = float(parts[1].strip())
        except ValueError:
            return 0.0
        if num <= 0 or den <= 0:
            return 0.0
        bpm = float(tempo) if tempo and float(tempo) > 0 else 120.0
        # 4/4 拍下一整小节为 4 拍 = 4 * (60 / bpm) = 240 / bpm 秒
        return (num / den) * (240.0 / bpm)
    try:
        v = float(text)
        return v if v > 0 else 0.0
    except ValueError:
        return 0.0


@dataclass
class PostprocessParams:
    remove_short: bool = True
    min_note_duration: float = 0.010  # 秒（仅滤除 <10ms 毛刺，保留 12.5ms 极速断奏与齐奏重音）
    merge_overlaps: bool = True
    # 仅合并「真正重叠」的同音高音符；0 表示不额外容忍间隙。
    # 旧默认 0.02 会把 Basic Pitch 输出中 87 个「首尾相接的重复音」
    # （b.start == a.end）误合并成一条长音，造成转写漏音。
    merge_gap: float = 0.0
    normalize_velocity: bool = True
    target_velocity: int = 96
    velocity_floor: int = 16
    quantize: bool = False
    quantize_grid: float | str = 1 / 32  # 支持 "1/16" 节拍字符串或秒数浮点数
    min_pitch: int = 0
    max_pitch: int = 127
    # 多轨 MIDI 工程若混入只有零星几个杂音符的极稀疏轨道，仅在音轨数 >= 4 且
    # 总音符 >= 100 时清理占比极低的异常轨（单轨钢琴工程自动跳过，不会误删任何音符）。
    prune_ghost_tracks: bool = True
    ghost_track_min_ratio: float = 0.01
    ghost_track_min_notes: int = 15

    def describe(self) -> str:
        parts = []
        if self.remove_short:
            parts.append(f"短音符<{self.min_note_duration:.3f}s")
        if self.merge_overlaps:
            parts.append(f"合并重叠(间隙{self.merge_gap:.3f}s)")
        if self.normalize_velocity:
            parts.append(f"力度→{self.target_velocity}")
        if self.quantize:
            if isinstance(self.quantize_grid, str):
                parts.append(f"量化{self.quantize_grid}")
            else:
                parts.append(f"量化{float(self.quantize_grid):.4f}s")
        if self.prune_ghost_tracks:
            parts.append("清理误检零散轨")
        return "，".join(parts) if parts else "无"


def _clamp_pitch(n: MidiNote, params: PostprocessParams) -> MidiNote | None:
    if n.pitch < params.min_pitch or n.pitch > params.max_pitch:
        return None
    return n


def process_track(
    track: MidiTrack,
    params: PostprocessParams,
    *,
    tempo: float = 120.0,
) -> MidiTrack:
    # 复制音符，确保纯函数式：后续合并/力度归一不得修改输入 project 的
    # MidiNote（否则同一 raw project 先做 old 后做 new 后处理会互相污染，
    # 也会让「原始模型输出」结果在内存中被悄悄改写）。
    notes = [
        MidiNote(
            start=n.start,
            end=n.end,
            pitch=n.pitch,
            velocity=n.velocity,
            votes=n.votes,
            confidence=n.confidence,
            hand=n.hand,
        )
        for n in (_clamp_pitch(x, params) for x in track.notes)
        if n is not None
    ]

    # 1) 短音符与极微弱短鬼音毛刺（防 vel<=8 的微弱噪声在力度归一后被 velocity_floor=16 拉响）
    if params.remove_short and params.min_note_duration > 0:
        notes = [
            n
            for n in notes
            if n.duration >= params.min_note_duration
            and not (n.velocity <= 8 and n.duration < 0.6)
        ]

    # 2) 量化（先于重叠合并执行，避免量化把相邻同音高音符对齐成重复音）
    if params.quantize:
        grid = parse_quantize_grid(params.quantize_grid, tempo=tempo)
        if grid > 0:
            quantized = []
            for n in notes:
                start = round(n.start / grid) * grid
                end = round(n.end / grid) * grid
                if end <= start:
                    end = start + grid
                quantized.append(
                    MidiNote(
                        start=start,
                        end=end,
                        pitch=n.pitch,
                        velocity=n.velocity,
                        votes=n.votes,
                        confidence=n.confidence,
                        hand=n.hand,
                    )
                )
            notes = quantized

    # 3) 同音高合并
    if params.merge_overlaps:
        by_pitch: dict[int, list[MidiNote]] = {}
        for n in notes:
            by_pitch.setdefault(n.pitch, []).append(n)
        merged: list[MidiNote] = []
        for pitch, group in by_pitch.items():
            group.sort(key=lambda x: x.start)
            cur = group[0]
            for nxt in group[1:]:
                # 只合并真正重叠的音符（b.start < a.end + gap）。
                # 首尾相接（b.start == a.end）是重复音/重新起音，不能合并。
                if nxt.start < cur.end + params.merge_gap - 1e-9:
                    cur.end = max(cur.end, nxt.end)
                    cur.velocity = max(cur.velocity, nxt.velocity)
                    cur.votes = max(cur.votes, nxt.votes)
                    cur.confidence = max(cur.confidence, nxt.confidence)
                    if not cur.hand and nxt.hand:
                        cur.hand = nxt.hand
                else:
                    merged.append(cur)
                    cur = nxt
            merged.append(cur)
        notes = merged

    # 4) 力度归一
    if params.normalize_velocity and notes:
        vmax = max(n.velocity for n in notes)
        if vmax > 0:
            v_floor = max(1, min(127, int(params.velocity_floor)))
            v_target = max(1, min(127, int(params.target_velocity)))
            scale = v_target / vmax
            for n in notes:
                v = int(round(n.velocity * scale))
                n.velocity = max(v_floor, min(127, v))

    notes.sort(key=lambda n: (n.start, n.pitch))

    # 透传并清洗 CC 控制事件（同 tick / 1ms 内同号去重，过滤连续相同值冗余事件）
    raw_ccs = [
        MidiControlChange(time=c.time, number=c.number, value=c.value)
        for c in getattr(track, "control_changes", []) or []
    ]
    raw_ccs.sort(key=lambda c: (c.time, c.number))
    dedup_ccs: list[MidiControlChange] = []
    for cc in raw_ccs:
        if (
            dedup_ccs
            and dedup_ccs[-1].number == cc.number
            and abs(cc.time - dedup_ccs[-1].time) <= 0.001
        ):
            dedup_ccs[-1] = cc
        else:
            dedup_ccs.append(cc)
    cleaned_ccs: list[MidiControlChange] = []
    last_val_by_cc: dict[int, int] = {}
    for cc in dedup_ccs:
        if last_val_by_cc.get(cc.number) == cc.value:
            continue
        last_val_by_cc[cc.number] = cc.value
        cleaned_ccs.append(cc)

    return MidiTrack(
        name=track.name,
        notes=notes,
        control_changes=cleaned_ccs,
        program=track.program,
        is_drum=track.is_drum,
        source=track.source,
        color=(track.color if track.color and track.color != "#8e8e98" else "#5b9dff"),
    )


def process_project(
    project: MidiProject,
    params: PostprocessParams | None = None,
    *,
    tempo: float | None = None,
) -> MidiProject:
    params = params or DEFAULT_PARAMS
    eff_tempo = float(tempo) if tempo and float(tempo) > 0 else float(project.tempo or 120.0)
    before = project.note_count
    tracks = [process_track(t, params, tempo=eff_tempo) for t in project.tracks]
    pruned_names: list[str] = []
    if params.prune_ghost_tracks and len(tracks) >= 4:
        total_notes = sum(len(t.notes) for t in tracks)
        if total_notes >= 100:
            threshold = max(
                int(params.ghost_track_min_notes),
                int(total_notes * float(params.ghost_track_min_ratio)),
            )
            kept = [t for t in tracks if len(t.notes) >= threshold]
            if kept and len(kept) < len(tracks):
                pruned_names = [
                    f"{t.name}({len(t.notes)})" for t in tracks if len(t.notes) < threshold
                ]
                tracks = kept
    result = MidiProject(
        tracks=tracks,
        tempo=project.tempo,
        ticks_per_beat=project.ticks_per_beat,
        name=project.name,
        tempo_map=[TempoEvent(e.time, e.bpm) for e in getattr(project, "tempo_map", []) or []],
        time_signatures=[
            TimeSignatureEvent(e.time, e.numerator, e.denominator)
            for e in getattr(project, "time_signatures", []) or []
        ],
        beats=list(getattr(project, "beats", []) or []),
        downbeats=list(getattr(project, "downbeats", []) or []),
        chords=[
            ChordEvent(c.start, c.end, c.symbol, c.root, c.quality, c.bass)
            for c in getattr(project, "chords", []) or []
        ],
    )
    after = result.note_count
    if pruned_names:
        log.info(
            "后处理清理 %d 条误检零散轨：%s",
            len(pruned_names),
            ", ".join(pruned_names),
        )
    if before != after:
        log.info("后处理：%d → %d 音符（%s）", before, after, params.describe())
    return result


DEFAULT_PARAMS = PostprocessParams()
