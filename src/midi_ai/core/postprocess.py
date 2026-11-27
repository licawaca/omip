"""MIDI 后处理：清理短音符 / 合并重叠 / 力度归一 / 可选量化。

所有操作都是纯函数式：返回新的 ``MidiProject``，不修改输入，
方便多模型结果独立处理与对比。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..logging_setup import get_logger
from .midi_project import MidiNote, MidiProject, MidiTrack

log = get_logger("postprocess")


@dataclass
class PostprocessParams:
    remove_short: bool = True
    min_note_duration: float = 0.03  # 秒（P0-10：50ms 会丢掉 30-50ms 的真实快速音符）
    merge_overlaps: bool = True
    # 仅合并「真正重叠」的同音高音符；0 表示不额外容忍间隙。
    # 旧默认 0.02 会把 Basic Pitch 输出中 87 个「首尾相接的重复音」
    # （b.start == a.end）误合并成一条长音，造成转写漏音。
    merge_gap: float = 0.0
    normalize_velocity: bool = True
    target_velocity: int = 96
    velocity_floor: int = 16
    quantize: bool = False
    quantize_grid: float = 1 / 32  # 秒（1/32 拍 @ 120bpm 近似）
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
            parts.append(f"量化{self.quantize_grid:.4f}s")
        if self.prune_ghost_tracks:
            parts.append("清理误检零散轨")
        return "，".join(parts) if parts else "无"


def _clamp_pitch(n: MidiNote, params: PostprocessParams) -> MidiNote | None:
    if n.pitch < params.min_pitch or n.pitch > params.max_pitch:
        return None
    return n


def process_track(track: MidiTrack, params: PostprocessParams) -> MidiTrack:
    # 复制音符，确保纯函数式：后续合并/力度归一不得修改输入 project 的
    # MidiNote（否则同一 raw project 先做 old 后做 new 后处理会互相污染，
    # 也会让「原始模型输出」结果在内存中被悄悄改写）。
    notes = [
        MidiNote(start=n.start, end=n.end, pitch=n.pitch, velocity=n.velocity)
        for n in (_clamp_pitch(x, params) for x in track.notes)
        if n is not None
    ]

    # 1) 短音符
    if params.remove_short and params.min_note_duration > 0:
        notes = [n for n in notes if n.duration >= params.min_note_duration]

    # 2) 量化（先于重叠合并执行，避免量化把相邻同音高音符对齐成重复音）
    if params.quantize and params.quantize_grid > 0:
        grid = params.quantize_grid
        quantized = []
        for n in notes:
            start = round(n.start / grid) * grid
            end = round(n.end / grid) * grid
            if end <= start:
                end = start + grid
            quantized.append(MidiNote(start=start, end=end, pitch=n.pitch, velocity=n.velocity))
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
    return MidiTrack(
        name=track.name,
        notes=notes,
        program=track.program,
        is_drum=track.is_drum,
        source=track.source,
        color=track.color,
    )


def process_project(
    project: MidiProject, params: PostprocessParams | None = None
) -> MidiProject:
    params = params or DEFAULT_PARAMS
    before = project.note_count
    tracks = [process_track(t, params) for t in project.tracks]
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
