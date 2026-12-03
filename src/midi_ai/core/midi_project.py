"""MIDI 数据模型与导出。

- ``MidiNote``   单音符
- ``MidiTrack``  单音轨（钢琴主轨与通用 MIDI 轨）
- ``MidiProject`` 多轨容器（P1 多轨合并/批量导出的基础）

导出使用 ``mido`` 写出标准 Type 1 多轨 MIDI（满足交接文档 5.7 / 步骤 8）。
"""

from __future__ import annotations

import math
import os
import pathlib
import threading
from dataclasses import dataclass, field
from typing import Iterable

import mido
import pretty_midi

from ..config import DEFAULT_MIDI_TEMPO, DEFAULT_MIDI_TICKS_PER_BEAT
from ..exceptions import ExportError
from ..logging_setup import get_logger

log = get_logger("midi_project")


def _latin1(text: str) -> str:
    """MIDI 元数据字符串只支持 latin-1，其余字符替换为 '?'。"""
    return str(text).encode("latin-1", "replace").decode("latin-1")


@dataclass(slots=True)
class MidiNote:
    start: float
    end: float
    pitch: int
    velocity: int = 80

    def __post_init__(self) -> None:
        s = float(self.start)
        e = float(self.end)
        self.start = max(0.0, s) if math.isfinite(s) else 0.0
        self.end = max(self.start, e) if math.isfinite(e) else self.start
        self.pitch = int(self.pitch)
        self.velocity = int(max(1, min(127, self.velocity)))

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(slots=True)
class MidiControlChange:
    time: float
    number: int
    value: int

    def __post_init__(self) -> None:
        t = float(self.time)
        self.time = max(0.0, t) if math.isfinite(t) else 0.0
        self.number = int(max(0, min(127, self.number)))
        self.value = int(max(0, min(127, self.value)))


@dataclass
class MidiTrack:
    name: str
    notes: list[MidiNote] = field(default_factory=list)
    control_changes: list[MidiControlChange] = field(default_factory=list)
    program: int = 0
    is_drum: bool = False
    source: str = ""
    color: str = "#8e8e98"

    @property
    def duration(self) -> float:
        note_end = max((n.end for n in self.notes), default=0.0)
        cc_end = max((c.time for c in self.control_changes), default=0.0)
        return max(note_end, cc_end)

    @property
    def pitch_range(self) -> tuple[int, int] | None:
        if not self.notes:
            return None
        pitches = [n.pitch for n in self.notes]
        return min(pitches), max(pitches)

    def add(self, note: MidiNote) -> None:
        self.notes.append(note)

    def add_cc(self, cc: MidiControlChange) -> None:
        self.control_changes.append(cc)

    def sort(self) -> None:
        self.notes.sort(key=lambda n: (n.start, n.pitch))
        self.control_changes.sort(key=lambda c: (c.time, c.number))


@dataclass
class MidiProject:
    tracks: list[MidiTrack] = field(default_factory=list)
    tempo: float = DEFAULT_MIDI_TEMPO
    ticks_per_beat: int = DEFAULT_MIDI_TICKS_PER_BEAT
    name: str = ""

    # ------------------------------------------------------------------
    # 统计
    # ------------------------------------------------------------------
    @property
    def note_count(self) -> int:
        return sum(len(t.notes) for t in self.tracks)

    @property
    def duration(self) -> float:
        if not self.tracks:
            return 0.0
        return max((t.duration for t in self.tracks), default=0.0)

    @property
    def track_count(self) -> int:
        return len(self.tracks)

    def empty(self) -> bool:
        return self.note_count == 0

    # ------------------------------------------------------------------
    # 转换
    # ------------------------------------------------------------------
    @classmethod
    def from_pretty_midi(
        cls,
        pm: pretty_midi.PrettyMIDI,
        source: str = "",
        name: str = "",
        tempo: float | None = None,
    ) -> "MidiProject":
        tracks: list[MidiTrack] = []
        for idx, inst in enumerate(pm.instruments):
            track_name = inst.name or f"Track {idx + 1}"
            tr = MidiTrack(
                name=track_name,
                program=int(inst.program),
                is_drum=bool(inst.is_drum),
                source=source,
            )
            for n in inst.notes:
                tr.add(MidiNote(start=float(n.start), end=float(n.end),
                                pitch=int(n.pitch), velocity=int(n.velocity)))
            for cc in getattr(inst, "control_changes", []) or []:
                tr.add_cc(MidiControlChange(time=float(cc.time), number=int(cc.number), value=int(cc.value)))
            tr.sort()
            tracks.append(tr)
        if not tracks:
            tracks.append(MidiTrack(name="Track 1", source=source))
        if tempo is None:
            try:
                tempo = float(pm.estimate_tempo() or DEFAULT_MIDI_TEMPO)
            except Exception:
                tempo = DEFAULT_MIDI_TEMPO
        return cls(tracks=tracks, tempo=tempo, name=name or source)

    def to_pretty_midi(self) -> pretty_midi.PrettyMIDI:
        tpb = max(1, int(self.ticks_per_beat))
        tempo_bpm = (
            max(20.0, float(self.tempo))
            if math.isfinite(self.tempo) and self.tempo > 0
            else float(DEFAULT_MIDI_TEMPO)
        )
        pm = pretty_midi.PrettyMIDI(resolution=tpb)
        for tr in self.tracks:
            inst = pretty_midi.Instrument(
                program=max(0, min(127, int(tr.program))),
                is_drum=tr.is_drum,
                name=_latin1(tr.name),
            )
            for n in tr.notes:
                inst.notes.append(
                    pretty_midi.Note(
                        start=max(0.0, float(n.start)),
                        end=max(float(n.start), float(n.end)),
                        pitch=max(0, min(127, int(n.pitch))),
                        velocity=max(1, min(127, int(n.velocity))),
                    )
                )
            for cc in tr.control_changes:
                inst.control_changes.append(
                    pretty_midi.ControlChange(
                        number=max(0, min(127, int(cc.number))),
                        value=max(0, min(127, int(cc.value))),
                        time=max(0.0, float(cc.time)),
                    )
                )
            pm.instruments.append(inst)
        # 速度写入 tick scale
        try:
            pm._tick_scales = [(0, 60.0 / (tempo_bpm * tpb))]
        except Exception:
            pass
        return pm

    # ------------------------------------------------------------------
    # 导入 / 导出
    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path: str | pathlib.Path) -> "MidiProject":
        """从标准 MIDI 文件读入（Type 0/1，支持多速度变化、轨名与通道 9 鼓组）。"""
        p = pathlib.Path(path)
        if not p.exists():
            raise ExportError(f"MIDI 文件不存在：{p}")
        try:
            mid = mido.MidiFile(str(p))
        except Exception as exc:
            raise ExportError(f"MIDI 解析失败：{exc}") from exc

        tpb = int(mid.ticks_per_beat) if (mid.ticks_per_beat and mid.ticks_per_beat > 0) else DEFAULT_MIDI_TICKS_PER_BEAT

        # 第一遍扫描全部音轨收集全局速度表，分段积分换算秒数，避免多速漂移
        default_us = int(round(60000000.0 / DEFAULT_MIDI_TEMPO))
        tempo_events: list[tuple[int, int]] = []
        for tr_msgs in mid.tracks:
            abs_tick = 0
            for msg in tr_msgs:
                abs_tick += int(msg.time)
                if msg.type == "set_tempo" and int(getattr(msg, "tempo", 0)) > 0:
                    tempo_events.append((abs_tick, int(msg.tempo)))
        tempo_events.sort(key=lambda pair: pair[0])  # Python sort 稳定：同 tick 保留最后出现者
        tempo_changes: list[tuple[int, int]] = [(0, default_us)]
        for tick, us in tempo_events:
            if tempo_changes[-1][0] == tick:
                tempo_changes[-1] = (tick, us)
            else:
                tempo_changes.append((tick, us))

        def _tick_to_sec(tick: int) -> float:
            if tick <= 0:
                return 0.0
            sec = 0.0
            prev_t = 0
            cur_us = tempo_changes[0][1]
            for chg_t, chg_us in tempo_changes:
                if chg_t >= tick:
                    break
                if chg_t > prev_t:
                    sec += (chg_t - prev_t) / tpb * (cur_us / 1e6)
                    prev_t = chg_t
                cur_us = chg_us
            if tick > prev_t:
                sec += (tick - prev_t) / tpb * (cur_us / 1e6)
            return sec

        init_bpm = 60000000.0 / tempo_changes[0][1]
        proj = cls(tempo=init_bpm, ticks_per_beat=tpb, name=p.stem)

        for idx, track in enumerate(mid.tracks):
            track_name = ""
            prog_by_drum: dict[bool, int] = {False: 0, True: 0}
            abs_tick = 0
            active: dict[tuple[int, int], tuple[int, int]] = {}  # (ch, pitch) -> (start_tick, velocity)
            buckets: dict[bool, list[MidiNote]] = {False: [], True: []}
            cc_buckets: dict[bool, list[MidiControlChange]] = {False: [], True: []}

            for msg in track:
                abs_tick += int(msg.time)
                if msg.type == "track_name" and getattr(msg, "name", ""):
                    track_name = str(msg.name)
                elif msg.type == "program_change":
                    is_d = int(getattr(msg, "channel", 0)) == 9
                    prog_by_drum[is_d] = max(0, min(127, int(msg.program)))
                elif msg.type == "control_change":
                    ch = int(getattr(msg, "channel", 0))
                    cc_buckets[ch == 9].append(
                        MidiControlChange(
                            time=_tick_to_sec(abs_tick),
                            number=int(msg.control),
                            value=int(msg.value),
                        )
                    )
                elif msg.type == "note_on" and msg.velocity > 0:
                    ch = int(msg.channel)
                    key = (ch, int(msg.note))
                    if key in active:
                        st, vel = active.pop(key)
                        buckets[ch == 9].append(MidiNote(
                            start=_tick_to_sec(st),
                            end=_tick_to_sec(max(st + 1, abs_tick)),
                            pitch=int(msg.note), velocity=vel,
                        ))
                    active[key] = (abs_tick, int(msg.velocity))
                elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                    ch = int(msg.channel)
                    key = (ch, int(msg.note))
                    if key in active:
                        st, vel = active.pop(key)
                        buckets[ch == 9].append(MidiNote(
                            start=_tick_to_sec(st),
                            end=_tick_to_sec(max(st + 1, abs_tick)),
                            pitch=int(msg.note), velocity=vel,
                        ))

            # 轨尾尚未闭合的音符按轨末时刻补齐，避免静默丢失
            for (ch, pitch), (st, vel) in active.items():
                buckets[ch == 9].append(MidiNote(
                    start=_tick_to_sec(st),
                    end=_tick_to_sec(max(st + 1, abs_tick)),
                    pitch=pitch, velocity=vel,
                ))

            for is_d in (False, True):
                notes = buckets[is_d]
                ccs = cc_buckets[is_d]
                if not notes and not ccs:
                    continue
                default_name = f"Drums {idx + 1}" if is_d else f"Track {len(proj.tracks) + 1}"
                tr = MidiTrack(
                    name=track_name or default_name,
                    notes=notes,
                    control_changes=ccs,
                    program=0 if is_d else prog_by_drum[False],
                    is_drum=is_d,
                )
                tr.sort()
                proj.tracks.append(tr)

        if not proj.tracks:
            proj.tracks.append(MidiTrack(name="Track 1"))
        return proj

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        return export_midi(self, path)

    def merge_all(self, name: str = "合并") -> MidiTrack:
        """把所有音轨合并成一条（保留全部音符与 CC64/CC66/CC67 踏板控制事件）。"""
        merged = MidiTrack(name=name, program=0, source="merged")
        for tr in self.tracks:
            merged.notes.extend(MidiNote(n.start, n.end, n.pitch, n.velocity) for n in tr.notes)
            merged.control_changes.extend(
                MidiControlChange(c.time, c.number, c.value) for c in tr.control_changes
            )
        merged.sort()
        return merged


# ----------------------------------------------------------------------
# mido 导出
# ----------------------------------------------------------------------

def _assign_channels(tracks: list[MidiTrack]) -> list[int]:
    """为每条音轨分配 MIDI 通道；鼓组固定 9，其余占用 0-8 / 10-15。"""
    channels: list[int] = []
    non_drum_idx = 0
    for tr in tracks:
        if tr.is_drum:
            channels.append(9)
            continue
        slot = non_drum_idx % 15  # 15 个非鼓通道
        ch = slot if slot < 9 else slot + 1
        channels.append(ch)
        non_drum_idx += 1
    return channels


def export_midi(project: MidiProject, path: str | pathlib.Path) -> pathlib.Path:
    """写出标准 Type 1 多轨 MIDI。"""
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    tmp = out.with_name(f".{out.name}.{os.getpid()}.{threading.get_ident()}.tmp.mid")
    try:
        tpb = max(1, int(project.ticks_per_beat))
        tempo_bpm = (
            max(20.0, float(project.tempo))
            if math.isfinite(project.tempo) and project.tempo > 0
            else float(DEFAULT_MIDI_TEMPO)
        )
        mid = mido.MidiFile(type=1, ticks_per_beat=tpb)
        tempo = int(round(60000000.0 / tempo_bpm))

        conductor = mido.MidiTrack()
        conductor.append(mido.MetaMessage("track_name", name=_latin1(project.name or "Conductor"), time=0))
        conductor.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
        conductor.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        conductor.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(conductor)

        channels = _assign_channels(project.tracks)
        for tr, ch in zip(project.tracks, channels):
            mtrack = mido.MidiTrack()
            mtrack.append(mido.MetaMessage("track_name", name=_latin1(tr.name), time=0))
            if not tr.is_drum:
                mtrack.append(
                    mido.Message("program_change", channel=ch, program=max(0, min(127, int(tr.program))), time=0)
                )

            # 按同音高防止重叠 note_on/note_on/note_off/note_off
            per_pitch: dict[int, list[tuple[int, int, int]]] = {}
            for n in tr.notes:
                pitch = max(0, min(127, int(n.pitch)))
                vel = max(1, min(127, int(n.velocity)))
                start_tick = max(0, int(round(mido.second2tick(max(0.0, n.start), tpb, tempo))))
                end_tick = max(start_tick + 1, int(round(mido.second2tick(max(0.0, n.end), tpb, tempo))))
                per_pitch.setdefault(pitch, []).append((start_tick, end_tick, vel))

            events: list[tuple[int, int, str, int, int]] = []
            for pitch, items in per_pitch.items():
                items.sort(key=lambda it: (it[0], it[1]))
                for idx_i, (st, en, vel) in enumerate(items):
                    if idx_i + 1 < len(items):
                        nxt_st = items[idx_i + 1][0]
                        if en > nxt_st:
                            en = max(st, nxt_st)
                    if en <= st:
                        en = st + 1
                        if idx_i + 1 < len(items) and items[idx_i + 1][0] == st:
                            continue
                    # 同 tick 时优先级：note_off(0) < control_change(1) < note_on(2)
                    events.append((st, 2, "on", pitch, vel))
                    events.append((en, 0, "off", pitch, 0))
            for cc in tr.control_changes:
                cc_tick = max(0, int(round(mido.second2tick(max(0.0, cc.time), tpb, tempo))))
                cc_num = max(0, min(127, int(cc.number)))
                cc_val = max(0, min(127, int(cc.value)))
                events.append((cc_tick, 1, "cc", cc_num, cc_val))
            events.sort(key=lambda e: (e[0], e[1], e[3]))

            last = 0
            for tick, _, kind, param1, param2 in events:
                delta = max(0, tick - last)
                if kind == "on":
                    mtrack.append(mido.Message(
                        "note_on", channel=ch, note=param1, velocity=param2, time=delta,
                    ))
                elif kind == "cc":
                    mtrack.append(mido.Message(
                        "control_change", channel=ch, control=param1, value=param2, time=delta,
                    ))
                else:
                    mtrack.append(mido.Message(
                        "note_off", channel=ch, note=param1, velocity=0, time=delta,
                    ))
                last = tick
            mtrack.append(mido.MetaMessage("end_of_track", time=0))
            mid.tracks.append(mtrack)

        mid.save(str(tmp))
        os.replace(tmp, out)
    except ExportError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    except Exception as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise ExportError(f"MIDI 导出失败：{exc}") from exc

    log.info("MIDI 已导出：%s（%d 轨 / %d 音符）", out, project.track_count, project.note_count)
    return out
