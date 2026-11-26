"""MIDI 数据模型与导出。

- ``MidiNote``   单音符
- ``MidiTrack``  单音轨（钢琴主轨与通用 MIDI 轨）
- ``MidiProject`` 多轨容器（P1 多轨合并/批量导出的基础）

导出使用 ``mido`` 写出标准 Type 1 多轨 MIDI（满足交接文档 5.7 / 步骤 8）。
"""

from __future__ import annotations

import pathlib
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


@dataclass
class MidiNote:
    start: float
    end: float
    pitch: int
    velocity: int = 80

    def __post_init__(self) -> None:
        self.start = max(0.0, float(self.start))
        self.end = max(self.start, float(self.end))
        self.pitch = int(self.pitch)
        self.velocity = int(max(1, min(127, self.velocity)))

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class MidiTrack:
    name: str
    notes: list[MidiNote] = field(default_factory=list)
    program: int = 0
    is_drum: bool = False
    source: str = ""
    color: str = "#8e8e98"

    @property
    def duration(self) -> float:
        if not self.notes:
            return 0.0
        return max(n.end for n in self.notes)

    @property
    def pitch_range(self) -> tuple[int, int] | None:
        if not self.notes:
            return None
        pitches = [n.pitch for n in self.notes]
        return min(pitches), max(pitches)

    def add(self, note: MidiNote) -> None:
        self.notes.append(note)

    def sort(self) -> None:
        self.notes.sort(key=lambda n: (n.start, n.pitch))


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
        pm = pretty_midi.PrettyMIDI(resolution=self.ticks_per_beat)
        for tr in self.tracks:
            inst = pretty_midi.Instrument(program=tr.program, is_drum=tr.is_drum,
                                          name=_latin1(tr.name))
            for n in tr.notes:
                inst.notes.append(
                    pretty_midi.Note(start=n.start, end=n.end, pitch=n.pitch, velocity=n.velocity)
                )
            pm.instruments.append(inst)
        # 速度写入 tick scale
        try:
            pm._tick_scales = [(0, 60.0 / (self.tempo * self.ticks_per_beat))]
        except Exception:
            pass
        return pm

    # ------------------------------------------------------------------
    # 导入 / 导出
    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path: str | pathlib.Path) -> "MidiProject":
        """从标准 MIDI 文件读入（Type 0/1）。"""
        p = pathlib.Path(path)
        if not p.exists():
            raise ExportError(f"MIDI 文件不存在：{p}")
        try:
            mid = mido.MidiFile(str(p))
        except Exception as exc:
            raise ExportError(f"MIDI 解析失败：{exc}") from exc

        tpb = mid.ticks_per_beat
        tempo = int(round(60000000 / DEFAULT_MIDI_TEMPO))
        proj = cls(tempo=DEFAULT_MIDI_TEMPO, ticks_per_beat=tpb, name=p.stem)

        for idx, track in enumerate(mid.tracks):
            tr = MidiTrack(name=f"Track {idx + 1}")
            abs_tick = 0
            active: dict[tuple[int, int], tuple[int, int]] = {}  # (ch,pitch) -> (start_tick, velocity)
            for msg in track:
                abs_tick += msg.time
                if msg.type == "set_tempo":
                    tempo = msg.tempo
                    proj.tempo = 60000000.0 / tempo
                elif msg.type == "program_change":
                    tr.program = msg.program
                elif msg.type == "note_on" and msg.velocity > 0:
                    key = (msg.channel, msg.note)
                    if key in active:
                        # 未关闭的重复音符：先补一条
                        st, vel = active.pop(key)
                        tr.add(MidiNote(
                            start=mido.tick2second(st, tpb, tempo),
                            end=mido.tick2second(abs_tick, tpb, tempo),
                            pitch=msg.note, velocity=vel,
                        ))
                    active[key] = (abs_tick, msg.velocity)
                elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                    key = (msg.channel, msg.note)
                    if key in active:
                        st, vel = active.pop(key)
                        tr.add(MidiNote(
                            start=mido.tick2second(st, tpb, tempo),
                            end=mido.tick2second(abs_tick, tpb, tempo),
                            pitch=msg.note, velocity=vel,
                        ))
            tr.sort()
            proj.tracks.append(tr)

        proj.tracks = [t for t in proj.tracks if t.notes]
        if not proj.tracks:
            proj.tracks.append(MidiTrack(name="Track 1"))
        return proj

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        return export_midi(self, path)

    def merge_all(self, name: str = "合并") -> MidiTrack:
        """把所有音轨合并成一条（P1 多轨合并导出的基础）。"""
        merged = MidiTrack(name=name, program=0, source="merged")
        for tr in self.tracks:
            merged.notes.extend(MidiNote(n.start, n.end, n.pitch, n.velocity) for n in tr.notes)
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

    try:
        mid = mido.MidiFile(type=1, ticks_per_beat=project.ticks_per_beat)
        tempo = int(round(60000000.0 / max(20.0, project.tempo)))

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
                    mido.Message("program_change", channel=ch, program=tr.program % 128, time=0)
                )

            events: list[tuple[int, int, str, MidiNote]] = []
            for n in tr.notes:
                start_tick = int(round(mido.second2tick(n.start, project.ticks_per_beat, tempo)))
                end_tick = int(round(mido.second2tick(n.end, project.ticks_per_beat, tempo)))
                if end_tick <= start_tick:
                    end_tick = start_tick + 1
                # 同 tick 时 note_off 优先（priority 0）
                events.append((start_tick, 1, "on", n))
                events.append((end_tick, 0, "off", n))
            events.sort(key=lambda e: (e[0], e[1]))

            last = 0
            for tick, _, kind, n in events:
                delta = max(0, tick - last)
                if kind == "on":
                    mtrack.append(mido.Message(
                        "note_on", channel=ch, note=n.pitch % 128,
                        velocity=n.velocity % 128, time=delta,
                    ))
                else:
                    mtrack.append(mido.Message(
                        "note_off", channel=ch, note=n.pitch % 128, velocity=0, time=delta,
                    ))
                last = tick
            mtrack.append(mido.MetaMessage("end_of_track", time=0))
            mid.tracks.append(mtrack)

        mid.save(str(out))
    except ExportError:
        raise
    except Exception as exc:
        raise ExportError(f"MIDI 导出失败：{exc}") from exc

    log.info("MIDI 已导出：%s（%d 轨 / %d 音符）", out, project.track_count, project.note_count)
    return out
