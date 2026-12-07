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
class TempoEvent:
    time: float
    bpm: float

    def __post_init__(self) -> None:
        t = float(self.time)
        b = float(self.bpm)
        self.time = max(0.0, t) if math.isfinite(t) else 0.0
        self.bpm = max(20.0, min(400.0, b)) if math.isfinite(b) and b > 0 else float(DEFAULT_MIDI_TEMPO)


@dataclass(slots=True)
class TimeSignatureEvent:
    time: float
    numerator: int = 4
    denominator: int = 4

    def __post_init__(self) -> None:
        t = float(self.time)
        self.time = max(0.0, t) if math.isfinite(t) else 0.0
        self.numerator = max(1, min(16, int(self.numerator)))
        den = int(self.denominator)
        self.denominator = den if den in (1, 2, 4, 8, 16) else 4


@dataclass(slots=True)
class ChordEvent:
    start: float
    end: float
    symbol: str
    root: str = ""
    quality: str = ""
    bass: str = ""

    def __post_init__(self) -> None:
        s = float(self.start)
        e = float(self.end)
        self.start = max(0.0, s) if math.isfinite(s) else 0.0
        self.end = max(self.start, e) if math.isfinite(e) else self.start
        self.symbol = str(self.symbol or "").strip()
        self.root = str(self.root or "").strip()
        self.quality = str(self.quality or "").strip()
        self.bass = str(self.bass or "").strip()


@dataclass(slots=True)
class MidiNote:
    start: float
    end: float
    pitch: int
    velocity: int = 80
    votes: int = field(default=0, compare=False, repr=False)
    confidence: float = field(default=1.0, compare=False, repr=False)
    hand: str = field(default="", compare=False, repr=False)
    finger: int = field(default=0, compare=False, repr=False)

    def __post_init__(self) -> None:
        s = float(self.start)
        e = float(self.end)
        self.start = max(0.0, s) if math.isfinite(s) else 0.0
        self.end = max(self.start, e) if math.isfinite(e) else self.start
        self.pitch = int(self.pitch)
        self.velocity = int(max(1, min(127, self.velocity)))
        self.votes = max(0, int(self.votes))
        c = float(self.confidence)
        self.confidence = max(0.0, min(1.0, c)) if math.isfinite(c) else 1.0
        h = str(self.hand or "").strip().upper()
        self.hand = h if h in ("L", "R") else ""
        try:
            f = int(self.finger)
        except (TypeError, ValueError):
            f = 0
        self.finger = f if 1 <= f <= 5 else 0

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
    color: str = "#5b9dff"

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
    tempo_map: list[TempoEvent] = field(default_factory=list)
    time_signatures: list[TimeSignatureEvent] = field(default_factory=list)
    beats: list[float] = field(default_factory=list)
    downbeats: list[float] = field(default_factory=list)
    chords: list[ChordEvent] = field(default_factory=list)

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
        assign_track_colors(tracks)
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

        # 第一遍扫描全部音轨收集全局速度表与拍号表，分段积分换算秒数，避免多速漂移
        default_us = int(round(60000000.0 / DEFAULT_MIDI_TEMPO))
        tempo_events: list[tuple[int, int]] = []
        ts_events: list[tuple[int, int, int]] = []
        for tr_msgs in mid.tracks:
            abs_tick = 0
            for msg in tr_msgs:
                abs_tick += int(msg.time)
                if msg.type == "set_tempo" and int(getattr(msg, "tempo", 0)) > 0:
                    tempo_events.append((abs_tick, int(msg.tempo)))
                elif msg.type == "time_signature":
                    num = max(1, min(16, int(getattr(msg, "numerator", 4))))
                    den = int(getattr(msg, "denominator", 4))
                    den = den if den in (1, 2, 4, 8, 16) else 4
                    ts_events.append((abs_tick, num, den))
        tempo_events.sort(key=lambda pair: pair[0])  # Python sort 稳定：同 tick 保留最后出现者
        tempo_changes: list[tuple[int, int]] = [(0, default_us)]
        for tick, us in tempo_events:
            if tempo_changes[-1][0] == tick:
                tempo_changes[-1] = (tick, us)
            else:
                tempo_changes.append((tick, us))

        ts_events.sort(key=lambda item: item[0])
        ts_changes: list[tuple[int, int, int]] = []
        for tick, num, den in ts_events:
            if ts_changes and ts_changes[-1][0] == tick:
                ts_changes[-1] = (tick, num, den)
            else:
                ts_changes.append((tick, num, den))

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
        proj_tempo_map = (
            [TempoEvent(time=_tick_to_sec(t), bpm=60000000.0 / us) for t, us in tempo_changes]
            if tempo_events
            else []
        )
        proj_ts = [
            TimeSignatureEvent(time=_tick_to_sec(t), numerator=num, denominator=den)
            for t, num, den in ts_changes
        ]
        proj = cls(
            tempo=init_bpm,
            ticks_per_beat=tpb,
            name=p.stem,
            tempo_map=proj_tempo_map,
            time_signatures=proj_ts,
        )

        for idx, track in enumerate(mid.tracks):
            track_name = ""
            prog_by_ch: dict[int, int] = {}
            abs_tick = 0
            active: dict[tuple[int, int], tuple[int, int]] = {}  # (ch, pitch) -> (start_tick, velocity)
            buckets: dict[int, list[MidiNote]] = {}
            cc_buckets: dict[int, list[MidiControlChange]] = {}

            for msg in track:
                abs_tick += int(msg.time)
                if msg.type == "track_name" and getattr(msg, "name", ""):
                    track_name = str(msg.name)
                elif msg.type == "program_change":
                    ch = int(getattr(msg, "channel", 0))
                    prog_by_ch[ch] = max(0, min(127, int(msg.program)))
                elif msg.type == "control_change":
                    ch = int(getattr(msg, "channel", 0))
                    cc_buckets.setdefault(ch, []).append(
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
                        buckets.setdefault(ch, []).append(MidiNote(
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
                        buckets.setdefault(ch, []).append(MidiNote(
                            start=_tick_to_sec(st),
                            end=_tick_to_sec(max(st + 1, abs_tick)),
                            pitch=int(msg.note), velocity=vel,
                        ))

            # 轨尾尚未闭合的音符按轨末时刻补齐，避免静默丢失
            for (ch, pitch), (st, vel) in active.items():
                buckets.setdefault(ch, []).append(MidiNote(
                    start=_tick_to_sec(st),
                    end=_tick_to_sec(max(st + 1, abs_tick)),
                    pitch=pitch, velocity=vel,
                ))

            used_chs = sorted(set(buckets.keys()) | set(cc_buckets.keys()))
            multi_ch = len(used_chs) > 1
            for ch in used_chs:
                is_d = ch == 9
                notes = buckets.get(ch, [])
                ccs = cc_buckets.get(ch, [])
                if not notes and not ccs:
                    continue
                default_name = f"Drums {idx + 1}" if is_d else f"Track {len(proj.tracks) + 1}"
                eff_name = track_name or default_name
                if track_name and multi_ch:
                    eff_name = f"{track_name} (Drums)" if is_d else f"{track_name} (Ch {ch + 1})"
                lower_name = eff_name.lower()
                default_hand = ""
                if not is_d:
                    if "right hand" in lower_name or "右手" in eff_name:
                        default_hand = "R"
                    elif "left hand" in lower_name or "左手" in eff_name:
                        default_hand = "L"
                if default_hand:
                    for note in notes:
                        if not note.hand:
                            note.hand = default_hand
                tr = MidiTrack(
                    name=eff_name,
                    notes=notes,
                    control_changes=ccs,
                    program=0 if is_d else prog_by_ch.get(ch, 0),
                    is_drum=is_d,
                )
                tr.sort()
                proj.tracks.append(tr)

        if not proj.tracks:
            proj.tracks.append(MidiTrack(name="Track 1"))
        assign_track_colors(proj.tracks)
        return proj

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        return export_midi(self, path)

    def merge_all(self, name: str = "合并") -> MidiTrack:
        """把所有音轨合并成一条（保留全部音符与 CC64/CC66/CC67 踏板控制事件）。"""
        merged = MidiTrack(name=name, program=0, source="merged", color="#5b9dff")
        for tr in self.tracks:
            merged.notes.extend(
                MidiNote(
                    n.start,
                    n.end,
                    n.pitch,
                    n.velocity,
                    votes=n.votes,
                    confidence=n.confidence,
                    hand=n.hand,
                    finger=n.finger,
                )
                for n in tr.notes
            )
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


# OJO 语义安全的多轨调色板（避免禁用暗紫渐变色）
TRACK_COLOR_PALETTE: tuple[str, ...] = (
    "#5b9dff",  # 蓝（主旋律 / 钢琴）
    "#f5c451",  # 琥珀（吉他 / 弦乐）
    "#34d399",  # 翡翠（贝斯 / 木管）
    "#fb923c",  # 暖橙（伴奏 / 铜管）
    "#38bdf8",  # 天青（人声 / 合成）
    "#e87979",  # 珊瑚红（打击乐 / 鼓组）
    "#a3e635",  # 嫩绿
    "#facc15",  # 明黄
    "#2dd4bf",  # 碧绿
    "#94a3b8",  # 银灰
)


def assign_track_colors(tracks: list[MidiTrack]) -> None:
    """为多轨工程各音轨分配易区分颜色（单轨保留默认钢琴蓝）。"""
    if not tracks:
        return
    if len(tracks) == 1:
        if not tracks[0].color or tracks[0].color == "#8e8e98":
            tracks[0].color = "#5b9dff"
        return
    melody_idx = 0
    for tr in tracks:
        if tr.is_drum:
            tr.color = "#e87979"
        else:
            tr.color = TRACK_COLOR_PALETTE[melody_idx % len(TRACK_COLOR_PALETTE)]
            melody_idx += 1


def export_midi(
    project: MidiProject,
    path: str | pathlib.Path,
    *,
    split_hands_tracks: bool = False,
) -> pathlib.Path:
    """写出标准 Type 1 多轨 MIDI（支持可变 Tempo Map、真实拍号及可选左右手分轨）。"""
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

        # 构建分段速度表：[(tick, us_per_beat, actual_sec), ...]
        raw_tempos: list[tuple[float, float]] = []
        if project.tempo_map:
            sorted_tm = sorted(project.tempo_map, key=lambda e: max(0.0, float(e.time)))
            for ev in sorted_tm:
                t_sec = max(0.0, float(ev.time))
                bpm_val = max(20.0, min(400.0, float(ev.bpm)))
                if raw_tempos and abs(t_sec - raw_tempos[-1][0]) <= 1e-4:
                    raw_tempos[-1] = (t_sec, bpm_val)
                else:
                    raw_tempos.append((t_sec, bpm_val))
            if raw_tempos[0][0] > 1e-4:
                raw_tempos.insert(0, (0.0, tempo_bpm))
            else:
                raw_tempos[0] = (0.0, raw_tempos[0][1])
        else:
            raw_tempos = [(0.0, tempo_bpm)]

        tempo_segs: list[tuple[int, int, float]] = []
        first_us = int(round(60000000.0 / raw_tempos[0][1]))
        tempo_segs.append((0, first_us, 0.0))
        for t_sec, bpm_val in raw_tempos[1:]:
            prev_tick, prev_us, prev_sec = tempo_segs[-1]
            dt_sec = max(0.0, t_sec - prev_sec)
            dt_ticks = int(round(dt_sec * tpb * 1e6 / prev_us))
            cur_us = int(round(60000000.0 / bpm_val))
            if dt_ticks <= 0:
                tempo_segs[-1] = (prev_tick, cur_us, prev_sec)
            else:
                cur_tick = prev_tick + dt_ticks
                actual_sec = prev_sec + dt_ticks / tpb * (prev_us / 1e6)
                tempo_segs.append((cur_tick, cur_us, actual_sec))

        def _sec_to_tick(sec: float) -> int:
            s = max(0.0, float(sec))
            seg_tick, seg_us, seg_sec = tempo_segs[0]
            for cand_tick, cand_us, cand_sec in tempo_segs[1:]:
                if cand_sec <= s + 1e-9:
                    seg_tick, seg_us, seg_sec = cand_tick, cand_us, cand_sec
                else:
                    break
            dt = max(0.0, s - seg_sec)
            return max(0, seg_tick + int(round(dt * tpb * 1e6 / seg_us)))

        conductor = mido.MidiTrack()
        conductor.append(mido.MetaMessage("track_name", name=_latin1(project.name or "Conductor"), time=0))
        cond_events: list[tuple[int, int, str, Any]] = [
            (tk, 0, "tempo", us) for tk, us, _ in tempo_segs
        ]
        if project.time_signatures:
            ts_dedup: list[tuple[int, int, int]] = []
            for ts in sorted(project.time_signatures, key=lambda x: max(0.0, float(x.time))):
                tk = _sec_to_tick(ts.time)
                num = max(1, min(16, int(ts.numerator)))
                den = int(ts.denominator) if int(ts.denominator) in (1, 2, 4, 8, 16) else 4
                if ts_dedup and ts_dedup[-1][0] == tk:
                    ts_dedup[-1] = (tk, num, den)
                else:
                    ts_dedup.append((tk, num, den))
            if ts_dedup[0][0] > 0:
                ts_dedup.insert(0, (0, 4, 4))
            for tk, num, den in ts_dedup:
                cond_events.append((tk, 1, "ts", (num, den)))
        else:
            cond_events.append((0, 1, "ts", (4, 4)))

        cond_events.sort(key=lambda item: (item[0], item[1]))
        cond_last = 0
        for tk, _, kind, payload in cond_events:
            delta = max(0, tk - cond_last)
            if kind == "tempo":
                conductor.append(mido.MetaMessage("set_tempo", tempo=int(payload), time=delta))
            else:
                num, den = payload
                conductor.append(mido.MetaMessage("time_signature", numerator=num, denominator=den, time=delta))
            cond_last = tk
        conductor.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(conductor)

        export_tracks: list[MidiTrack] = []
        if split_hands_tracks:
            for tr in project.tracks:
                if (
                    not tr.is_drum
                    and any(n.hand == "R" for n in tr.notes)
                    and any(n.hand == "L" for n in tr.notes)
                ):
                    r_notes = [n for n in tr.notes if n.hand != "L"]
                    l_notes = [n for n in tr.notes if n.hand == "L"]
                    export_tracks.append(
                        MidiTrack(
                            name=f"{tr.name} (Right Hand)",
                            notes=r_notes,
                            control_changes=list(tr.control_changes),
                            program=tr.program,
                            is_drum=False,
                            source=tr.source,
                            color="#5b9dff",
                        )
                    )
                    export_tracks.append(
                        MidiTrack(
                            name=f"{tr.name} (Left Hand)",
                            notes=l_notes,
                            control_changes=[],
                            program=tr.program,
                            is_drum=False,
                            source=tr.source,
                            color="#fb923c",
                        )
                    )
                else:
                    export_tracks.append(tr)
        else:
            export_tracks = list(project.tracks)

        channels = _assign_channels(export_tracks)
        for tr, ch in zip(export_tracks, channels):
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
                start_tick = _sec_to_tick(n.start)
                end_tick = max(start_tick + 1, _sec_to_tick(n.end))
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
                cc_tick = _sec_to_tick(cc.time)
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
