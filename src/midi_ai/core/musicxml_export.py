"""标准 MusicXML 4.0（钢琴左右手双谱表）无依赖导出器（兼容 MuseScore 4 / Sibelius / Dorico）。"""

from __future__ import annotations

import copy
import os
import pathlib
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any

from ..exceptions import ExportError
from .hand_separation import separate_hands
from .midi_project import MidiNote, MidiProject, TimeSignatureEvent

_DIVISIONS = 24  # 四分音符 = 24 ticks；支持 1/16(=6), 1/32(=3), 八分三连音(=8)
_VALID_REST_DURATIONS: tuple[tuple[int, str, bool], ...] = (
    (96, "whole", False),
    (72, "half", True),
    (48, "half", False),
    (36, "quarter", True),
    (24, "quarter", False),
    (18, "eighth", True),
    (12, "eighth", False),
    (8, "eighth", False),
    (6, "16th", False),
    (4, "16th", False),
    (3, "32nd", False),
    (2, "32nd", False),
    (1, "64th", False),
)

_SHARP_SPELLINGS: tuple[tuple[str, int], ...] = (
    ("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0),
)
_FLAT_SPELLINGS: tuple[tuple[str, int], ...] = (
    ("C", 0), ("D", -1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
    ("G", -1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0),
)
_PC_FROM_NAME: dict[str, int] = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "F": 5,
    "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11,
}

# Krumhansl-Schmuckler 大调/小调音级轮廓
_KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
_MAJOR_ROOT_FIFTHS = {0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 5: -1, 10: -2, 3: -3, 8: -4, 1: -5, 6: 6}
_MINOR_ROOT_FIFTHS = {9: 0, 4: 1, 11: 2, 6: 3, 1: 4, 8: 5, 2: -1, 7: -2, 0: -3, 5: -4, 10: -5, 3: -6}


@dataclass(slots=True)
class _BarSpec:
    index: int
    start_sec: float
    end_sec: float
    num: int
    den: int
    bar_div: int
    bpm: float


@dataclass(slots=True)
class _BarNoteSeg:
    start_div: int
    dur_div: int
    pitch: int
    staff: int  # 1 = Right Hand, 2 = Left Hand
    tie_start: bool
    tie_stop: bool
    finger: int = 0


def _estimate_fifths(notes: list[MidiNote]) -> int:
    if not notes:
        return 0
    hist = [0.0] * 12
    for n in notes:
        hist[n.pitch % 12] += max(0.05, n.duration) * (0.4 + 0.6 * n.velocity / 127.0)
    total = sum(hist)
    if total <= 0:
        return 0
    best_corr = -1e9
    best_fifths = 0
    for root in range(12):
        rot = [hist[(root + i) % 12] for i in range(12)]
        maj_c = sum(a * b for a, b in zip(rot, _KS_MAJOR))
        min_c = sum(a * b for a, b in zip(rot, _KS_MINOR))
        if maj_c > best_corr:
            best_corr = maj_c
            best_fifths = _MAJOR_ROOT_FIFTHS.get(root, 0)
        if min_c > best_corr:
            best_corr = min_c
            best_fifths = _MINOR_ROOT_FIFTHS.get(root, 0)
    return max(-5, min(5, best_fifths))


def _tempo_at(project: MidiProject, t: float) -> float:
    if project.tempo_map:
        bpm = project.tempo_map[0].bpm
        for ev in project.tempo_map:
            if ev.time <= t + 1e-4:
                bpm = ev.bpm
            else:
                break
        return max(20.0, min(400.0, float(bpm)))
    return max(20.0, min(400.0, float(project.tempo or 120.0)))


def _ts_at(project: MidiProject, t: float) -> tuple[int, int]:
    if project.time_signatures:
        num, den = project.time_signatures[0].numerator, project.time_signatures[0].denominator
        for ts in project.time_signatures:
            if ts.time <= t + 1e-4:
                num, den = ts.numerator, ts.denominator
            else:
                break
        return int(num), int(den)
    return 4, 4


def _build_bars(project: MidiProject, total_dur: float) -> list[_BarSpec]:
    bars: list[_BarSpec] = []
    db = sorted(set(round(float(x), 4) for x in (project.downbeats or []) if x >= 0.0))
    if len(db) >= 2:
        # 从真实强拍划分小节
        boundaries = list(db)
        if boundaries[0] > 0.25:
            boundaries.insert(0, 0.0)
        else:
            boundaries[0] = 0.0
        last_len = max(0.5, boundaries[-1] - boundaries[-2])
        while boundaries[-1] < total_dur - 0.05:
            boundaries.append(boundaries[-1] + last_len)
        for i in range(len(boundaries) - 1):
            s = boundaries[i]
            e = boundaries[i + 1]
            num, den = _ts_at(project, s)
            bar_div = max(12, int(round(_DIVISIONS * num * (4.0 / den))))
            bpm = round(_tempo_at(project, s), 1)
            bars.append(_BarSpec(i + 1, s, e, num, den, bar_div, bpm))
        return bars

    cur = 0.0
    idx = 1
    end_limit = max(total_dur, 0.5)
    while cur < end_limit - 1e-3 or idx == 1:
        num, den = _ts_at(project, cur)
        bpm = round(_tempo_at(project, cur), 1)
        bar_sec = max(0.4, num * (4.0 / den) * (60.0 / bpm))
        bar_div = max(12, int(round(_DIVISIONS * num * (4.0 / den))))
        bars.append(_BarSpec(idx, cur, cur + bar_sec, num, den, bar_div, bpm))
        cur += bar_sec
        idx += 1
        if idx > 2000:
            break
    return bars


def _decompose_duration(dur_div: int) -> list[tuple[int, str, bool]]:
    rem = max(1, int(dur_div))
    parts: list[tuple[int, str, bool]] = []
    while rem > 0:
        picked = None
        for d, ntype, dot in _VALID_REST_DURATIONS:
            if d <= rem:
                picked = (d, ntype, dot)
                break
        if picked is None:
            picked = (1, "64th", False)
        parts.append(picked)
        rem -= picked[0]
    return parts


def _quantize_div(val: float, bar_div: int) -> int:
    # 吸附到 1/32 (=3) 或 1/16 (=6)
    step = 3
    q = int(round(val / step)) * step
    return max(0, min(bar_div, q))


def _spell_pitch(pitch: int, fifths: int) -> tuple[str, int, int]:
    pc = int(pitch) % 12
    octave = int(pitch) // 12 - 1
    step, alter = (_FLAT_SPELLINGS if fifths < 0 else _SHARP_SPELLINGS)[pc]
    return step, alter, octave


def _add_rest_elements(parent: ET.Element, dur_div: int, staff: int, voice: int) -> None:
    for d, ntype, dot in _decompose_duration(dur_div):
        note_el = ET.SubElement(parent, "note")
        ET.SubElement(note_el, "rest")
        ET.SubElement(note_el, "duration").text = str(d)
        ET.SubElement(note_el, "voice").text = str(voice)
        ET.SubElement(note_el, "type").text = ntype
        if dot:
            ET.SubElement(note_el, "dot")
        ET.SubElement(note_el, "staff").text = str(staff)


def _add_chord_note_elements(
    parent: ET.Element,
    segs: list[_BarNoteSeg],
    *,
    dur_div: int,
    fifths: int,
    staff: int,
    voice: int,
) -> None:
    parts = _decompose_duration(dur_div)
    first_part = parts[0]
    for p_idx, (part_d, ntype, dot) in enumerate(parts):
        is_first_seg_part = p_idx == 0
        is_last_seg_part = p_idx == len(parts) - 1
        for n_idx, seg in enumerate(segs):
            note_el = ET.SubElement(parent, "note")
            if n_idx > 0:
                ET.SubElement(note_el, "chord")
            step, alter, octave = _spell_pitch(seg.pitch, fifths)
            pitch_el = ET.SubElement(note_el, "pitch")
            ET.SubElement(pitch_el, "step").text = step
            if alter != 0:
                ET.SubElement(pitch_el, "alter").text = str(alter)
            ET.SubElement(pitch_el, "octave").text = str(octave)
            ET.SubElement(note_el, "duration").text = str(part_d)

            need_tie_stop = seg.tie_stop and is_first_seg_part
            need_tie_start = (seg.tie_start and is_last_seg_part) or (not is_last_seg_part)
            # 若是多段分解的第一段，同样标 tie start/stop 衔接下一分解块
            if p_idx > 0:
                need_tie_stop = True

            if need_tie_stop:
                ET.SubElement(note_el, "tie", type="stop")
            if need_tie_start:
                ET.SubElement(note_el, "tie", type="start")
            ET.SubElement(note_el, "voice").text = str(voice)
            ET.SubElement(note_el, "type").text = ntype
            if dot:
                ET.SubElement(note_el, "dot")
            ET.SubElement(note_el, "staff").text = str(staff)
            if need_tie_stop or need_tie_start or (is_first_seg_part and not seg.tie_stop and 1 <= seg.finger <= 5):
                nots = ET.SubElement(note_el, "notations")
                if need_tie_stop:
                    ET.SubElement(nots, "tied", type="stop")
                if need_tie_start:
                    ET.SubElement(nots, "tied", type="start")
                if is_first_seg_part and not seg.tie_stop and 1 <= seg.finger <= 5:
                    tech = ET.SubElement(nots, "technical")
                    ET.SubElement(tech, "fingering").text = str(seg.finger)
    _ = first_part


def _render_staff_voice(
    measure_el: ET.Element,
    segs: list[_BarNoteSeg],
    *,
    bar_div: int,
    fifths: int,
    staff: int,
    voice: int,
) -> None:
    if not segs:
        _add_rest_elements(measure_el, bar_div, staff=staff, voice=voice)
        return

    # 按起始 div 聚合成和弦组，截断延长防止跨组重叠
    by_start: dict[int, list[_BarNoteSeg]] = {}
    for seg in segs:
        by_start.setdefault(seg.start_div, []).append(seg)
    starts = sorted(by_start.keys())

    cursor = 0
    for i, st_div in enumerate(starts):
        if st_div > cursor:
            _add_rest_elements(measure_el, st_div - cursor, staff=staff, voice=voice)
            cursor = st_div
        group = sorted(by_start[st_div], key=lambda s: s.pitch)
        nxt_limit = starts[i + 1] if i + 1 < len(starts) else bar_div
        grp_dur = min(max(s.dur_div for s in group), max(1, nxt_limit - st_div))
        _add_chord_note_elements(
            measure_el,
            group,
            dur_div=grp_dur,
            fifths=fifths,
            staff=staff,
            voice=voice,
        )
        cursor = st_div + grp_dur

    if cursor < bar_div:
        _add_rest_elements(measure_el, bar_div - cursor, staff=staff, voice=voice)


def _add_harmony_element(parent: ET.Element, chord_root: str, quality: str, bass: str, fifths: int) -> None:
    harm = ET.SubElement(parent, "harmony")
    pc = _PC_FROM_NAME.get(chord_root.upper(), 0)
    step, alter, _ = _spell_pitch(60 + pc, fifths)
    root_el = ET.SubElement(harm, "root")
    ET.SubElement(root_el, "root-step").text = step
    if alter != 0:
        ET.SubElement(root_el, "root-alter").text = str(alter)
    kind_map = {
        "": "major",
        "m": "minor",
        "7": "dominant",
        "maj7": "major-seventh",
        "m7": "minor-seventh",
        "dim": "diminished",
        "aug": "augmented",
        "sus4": "suspended-fourth",
        "sus2": "suspended-second",
    }
    ET.SubElement(harm, "kind", text=quality or "").text = kind_map.get(quality, "major")
    if bass:
        bpc = _PC_FROM_NAME.get(bass.upper(), 0)
        bstep, balter, _ = _spell_pitch(60 + bpc, fifths)
        bass_el = ET.SubElement(harm, "bass")
        ET.SubElement(bass_el, "bass-step").text = bstep
        if balter != 0:
            ET.SubElement(bass_el, "bass-alter").text = str(balter)


def build_musicxml(project: MidiProject, *, title: str | None = None) -> tuple[str, dict[str, Any]]:
    """在内存中构建标准 MusicXML 4.0（左右手钢琴大谱表 + 拍号/速度/和弦/指法）与小节时间索引。"""
    work = copy.deepcopy(project)
    all_notes = [n for tr in work.tracks if not tr.is_drum for n in tr.notes]
    if all_notes and not any(n.hand in ("L", "R") for n in all_notes):
        separate_hands(work, in_place=True)
        all_notes = [n for tr in work.tracks if not tr.is_drum for n in tr.notes]

    fifths = _estimate_fifths(all_notes)
    bars = _build_bars(work, work.duration)

    # 将每个音符切分映射到覆盖的小节
    bar_segs: dict[tuple[int, int], list[_BarNoteSeg]] = {}
    for n in all_notes:
        staff = 2 if n.hand == "L" else 1
        for bar in bars:
            if n.end <= bar.start_sec + 1e-4 or n.start >= bar.end_sec - 1e-4:
                continue
            b_len = max(1e-4, bar.end_sec - bar.start_sec)
            rel_s = max(0.0, n.start - bar.start_sec) / b_len * bar.bar_div
            rel_e = min(b_len, n.end - bar.start_sec) / b_len * bar.bar_div
            s_div = min(bar.bar_div - 3, _quantize_div(rel_s, bar.bar_div))
            e_div = max(s_div + 3, _quantize_div(rel_e, bar.bar_div))
            e_div = min(bar.bar_div, e_div)
            tie_stop = n.start < bar.start_sec - 0.03
            tie_start = n.end > bar.end_sec + 0.03
            bar_segs.setdefault((bar.index, staff), []).append(
                _BarNoteSeg(
                    start_div=s_div,
                    dur_div=e_div - s_div,
                    pitch=max(21, min(108, int(n.pitch))),
                    staff=staff,
                    tie_start=tie_start,
                    tie_stop=tie_stop,
                    finger=int(getattr(n, "finger", 0) or 0),
                )
            )

    root = ET.Element("score-partwise", version="4.0")
    work_el = ET.SubElement(root, "work")
    ET.SubElement(work_el, "work-title").text = (title or "").strip() or work.name or "omip Piano Score"
    ident = ET.SubElement(root, "identification")
    enc = ET.SubElement(ident, "encoding")
    ET.SubElement(enc, "software").text = "omip"

    part_list = ET.SubElement(root, "part-list")
    score_part = ET.SubElement(part_list, "score-part", id="P1")
    ET.SubElement(score_part, "part-name").text = "Piano"

    part = ET.SubElement(root, "part", id="P1")
    prev_ts: tuple[int, int] | None = None
    prev_bpm: float | None = None
    emitted_chords: set[tuple[int, str]] = set()

    for b_idx, bar in enumerate(bars):
        m_el = ET.SubElement(part, "measure", number=str(bar.index))
        need_attr = b_idx == 0 or (bar.num, bar.den) != prev_ts
        if need_attr:
            attr = ET.SubElement(m_el, "attributes")
            if b_idx == 0:
                ET.SubElement(attr, "divisions").text = str(_DIVISIONS)
                key_el = ET.SubElement(attr, "key")
                ET.SubElement(key_el, "fifths").text = str(fifths)
            if b_idx == 0 or (bar.num, bar.den) != prev_ts:
                time_el = ET.SubElement(attr, "time")
                ET.SubElement(time_el, "beats").text = str(bar.num)
                ET.SubElement(time_el, "beat-type").text = str(bar.den)
                prev_ts = (bar.num, bar.den)
            if b_idx == 0:
                ET.SubElement(attr, "staves").text = "2"
                c1 = ET.SubElement(attr, "clef", number="1")
                ET.SubElement(c1, "sign").text = "G"
                ET.SubElement(c1, "line").text = "2"
                c2 = ET.SubElement(attr, "clef", number="2")
                ET.SubElement(c2, "sign").text = "F"
                ET.SubElement(c2, "line").text = "4"

        if prev_bpm is None or abs(bar.bpm - prev_bpm) >= 2.0:
            dir_el = ET.SubElement(m_el, "direction", placement="above")
            dt_el = ET.SubElement(dir_el, "direction-type")
            met = ET.SubElement(dt_el, "metronome")
            ET.SubElement(met, "beat-unit").text = "quarter"
            ET.SubElement(met, "per-minute").text = str(int(round(bar.bpm)))
            ET.SubElement(dir_el, "sound", tempo=f"{bar.bpm:.1f}")
            prev_bpm = bar.bpm

        # 当前小节首个活跃和弦标记
        for ch in work.chords or []:
            if ch.end > bar.start_sec + 0.02 and ch.start < bar.end_sec - 0.02:
                ckey = (bar.index, ch.symbol)
                if ckey not in emitted_chords and ch.root:
                    _add_harmony_element(m_el, ch.root, ch.quality, ch.bass, fifths)
                    emitted_chords.add(ckey)
                break

        _render_staff_voice(
            m_el,
            bar_segs.get((bar.index, 1), []),
            bar_div=bar.bar_div,
            fifths=fifths,
            staff=1,
            voice=1,
        )
        backup = ET.SubElement(m_el, "backup")
        ET.SubElement(backup, "duration").text = str(bar.bar_div)
        _render_staff_voice(
            m_el,
            bar_segs.get((bar.index, 2), []),
            bar_div=bar.bar_div,
            fifths=fifths,
            staff=2,
            voice=2,
        )

    ET.indent(root, space="  ")
    xml_body = ET.tostring(root, encoding="unicode")
    full_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n'
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">\n'
        + xml_body
        + "\n"
    )
    measures_meta = [
        {
            "index": bar.index,
            "start_sec": round(bar.start_sec, 4),
            "end_sec": round(bar.end_sec, 4),
            "num": bar.num,
            "den": bar.den,
            "bpm": bar.bpm,
        }
        for bar in bars
    ]
    return full_xml, {
        "measures": measures_meta,
        "measure_count": len(bars),
        "note_count": len(all_notes),
        "fifths": fifths,
    }


def export_musicxml(project: MidiProject, path: str | pathlib.Path, *, title: str | None = None) -> dict[str, Any]:
    """将 MidiProject 导出为标准 MusicXML 4.0（左右手钢琴大谱表 + 拍号/速度/和弦/指法）。"""
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    full_xml, meta = build_musicxml(project, title=title)

    tmp = out.with_name(f".{out.name}.{os.getpid()}.{threading.get_ident()}.tmp.musicxml")
    try:
        tmp.write_text(full_xml, encoding="utf-8")
        os.replace(tmp, out)
    except Exception as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise ExportError(f"MusicXML 导出失败：{exc}") from exc

    return {
        "path": str(out),
        "measures": meta["measure_count"],
        "note_count": meta["note_count"],
        "fifths": meta["fifths"],
    }
