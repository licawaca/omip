"""P0-10 转写质量逻辑回归：后处理不再误删真实音符。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p0_quality.py
"""

from __future__ import annotations

import os
import sys
import pathlib

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.postprocess import PostprocessParams, process_project  # noqa: E402
from midi_ai.core.transcription_quality import (  # noqa: E402
    agreement,
    compare_projects,
    evaluate_postprocess,
    note_stats,
)


def _project(notes) -> MidiProject:
    track = MidiTrack(name="Piano", notes=list(notes))
    return MidiProject(tracks=[track], name="test")


def test_exact_touch_not_merged() -> None:
    """首尾相接的重复音是重新起音，不能被合并成长音。"""
    raw = _project([
        MidiNote(0.0, 1.0, 60),
        MidiNote(1.0, 2.0, 60),   # b.start == a.end
        MidiNote(3.0, 3.5, 62),
        MidiNote(3.2, 4.0, 62),   # 真正重叠 → 应合并
    ])
    final = process_project(raw, PostprocessParams())
    notes = sorted(final.tracks[0].notes, key=lambda n: n.start)
    assert len(notes) == 3, f"应保留 3 个音符，实际 {len(notes)}"
    assert notes[0].start == 0.0 and notes[0].end == 1.0
    assert notes[1].start == 1.0 and notes[1].end == 2.0
    assert notes[2].start == 3.0 and notes[2].end == 4.0
    print("  首尾相接不合并：PASS")


def test_short_note_threshold() -> None:
    """默认 10ms 阈值保留 12.5ms 单帧极速连击与齐奏重音，只删更短的毛刺碎音。"""
    raw = _project([
        MidiNote(0.0, 0.0125, 60),  # 12.5ms：保留（MuScriptor 80Hz 单帧重音）
        MidiNote(1.0, 1.006, 62),   # 6ms：删除
    ])
    final = process_project(raw, PostprocessParams())
    pitches = sorted(n.pitch for n in final.tracks[0].notes)
    assert pitches == [60], f"应保留 12.5ms 音符并滤除 6ms 毛刺，实际 {pitches}"

    kept = process_project(raw, PostprocessParams(min_note_duration=0.005))
    assert kept.note_count == 2
    print("  最短音符阈值：PASS")


def test_process_is_pure() -> None:
    raw = _project([MidiNote(0.0, 1.0, 60), MidiNote(0.5, 2.0, 60)])
    before = [(n.start, n.end, n.pitch, n.velocity) for n in raw.tracks[0].notes]
    process_project(raw, PostprocessParams())
    after = [(n.start, n.end, n.pitch, n.velocity) for n in raw.tracks[0].notes]
    assert before == after, "后处理不得修改输入工程的音符"
    assert raw.note_count == 2
    print("  后处理纯函数：PASS")


def test_old_then_new_no_contamination() -> None:
    """同一 raw project 先做旧后处理后做新后处理，新结果不得被旧结果污染。"""
    raw = _project([
        MidiNote(0.0, 1.0, 60),
        MidiNote(1.0, 2.0, 60),   # 首尾相接
        MidiNote(3.0, 3.5, 62),
        MidiNote(3.2, 4.0, 62),   # 真正重叠
    ])
    old = process_project(raw, PostprocessParams(min_note_duration=0.05, merge_gap=0.02))
    new = process_project(raw, PostprocessParams(min_note_duration=0.03, merge_gap=0.0))
    assert old.note_count == 2, f"旧后处理应合并成 2 个音符，实际 {old.note_count}"
    assert new.note_count == 3, f"新后处理应保留 3 个音符，实际 {new.note_count}"
    print("  旧/新后处理无交叉污染：PASS")


def test_compare_projects() -> None:
    gt = _project([
        MidiNote(0.0, 1.0, 60),
        MidiNote(1.0, 2.0, 62),
        MidiNote(2.0, 3.0, 64),
    ])
    cand = _project([
        MidiNote(0.0, 1.0, 60),
        MidiNote(1.0, 2.0, 62),
        MidiNote(5.0, 6.0, 72),   # 多识别
    ])
    result = compare_projects(gt, cand)
    assert result["matched"] == 2, result
    assert abs(result["precision"] - 2 / 3) < 1e-3, result
    assert abs(result["recall"] - 2 / 3) < 1e-3, result
    assert 0.0 < result["f1"] < 1.0, result
    print("  Note P/R/F1：PASS")


def test_agreement_and_evaluate() -> None:
    a = _project([MidiNote(0.0, 1.0, 60), MidiNote(1.0, 2.0, 62)])
    b = _project([MidiNote(0.0, 1.0, 60)])
    ag = agreement(a, b)
    assert ag["common"] == 1 and ag["only_a"] == 1 and ag["only_b"] == 0, ag

    raw = _project([MidiNote(0.0, 1.0, 60), MidiNote(2.0, 2.01, 62)])
    final = process_project(raw, PostprocessParams())
    ev = evaluate_postprocess(raw, final)
    assert ev["raw_notes"] == 2 and ev["final_notes"] == 1, ev
    assert ev["removed"] == 1, ev
    assert note_stats(final)["notes"] == 1
    print("  一致性与后处理评估：PASS")


def main() -> int:
    test_exact_touch_not_merged()
    test_short_note_threshold()
    test_process_is_pure()
    test_old_then_new_no_contamination()
    test_compare_projects()
    test_agreement_and_evaluate()
    print("P0-10 质量逻辑回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
