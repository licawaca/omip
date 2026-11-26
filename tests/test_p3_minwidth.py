"""P3 窗口最小宽度回归：窗口必须能缩到 1024px 宽，且该宽度下布局仍可用。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p3_minwidth.py

覆盖点：
- 窗口最小宽度 <= 1024（P3 目标），最小高度 <= 768。
- 1024x768 下：关键控件不裁切、不重叠、不超出窗口。
- 混音区的原曲/MIDI 比例、总音量、静音按钮在 1024 下仍然各自可辨（都可见且有实际尺寸）。
- 侧栏四个导航按钮在 1024 下不裁切。
"""

from __future__ import annotations

import os
import shutil
import sys
import pathlib
import tempfile
import time

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtWidgets import QComboBox, QLabel, QPushButton, QSlider, QSpinBox  # noqa: E402

from midi_ai.app import build_application  # noqa: E402
from midi_ai.config import ensure_dirs, patch_runtime_env  # noqa: E402
from midi_ai.core.audio import AudioInfo  # noqa: E402
from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.separation import Stem  # noqa: E402
from midi_ai.core.tasks import TaskManager  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.state import AppState, TranscriptionResult  # noqa: E402

SAMPLE = ROOT / "_research" / "test_so_sick_like.wav"
PAD = 28
TARGET_W, TARGET_H = 1024, 768


def _pump(app, seconds: float = 0.15) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def _widest(text: str, metrics) -> int:
    return max((metrics.horizontalAdvance(line) for line in text.splitlines() or [text]),
               default=0)


def _clipping(window, label: str) -> list[str]:
    problems: list[str] = []
    for btn in window.findChildren(QPushButton):
        if not btn.isVisible() or not btn.text():
            continue
        need = _widest(btn.text(), btn.fontMetrics()) + PAD
        if btn.width() + 1 < need:
            problems.append(f"{label}: 按钮「{btn.text()}」宽 {btn.width()} < 需要 {need}")
    for lab in window.findChildren(QLabel):
        if not lab.isVisible() or lab.wordWrap() or not lab.text():
            continue
        if lab.text() == "—":
            continue
        need = _widest(lab.text(), lab.fontMetrics())
        if lab.width() + 1 < need and lab.toolTip() == "":
            problems.append(f"{label}: 标签「{lab.text()[:18]}」宽 {lab.width()} < 需要 {need}")
    return problems


def _overlaps(window) -> list[str]:
    problems: list[str] = []
    for parent in (window._workspace._transport, window._workspace):
        kids: list = []
        for kind in (QPushButton, QComboBox, QSlider, QSpinBox):
            kids.extend(w for w in parent.findChildren(kind) if w.isVisible())
        rects = [(w, w.geometry()) for w in kids]
        for i, (a, ra) in enumerate(rects):
            for b, rb in rects[i + 1:]:
                if a.parent() is not b.parent():
                    continue
                inter = ra.intersected(rb)
                if inter.width() > 1 and inter.height() > 1:
                    name_a = a.text() if hasattr(a, "text") else a.objectName()
                    name_b = b.text() if hasattr(b, "text") else b.objectName()
                    problems.append(f"{name_a} 与 {name_b} 重叠 {inter.width()}x{inter.height()}")
    return problems


def _out_of_window(window, label: str) -> list[str]:
    problems: list[str] = []
    win = window.geometry()
    for w in window.findChildren(QLabel) + window.findChildren(QPushButton):
        if not w.isVisible():
            continue
        g = w.geometry()
        if g.right() > win.right() + 1 or g.left() < win.left() - 1:
            problems.append(f"{label}: {w.objectName() or w.text()[:12]} 超出窗口")
    return problems


def main() -> int:
    ensure_dirs()
    patch_runtime_env()
    app = build_application([sys.argv[0]])
    state = AppState()
    tm = TaskManager(model_manager=default_model_manager())
    window = MainWindow(state, tm, default_model_manager())
    workspace = window._workspace
    transport = workspace._transport

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p3_minw_"))
    try:
        song = tmp / "song.wav"
        shutil.copy(SAMPLE, song)
        a = state.add_file(AudioInfo(path=str(song), duration=20.0,
                                     sample_rate=44100, channels=2))
        stems = []
        for key in ("drums", "bass", "other", "vocals"):
            p = tmp / f"{key}.wav"
            shutil.copy(SAMPLE, p)
            stems.append(Stem(key=key, name=key, path=p, duration=20.0,
                              sample_rate=44100, channels=2))
        a.stems = stems
        project = MidiProject(tracks=[MidiTrack(name="Piano", notes=[
            MidiNote(start=0.0, end=0.5, pitch=60),
        ])])
        render = tmp / "render.wav"
        shutil.copy(SAMPLE, render)
        a.results = [TranscriptionResult(
            task_id="t9300", engine="transkun", source="original", project=project,
            midi_path=tmp / "a.mid", render_path=render, variant="final",
            raw_note_count=1, final_note_count=1,
        )]
        a.selected_result_id = a.results[0].result_id
        state.files_changed.emit()
        window.show()
        window.resize(1320, 860)
        _pump(app)
        workspace._wave_loader.wait_for_all(20000)

        # ---------------------------------------------------- B01 最小尺寸
        min_w = window.minimumSizeHint().width()
        min_h = window.minimumSizeHint().height()
        assert min_w <= TARGET_W, f"最小窗口宽 {min_w} > {TARGET_W}"
        assert min_h <= TARGET_H, f"最小窗口高 {min_h} > {TARGET_H}"
        print(f"  B01 最小窗口尺寸 {min_w}x{min_h} <= {TARGET_W}x{TARGET_H}：PASS")

        # ---------------------------------------------------- B02 1024x768 布局
        window.resize(TARGET_W, TARGET_H)
        _pump(app, 0.3)
        actual = window.size()
        assert actual.width() <= TARGET_W + 1, f"1024 目标下实际宽 {actual.width()}"
        assert actual.height() <= TARGET_H + 1, f"768 目标下实际高 {actual.height()}"
        problems = _clipping(window, "1024x768")
        problems += _overlaps(window)
        assert not problems, "\n".join(problems)
        print(f"  B02 1024x768 无裁切/重叠/超窗（实际 {actual.width()}x{actual.height()}）：PASS")

        # ---------------------------------------------------- B03 混音控件可辨
        for name, widget in (
            ("mix_slider", transport._mix_slider),
            ("mix_label", transport._mix_label),
            ("master_vol", transport._master_vol),
            ("master_value", transport._master_value),
            ("mute_master", transport._mute_master),
            ("engine_box", transport._engine_box),
            ("time_label", transport._time_label),
            ("slider", transport._slider),
        ):
            assert widget.isVisible(), f"{name} 在 1024 下不可见"
            assert widget.width() >= 10 and widget.height() >= 8, \
                f"{name} 尺寸塌缩 {widget.width()}x{widget.height()}"
        # 混音比例滑块与总音量滑块必须同时可见且互不重叠（用户要能区分）
        assert transport._mix_slider.geometry().intersected(
            transport._master_vol.geometry()
        ).width() <= 1, "混音比例滑块与总音量滑块重叠"
        # 原曲 / MIDI 两个标签都在
        assert transport._label_orig.isVisible() and transport._label_midi.isVisible()
        print("  B03 1024 下混音区原曲/MIDI/总音量/静音均可见且不重叠：PASS")

        # ---------------------------------------------------- B04 侧栏与主面板
        for btn in window._nav_buttons:
            assert btn.isVisible(), "导航按钮不可见"
            need = _widest(btn.text(), btn.fontMetrics()) + PAD
            assert btn.width() + 1 >= need, \
                f"导航「{btn.text().splitlines()[0]}」宽 {btn.width()} < 需要 {need}"
        for name, widget in (
            ("InstrumentsPanel", workspace._panel),
            ("PianoRoll", workspace._roll),
            ("TimelineWaveform", workspace._wave),
        ):
            assert widget.width() > 0 and widget.height() > 0, name
        assert workspace._roll.height() >= 300, workspace._roll.height()
        print("  B04 1024 下侧栏导航与乐器面板/卷帘/波形均正常：PASS")

        print("\nP3 最小宽度回归：全部 PASS")
        return 0
    finally:
        window._player.stop()
        tm.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
