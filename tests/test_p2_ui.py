"""P2 界面与控件回归：A01 窗口缩放 / A02 长文件名 / A03 多歌切换 / D04 总音量。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p2_ui.py

覆盖点：
- 窗口从最小尺寸到宽屏，按钮与标签都不被裁切、不重叠（A01）。
- 超长文件名右端省略（ElideRight），并带完整 tooltip（A02）。
- 两首歌导入后切换立即生效，界面立刻切到目标歌曲，不等待后台加载（A03）。
- 「总音量」语义明确且真实作用于输出增益（D04）。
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

from PySide6.QtCore import QThreadPool, QSize  # noqa: E402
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
LONG_NAME = "Bach, JS - Minuet in G (Piano Performance by elduendesuarez) 超长文件名测试版本 02.wav"
PAD = 28


def _pump(app, seconds: float = 0.15) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def _widest(text: str, metrics) -> int:
    """多行文字按最长的一行计算宽度（导航按钮就是两行）。"""
    return max((metrics.horizontalAdvance(line) for line in text.splitlines() or [text]),
               default=0)


def _overlaps(window) -> list[str]:
    """同一行里的交互控件不能互相压住（不重叠、不遮挡）。"""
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


def _check_clipping(window, label: str) -> list[str]:
    """按钮文字必须留出内边距，标签不能被裁到看不清。"""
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
            # 允许省略号标签（有 tooltip 兜底）例外，其余必须放得下
            problems.append(f"{label}: 标签「{lab.text()[:18]}」宽 {lab.width()} < 需要 {need}")
    return problems


def main() -> int:
    ensure_dirs()
    patch_runtime_env()
    app = build_application([sys.argv[0]])
    state = AppState()
    tm = TaskManager(model_manager=default_model_manager())
    window = MainWindow(state, tm, default_model_manager())
    workspace = window._workspace
    panel = workspace._panel

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p2_ui_"))
    try:
        long_path = tmp / LONG_NAME
        shutil.copy(SAMPLE, long_path)
        short_path = tmp / "b.wav"
        shutil.copy(SAMPLE, short_path)

        a = state.add_file(AudioInfo(path=str(long_path), duration=20.0,
                                     sample_rate=44100, channels=2))
        b = state.add_file(AudioInfo(path=str(short_path), duration=18.0,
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
            task_id="t9200", engine="transkun", source="original", project=project,
            midi_path=tmp / "a.mid", render_path=render, variant="final",
            raw_note_count=1, final_note_count=1,
        )]
        a.selected_result_id = a.results[0].result_id
        state.files_changed.emit()
        window.show()
        window.resize(1320, 860)
        _pump(app)
        workspace._wave_loader.wait_for_all(20000)

        # ---------------------------------------------------- A01 缩放
        problems: list[str] = []
        for w, h in ((1100, 680), (1320, 860), (1600, 1000)):
            window.resize(w, h)
            _pump(app)
            problems += _check_clipping(window, f"{w}x{h}")
            problems += _overlaps(window)
        assert not problems, "\n".join(problems)
        min_w = window.minimumSizeHint().width()
        assert min_w <= 1280, f"最小窗口宽 {min_w} 超出 1280 屏可用宽度"
        # 关键控件都有实际尺寸，没有塌成 0
        for name, widget in (
            ("TransportBar", workspace._transport),
            ("PianoRoll", workspace._roll),
            ("InstrumentsPanel", panel),
            ("TimelineWaveform", workspace._wave),
        ):
            assert widget.width() > 0 and widget.height() > 0, name
        assert workspace._roll.height() >= 320, workspace._roll.height()
        print(f"  A01 1100/1320/1600 三档缩放无裁切（最小宽 {min_w}）：PASS")

        # ---------------------------------------------------- A02 长文件名
        workspace._set_active(0, force=True)
        _pump(app)
        label = workspace._file_name
        assert label.full_text() == LONG_NAME, label.full_text()
        assert label.toolTip() == LONG_NAME, "长文件名缺少完整 tooltip"
        # 统一右端省略：不再用跑马灯（跑马灯从左端丢字符，会出现「ay I Still...」
        # 这种半截字符）。
        assert not label.marquee(), "文件名不应使用跑马灯"
        assert not label._timer.isActive(), "文件名不应启动滚动定时器"
        shown = label.text()
        assert shown == LONG_NAME or shown.endswith("…"), shown
        # 行内文件列表同样右端省略 + 完整 tooltip
        row_label = panel._file_rows and panel._file_rows.get(0)
        assert row_label is not None
        stem_name = pathlib.Path(LONG_NAME).stem
        name_widgets = [
            w for w in panel._file_list.findChildren(QLabel)
            if getattr(w, "full_text", None) and stem_name in w.full_text()
        ]
        assert name_widgets, "文件列表未显示完整文件名"
        assert name_widgets[0].toolTip(), "文件列表文件名缺少 tooltip"
        assert not name_widgets[0].marquee(), "文件列表不应使用跑马灯"
        print("  A02 长文件名右端省略 + tooltip 可查看全名：PASS")

        # ---------------------------------------------------- A03 两首歌快速切换
        started = time.monotonic()
        workspace._set_active(1, force=True)
        switch_ms = (time.monotonic() - started) * 1000
        assert workspace._active_index == 1
        assert workspace._file_name.full_text() == "b.wav"
        assert switch_ms < 300, f"切歌耗时 {switch_ms:.0f}ms，主线程被阻塞"
        # 歌曲 2 没有音轨：不能继承歌曲 1 的分离结果与状态
        assert panel._stem_rows == {}, list(panel._stem_rows)
        assert b.separation_state == "idle", b.separation_state
        assert panel._btn_separate.text() == "分离音轨", panel._btn_separate.text()
        assert panel._btn_separate.isEnabled()
        # 切回歌曲 1：音轨与 MIDI 结果都还在
        started = time.monotonic()
        workspace._set_active(0, force=True)
        back_ms = (time.monotonic() - started) * 1000
        assert len(panel._stem_rows) == 4, len(panel._stem_rows)
        assert panel._btn_separate.text() == "重新分离", panel._btn_separate.text()
        assert back_ms < 300, f"切回耗时 {back_ms:.0f}ms"
        print(f"  A03 两歌切换 {switch_ms:.0f}ms / {back_ms:.0f}ms，状态不串台：PASS")

        # ---------------------------------------------------- D04 总音量
        transport = workspace._transport
        assert transport._label_master.text() == "总音量 MASTER", transport._label_master.text()
        assert transport._label_master.toolTip(), "总音量缺少悬停说明"
        assert transport._master_vol.toolTip(), "总音量滑块缺少悬停说明"
        workspace._play(0, "original")
        _pump(app, 0.3)
        window._player.set_master_volume(1.0)
        _pump(app, 0.1)
        full = [o.volume() for o in window._player._outputs]
        assert full and full[0] > 0.5, full
        transport._master_vol.setValue(0)
        _pump(app, 0.1)
        muted = [o.volume() for o in window._player._outputs]
        assert all(v < 1e-6 for v in muted), muted
        assert transport._master_value.text() == "0%", transport._master_value.text()
        assert abs(window._player.master_volume()) < 1e-6
        transport._master_vol.setValue(100)
        _pump(app, 0.1)
        assert window._player.master_volume() == 1.0
        assert transport._master_value.text() == "100%"
        print("  D04 总音量含义明确且真实作用于输出：PASS")
    finally:
        window._player.stop()
        QThreadPool.globalInstance().waitForDone(5000)
        tm.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)

    print("P2 界面回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
