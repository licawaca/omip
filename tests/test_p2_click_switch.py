"""P2 真实点击切换回归 + 重复控件审计（C01–C06）。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p2_click_switch.py

为什么需要这个文件：
    ``test_p2_binding.py`` 的 E01–E07 全部直接调用 ``workspace._set_active(...)``，
    从不真的去点文件行。信号链一旦断（例如 ``fileSelected`` 没连上、行的
    ``mousePressEvent`` 被别的控件吃掉），E01–E07 依然全绿，但用户点下去
    什么都不会发生 —— 界面停留在上一首歌的 MIDI 上，正是「测试全绿但实际
    仍串用」的成因。本文件只走真实点击路径。

覆盖点：
- C01 点击真实文件行：A(有 MIDI) → B(无 MIDI)，卷帘 / 结果框 / 轨道列表 /
  统计 / 工程 BPM 必须一起清空，并显示「暂无 MIDI 数据」。
- C02 A、B 之间真实点击连续往返 10 次：不串用、不残留、不丢失。
- C03 B 在后台拿到结果后，当前 A 的界面不被覆盖；点回 B 才显示 B 的结果。
- C04 点击文件名（ElidedLabel）与点击行空白处等效，事件链不断。
- C05 重复控件审计：全工作台只有一个分离操作入口、没有「分离全部音轨」、
  顶部没有原曲 / MIDI 独立音量滑块、没有顶部「设置」入口；
  「其他（含钢琴）」已改名为「其他」，钢琴说明保留。
- C06 布局：钢琴卷帘可见且高度足够、不被遮挡；文件工具栏只剩
  「导入音频」+ 提示。
"""

from __future__ import annotations

import os
import pathlib
import shutil
import sys
import tempfile

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
# 默认从源码树导入；设 MIDI_AI_DIST_TEST=1 时跳过，用于直接验证打包产物
# （把 dist 的 _internal 放进 PYTHONPATH，导入到的就是随包代码）。
if os.environ.get("MIDI_AI_DIST_TEST") != "1":
    sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtCore import QThreadPool, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QPushButton, QSlider  # noqa: E402

from midi_ai.app import build_application  # noqa: E402
from midi_ai.config import ensure_dirs, patch_runtime_env  # noqa: E402
from midi_ai.core.audio import AudioInfo  # noqa: E402
from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.separation import PIANO_STEM_NOTE, STEM_DISPLAY, Stem  # noqa: E402
from midi_ai.core.tasks import TaskManager  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.state import AppState, TranscriptionResult  # noqa: E402

SAMPLE = ROOT / "_research" / "test_so_sick_like.wav"


def _pump(app, seconds: float = 0.05) -> None:
    import time

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()


def _project(notes: list[MidiNote], tempo: float = 120.0) -> MidiProject:
    return MidiProject(tracks=[MidiTrack(name="Piano", notes=notes)], tempo=tempo)


def _result(tmp: pathlib.Path, tag: str, project: MidiProject) -> TranscriptionResult:
    render = tmp / f"{tag}_render.wav"
    shutil.copy(SAMPLE, render)
    return TranscriptionResult(
        task_id=f"t{tag}",
        engine="transkun",
        source="original",
        project=project,
        midi_path=tmp / f"{tag}.mid",
        render_path=render,
        variant="final",
        raw_note_count=project.note_count,
        final_note_count=project.note_count,
    )


def _row_widget(panel, index: int):
    """真实文件行控件（用户点击的那个 QWidget）。"""
    item = panel._file_list_layout.itemAt(index)
    assert item is not None, f"文件行 {index} 不存在"
    widget = item.widget()
    assert widget is not None, f"文件行 {index} 没有控件"
    return widget


def _click_row(panel, index: int) -> None:
    QTest.mouseClick(_row_widget(panel, index), Qt.MouseButton.LeftButton)


def _click_row_label(panel, index: int) -> None:
    """点击行内的文件名标签（ElidedLabel）：事件应冒泡到行。"""
    from midi_ai.gui.widgets.elided_label import ElidedLabel

    row = _row_widget(panel, index)
    label = row.findChild(ElidedLabel)
    assert label is not None, f"文件行 {index} 没有文件名标签"
    QTest.mouseClick(label, Qt.MouseButton.LeftButton)


def _assert_preview(workspace, panel, canvas, expect_project, expect_name: str) -> None:
    if expect_project is None:
        assert canvas._project is None, "卷帘仍显示着别的歌的 MIDI 音符"
        assert "暂无 MIDI 数据" in workspace._roll_label.full_text(), \
            workspace._roll_label.full_text()
        assert workspace._roll_total == 0.0, workspace._roll_total
        assert workspace._track_paths == {}, workspace._track_paths
        assert not hasattr(panel, "_track_rows"), "左侧面板仍保留已删除的 MIDI 乐器行"
        assert panel._result is None, panel._result
        assert not workspace._bpm.spin_box().isEnabled(), "BPM 未禁用"
        box_texts = [workspace._result_box.itemText(i)
                     for i in range(workspace._result_box.count())]
        assert box_texts == ["（暂无 MIDI 结果）"], box_texts
        assert workspace._result_info.full_text() == "", workspace._result_info.full_text()
    else:
        assert canvas._project is expect_project, "卷帘没有显示本歌自己的 MIDI"
        assert expect_name in workspace._roll_label.full_text(), \
            workspace._roll_label.full_text()
        assert panel._result is not None, "乐器面板没有绑定本歌的结果"
        assert len(panel._result.project.tracks) > 0, "本歌结果没有音轨"
        assert workspace._bpm.spin_box().isEnabled(), "BPM 未启用"
        assert workspace._result_info.full_text() != "", "音符统计为空"


def main() -> int:
    ensure_dirs()
    patch_runtime_env()
    app = build_application([sys.argv[0]])
    state = AppState()
    tm = TaskManager(model_manager=default_model_manager())
    window = MainWindow(state, tm, default_model_manager())
    workspace = window._workspace
    panel = workspace._panel
    canvas = workspace._roll._canvas

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p2_click_"))
    try:
        # 歌曲 A：20s + 4 条分离音轨 + 一条 MIDI 结果
        a = state.add_file(AudioInfo(path=str(tmp / "a.wav"), duration=20.0,
                                    sample_rate=44100, channels=2))
        shutil.copy(SAMPLE, tmp / "a.wav")
        for key in ("drums", "bass", "other", "vocals"):
            p = tmp / f"a_{key}.wav"
            shutil.copy(SAMPLE, p)
            a.stems.append(Stem(key=key, name=key, path=p, duration=20.0,
                                sample_rate=44100, channels=2))
        project_a = _project([MidiNote(0.0, 0.5, 60), MidiNote(1.0, 1.5, 64)],
                             tempo=120.0)
        result_a = _result(tmp, "a", project_a)
        a.results = [result_a]
        a.selected_result_id = result_a.result_id
        a.separation_state = "done"

        # 歌曲 B：10s，先什么都没有
        b = state.add_file(AudioInfo(path=str(tmp / "b.wav"), duration=10.0,
                                    sample_rate=44100, channels=2))
        shutil.copy(SAMPLE, tmp / "b.wav")

        window.show()
        window.resize(1320, 860)
        _pump(app, 0.15)

        # ------------------------------------------------ C01 真实点击切换
        _click_row(panel, 0)
        _pump(app)
        assert workspace._active_index == 0, workspace._active_index
        _assert_preview(workspace, panel, canvas, project_a, "a.wav")
        print("  C01a 点击 A 行 → 显示 A 的 MIDI：PASS")

        _click_row(panel, 1)
        _pump(app)
        assert workspace._active_index == 1, workspace._active_index
        _assert_preview(workspace, panel, canvas, None, "")
        print("  C01b 点击 B 行 → A 的 MIDI 全部清空、显示「暂无 MIDI 数据」：PASS")

        # ------------------------------------------------ C02 连续 10 次往返
        for round_index in range(10):
            _click_row(panel, 0)
            _pump(app)
            _assert_preview(workspace, panel, canvas, project_a, "a.wav")
            assert len(a.results) == 1, a.results
            _click_row(panel, 1)
            _pump(app)
            _assert_preview(workspace, panel, canvas, None, "")
        print("  C02 真实点击 A/B 连续往返 10 次，不串用 / 不残留 / 不丢失：PASS")

        # ------------------------------------------------ C03 后台结果不覆盖当前界面
        project_b = _project([MidiNote(0.0, 0.25, 72), MidiNote(0.25, 0.5, 74),
                              MidiNote(0.5, 0.75, 76)], tempo=96.0)
        result_b = _result(tmp, "b", project_b)
        b.results = [result_b]
        b.selected_result_id = result_b.result_id
        state.file_changed.emit(1)   # B 在后台拿到结果，当前仍停在 B（无结果态）
        _pump(app)
        _assert_preview(workspace, panel, canvas, project_b, "b.wav")

        _click_row(panel, 0)
        _pump(app)
        _assert_preview(workspace, panel, canvas, project_a, "a.wav")

        # 模拟 B 的转写任务在后台完成（此时当前活动歌曲是 A）
        from midi_ai.core.tasks import Task, TaskState

        project_b2 = _project([MidiNote(0.0, 1.0, 50)], tempo=140.0)
        task_b2 = Task(id="tclick_b2", kind="transcribe", label="B2")
        task_b2.state = TaskState.DONE
        task_b2.result = {
            "project": project_b2,
            "raw_project": project_b2,
            "midi": str(tmp / "b2.mid"),
            "wav": str(tmp / "b2.wav"),
            "raw_midi": str(tmp / "b2_raw.mid"),
            "raw_wav": str(tmp / "b2_raw.wav"),
            "engine": "transkun",
            "source": "original",
            "task_id": "tclick_b2",
            "raw_note_count": 1,
            "final_note_count": 1,
            "removed_count": 0,
        }
        tm._tasks["tclick_b2"] = task_b2
        tm._order.append("tclick_b2")
        workspace._task_index["tclick_b2"] = 1
        workspace._on_task_finished("tclick_b2")
        _pump(app)
        _assert_preview(workspace, panel, canvas, project_a, "a.wav")
        assert len(b.results) == 3, b.results
        print("  C03 B 后台完成只写 B 的存储，不覆盖当前 A 的界面：PASS")

        # ------------------------------------------------ C04 点击文件名标签等效
        _click_row_label(panel, 1)
        _pump(app)
        assert workspace._active_index == 1, workspace._active_index
        _assert_preview(workspace, panel, canvas, project_b, "b.wav")
        _click_row_label(panel, 0)
        _pump(app)
        assert workspace._active_index == 0, workspace._active_index
        _assert_preview(workspace, panel, canvas, project_a, "a.wav")
        print("  C04 点击文件名标签与点击行等效，事件链不断：PASS")

        # ------------------------------------------------ C05 重复控件审计
        all_buttons = workspace.findChildren(QPushButton)
        texts = [btn.text() for btn in all_buttons]
        assert not any("分离全部音轨" in t for t in texts), \
            f"仍存在重复的「分离全部音轨」按钮：{texts}"

        sep_entries = [t for t in texts
                       if t in ("分离音轨", "重新分离", "分离中…")]
        assert len(sep_entries) == 1, f"分离操作入口必须唯一，实际：{sep_entries}"
        assert panel._btn_separate.text() in ("分离音轨", "重新分离", "分离中…")
        # 折叠开关不是操作入口，文案必须是 ▸/▾ 开头
        assert panel._btn_stems.text().startswith(("▸", "▾")), panel._btn_stems.text()

        assert not any("设置" in t for t in texts), f"工作台内仍有设置入口：{texts}"
        transport_buttons = workspace._transport.findChildren(QPushButton)
        assert not any("设置" in t for t in (btn.text() for btn in transport_buttons)), \
            "顶部控制栏仍有设置入口"

        from midi_ai.gui.widgets.seek_slider import SeekSlider

        # SeekSlider 是进度条（QSlider 子类），不算音量 / 混音滑块
        sliders = [s for s in workspace._transport.findChildren(QSlider)
                   if not isinstance(s, SeekSlider)]
        assert len(sliders) == 2, \
            f"顶部只能有「ORIG<->MIDI 混音」+「总音量」两条滑块，实际 {len(sliders)}"
        assert workspace._transport._mix_slider in sliders
        assert workspace._transport._master_vol in sliders
        assert workspace._transport._mix_slider.maximum() == 1000
        assert workspace._transport._master_vol.maximum() == 100
        assert not hasattr(workspace._transport, "_orig_vol")
        assert not hasattr(workspace._transport, "_midi_vol")

        assert STEM_DISPLAY["other"] == "其他", STEM_DISPLAY
        assert "含钢琴" not in "".join(STEM_DISPLAY.values()), STEM_DISPLAY
        assert "不单独拆钢琴" in PIANO_STEM_NOTE and "其他" in PIANO_STEM_NOTE, PIANO_STEM_NOTE

        # 每行的单独转写按钮已删除（统一走顶部「选择来源 → 开始转写」）
        for key, row in panel._stem_rows.items():
            assert "transcribe" not in row, f"音轨 {key} 仍有单独转写按钮"
        # BPM 只保留一个控件
        assert not hasattr(workspace, "_bpm_orig"), "原曲 BPM 控件应已删除"
        assert not hasattr(workspace, "_bpm_project"), "工程 BPM 控件应已删除"
        assert hasattr(workspace, "_bpm"), "缺少唯一的 BPM 控件"
        print("  C05 重复控件审计：分离入口唯一 / 无顶部设置 / 只有混音+总音量滑块 / "
              "无单独转写按钮 / 单一 BPM：PASS")

        # ------------------------------------------------ C06 布局
        assert workspace._roll.isVisible(), "钢琴卷帘不可见"
        assert workspace._roll.height() >= 320, workspace._roll.height()
        # 卷帘容器链：_roll → roll_wrap → right_split → right
        roll_wrap = workspace._roll.parent()
        right_split = roll_wrap.parent()
        right = right_split.parent()
        assert roll_wrap.geometry().height() > 0
        assert roll_wrap.geometry().bottom() <= right.geometry().bottom() + 1, \
            (roll_wrap.geometry(), right.geometry())
        assert right_split.sizes()[1] > 0, right_split.sizes()
        # 文件工具栏：只剩导入按钮 + 提示（没有第二个分离入口）
        from PySide6.QtWidgets import QHBoxLayout

        import_btn = workspace._btn_import
        left = import_btn.parent()
        bar = None
        for layout in left.findChildren(QHBoxLayout):
            if layout.indexOf(import_btn) != -1:
                bar = layout
                break
        assert bar is not None, "找不到文件工具栏布局"
        bar_texts = []
        bar_widgets = []
        for i in range(bar.count()):
            widget = bar.itemAt(i).widget()
            if widget is None:
                continue
            bar_widgets.append(type(widget).__name__)
            if isinstance(widget, QPushButton):
                bar_texts.append(widget.text())
        # 已有音频时按钮变「重新导入」（一次只处理一个文件）
        assert bar_texts == ["重新导入"], bar_texts
        assert import_btn.text() == "重新导入", import_btn.text()
        assert "ElidedLabel" in bar_widgets, bar_widgets
        print("  C06 布局：卷帘可见且足够高、文件栏只剩「重新导入」：PASS")
    finally:
        window._player.stop()
        QThreadPool.globalInstance().waitForDone(5000)
        tm.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)

    print("P2 真实点击切换 + 重复控件审计：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
