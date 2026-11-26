"""P0 GUI 回归：音轨去重、缩放只读、结果绑定不串台、缓存入口。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p0_gui.py
"""

from __future__ import annotations

import os
import sys
import pathlib

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from midi_ai.app import build_application  # noqa: E402
from midi_ai.config import ensure_dirs, patch_runtime_env  # noqa: E402
from midi_ai.core.audio import AudioInfo  # noqa: E402
from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.separation import Stem  # noqa: E402
from midi_ai.core.tasks import Task, TaskManager, TaskState  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.state import AppState, TranscriptionResult  # noqa: E402


def _stems() -> list[Stem]:
    keys = ["drums", "bass", "other", "vocals"]
    return [
        Stem(key=key, name=key, path=pathlib.Path(f"C:/fake/{key}.wav"),
             duration=10.0, sample_rate=44100, channels=2)
        for key in keys
    ]


def _project(notes) -> MidiProject:
    return MidiProject(tracks=[MidiTrack(name="Piano", notes=list(notes))])


def _result(task_id: str, project: MidiProject, variant: str, raw_count: int, final_count: int):
    return TranscriptionResult(
        task_id=task_id,
        engine="transkun",
        source="original",
        project=project,
        midi_path=pathlib.Path(f"C:/fake/{task_id}_{variant}.mid"),
        render_path=pathlib.Path(f"C:/fake/{task_id}_{variant}.wav"),
        variant=variant,
        raw_note_count=raw_count,
        final_note_count=final_count,
        removed_count=max(0, raw_count - final_count),
    )


def main() -> int:
    ensure_dirs()
    patch_runtime_env()
    app = build_application([sys.argv[0]])
    state = AppState()
    tm = TaskManager(model_manager=default_model_manager())
    window = MainWindow(state, tm, default_model_manager())
    workspace = window._workspace
    panel = workspace._panel

    # ---------------------------------------------------------------- P0-5
    item = state.add_file(AudioInfo(
        path="C:/fake/song_a.wav", duration=10.0, sample_rate=44100, channels=2))
    item.stems = _stems()
    state.file_changed.emit(0)
    assert panel._source_box.count() == 5, panel._source_box.count()
    panel.set_stems(item.stems)
    panel.set_stems(item.stems)
    assert panel._source_box.count() == 5, f"重复 set_stems 导致 {panel._source_box.count()} 项"
    assert len(panel._stem_rows) == 4
    print("  P0-5 音轨列表不重复：PASS")

    # ---------------------------------------------------------------- P0-4 / P0-6
    # 原曲导入后即可通过顶部播放键试听，不依赖 MIDI 结果
    assert workspace._transport._btn_play.isEnabled()
    # 顶部只保留 播放 / 停止 / 循环 三个核心键，「回到开头」与停止重复已移除
    assert workspace._transport._btn_stop is not None
    assert workspace._transport._btn_loop is not None
    assert not hasattr(workspace._transport, "_btn_home")
    assert not hasattr(workspace._transport, "homeRequested")
    assert not hasattr(workspace, "_on_home_requested")
    assert panel._stem_rows["drums"]["check"].isChecked() is False
    panel._stem_rows["drums"]["check"].setChecked(True)
    panel._stem_rows["bass"]["check"].setChecked(True)
    assert item.selected_stems == ["bass", "drums"], item.selected_stems
    captured: list = []
    workspace.playAudioRequested.connect(lambda sources, idx: captured.append(sources))
    workspace._play_stems(0)
    assert len(captured) == 1, captured
    assert len(captured[0]) == 2, captured[0]
    assert {s.role for s in captured[0]} == {"stem"}
    workspace._play(0, "original")
    assert [s.role for s in captured[-1]] == ["original"], captured[-1]
    # 钢琴能力边界提示
    assert "钢琴" in panel._stem_note.text(), panel._stem_note.text()
    print("  P0-4 原曲/音轨独立与多选播放：PASS")
    print("  P0-6 钢琴能力边界提示：PASS")

    from midi_ai.gui.player import AudioPlayer, AudioSource  # noqa: PLC0415

    player = AudioPlayer()
    player.set_sources([
        AudioSource("C:/fake/a.wav", "original"),
        AudioSource("C:/fake/b.wav", "stem"),
        AudioSource("C:/fake/c.wav", "stem"),
    ])
    assert player.has_media
    assert [s.role for s in player.sources] == ["original", "stem", "stem"]
    player.set_stem_volume(0.5)
    assert player.role_volume("stem") == 0.5
    assert player.role_volume("original") == 0.8
    print("  P0-4 统一播放控制器多源同步：PASS")

    # ---------------------------------------------------------------- P0-8 / P0-2
    raw_project = _project([MidiNote(0, 1, 60), MidiNote(1, 2, 62), MidiNote(2, 3, 64)])
    final_project = _project([MidiNote(0, 1, 60), MidiNote(1, 2, 62)])
    raw = _result("t0001", raw_project, "raw", 3, 2)
    final = _result("t0001", final_project, "final", 3, 2)
    item.results = [raw, final]
    item.selected_result_id = final.result_id
    workspace._apply_result(item, final)
    assert workspace._roll._canvas._project is final_project
    label_text = getattr(workspace._roll_label, "full_text", None)
    assert "后处理" in (label_text() if label_text else workspace._roll_label.text()), \
        workspace._roll_label.text()
    info_text = getattr(workspace._result_info, "full_text", None)
    info = info_text() if info_text else workspace._result_info.text()
    assert "音符" in info and "2" in info, info

    workspace._roll.set_zoom(5.0)
    assert workspace._roll._canvas.zoom() == 5.0
    assert final_project.note_count == 2, "缩放不得修改 MIDI 数据"
    assert workspace._roll._scroll_bar.isEnabled()
    workspace._roll.set_scroll(0.5)
    assert workspace._roll._canvas.scroll() == 0.5
    print("  P0-2 缩放/滚动只读：PASS")

    # 「叠加原始输出」已按需求移除：控件与相关状态都不应再存在，
    # 而 MIDI 预览本身（工程 / 缩放 / 滚动）必须完好保留。
    assert not hasattr(workspace._roll, "_overlay_box"), "叠加复选框未清理干净"
    canvas = workspace._roll._canvas
    assert not hasattr(canvas, "_overlay") and not hasattr(canvas, "_overlay_visible")
    assert workspace._roll._follow_box.isEnabled(), "「跟随播放」应保留"
    assert workspace._roll._project() if hasattr(workspace._roll, "_project") else True
    assert canvas._project is final_project, "MIDI 预览不应受叠加移除影响"
    print("  P0-10 叠加复选框已移除且 MIDI 预览完好：PASS")

    # ---------------------------------------------------------------- P0-8
    item_b = state.add_file(AudioInfo(
        path="C:/fake/song_b.wav", duration=10.0, sample_rate=44100, channels=2))
    project_b = _project([MidiNote(0, 1, 72)])
    task_b = Task(id="t0002", kind="transcribe", label="B")
    task_b.state = TaskState.DONE
    task_b.result = {
        "project": project_b,
        "raw_project": project_b,
        "midi": "C:/fake/b.mid",
        "wav": "C:/fake/b.wav",
        "raw_midi": "C:/fake/b_raw.mid",
        "raw_wav": "C:/fake/b_raw.wav",
        "engine": "transkun",
        "source": "original",
        "task_id": "t0002",
        "raw_note_count": 1,
        "final_note_count": 1,
        "removed_count": 0,
    }
    tm._tasks["t0002"] = task_b
    tm._order.append("t0002")
    workspace._task_index["t0002"] = 1
    workspace._on_task_finished("t0002")

    assert item.selected_result_id == final.result_id, "新任务完成覆盖了正在试听的结果"
    assert workspace._roll._canvas._project is final_project, "预览被新任务切换"
    assert len(item_b.results) == 2, item_b.results
    assert item_b.selected_result_id.endswith(":final")
    print("  P0-8 任务完成不覆盖正在试听的结果：PASS")

    # ---------------------------------------------------------------- P0-7
    assert window._tasks_page._cache_total is not None
    assert window._tasks_page._cache_clean is not None
    assert window._tasks_page._cache_rows
    print("  P0-7 缓存统计/清理入口：PASS")

    # ---------------------------------------------------------------- P0-16
    # 任务状态写入左侧状态行（回归 set_status 参数不匹配导致的 TypeError）
    workspace._panel.set_status("转写中", "muted")
    assert workspace._panel._status.text() == "转写中"
    assert workspace._panel._status.objectName() == "muted"
    workspace._panel.set_status("转写失败", "danger")
    assert workspace._panel._status.objectName() == "danger"
    task_run = Task(id="t0003", kind="transcribe", label="run")
    task_run.state = TaskState.RUNNING
    task_run.progress = 0.42
    task_run.stage = "转写中 2/5 段"
    tm._tasks["t0003"] = task_run
    tm._order.append("t0003")
    workspace._task_index["t0003"] = 0
    workspace._on_task_updated("t0003")
    assert workspace._panel._status.text().startswith("转写中 2/5 段"), workspace._panel._status.text()
    task_fail = Task(id="t0004", kind="transcribe", label="fail")
    task_fail.state = TaskState.FAILED
    task_fail.error = "模型加载失败"
    tm._tasks["t0004"] = task_fail
    tm._order.append("t0004")
    workspace._task_index["t0004"] = 0
    workspace._on_task_updated("t0004")
    assert workspace._panel._status.text() == "模型加载失败", workspace._panel._status.text()
    assert workspace._panel._status.objectName() == "danger"
    print("  P0-16 任务状态写入左侧状态行：PASS")

    from PySide6.QtCore import QThreadPool  # noqa: PLC0415

    QThreadPool.globalInstance().waitForDone(2000)
    tm.shutdown()
    print("P0 GUI 回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
