"""P2 数据归属回归：E01–E07。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p2_binding.py

覆盖点（全部是「结果串用」类 bug 的回归）：
- 歌曲 1 有 MIDI，切到没有 MIDI 的歌曲 2：预览必须清空并显示「暂无 MIDI 数据」。
- 歌曲 2 转写完成后只显示歌曲 2 自己的 MIDI。
- 在两首歌之间反复切换，任何一次都不允许显示另一首的音符。
- 后台任务完成（非当前歌曲）不得把别的歌的音符画到当前卷帘。
- 播放分离音轨时主波形 / 顶部提示 / 左侧选中态三者一致。
- 切歌后上一首的播放状态不得残留，也不得篡改其它歌已保存的结果。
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
sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtCore import QThreadPool  # noqa: E402

from midi_ai.app import build_application  # noqa: E402
from midi_ai.config import ensure_dirs, patch_runtime_env  # noqa: E402
from midi_ai.core.audio import AudioInfo  # noqa: E402
from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.separation import Stem  # noqa: E402
from midi_ai.core.tasks import Task, TaskManager, TaskState  # noqa: E402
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

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p2_bind_"))
    try:
        # 歌曲 1：20s，带 4 条分离音轨 + 一条 MIDI 结果
        a = state.add_file(AudioInfo(path=str(tmp / "a.wav"), duration=20.0,
                                    sample_rate=44100, channels=2))
        shutil.copy(SAMPLE, tmp / "a.wav")
        a.stems = []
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

        # 歌曲 2：10s，先什么都没有
        b = state.add_file(AudioInfo(path=str(tmp / "b.wav"), duration=10.0,
                                    sample_rate=44100, channels=2))
        shutil.copy(SAMPLE, tmp / "b.wav")

        window.show()
        window.resize(1320, 860)
        _pump(app, 0.1)

        # ------------------------------------------------ E01 无 MIDI 必须清空
        workspace._set_active(0, force=True)
        _pump(app)
        assert canvas._project is project_a, "歌曲 1 未显示自己的 MIDI"
        assert "a.wav" in workspace._roll_label.full_text(), \
            workspace._roll_label.full_text()

        workspace._set_active(1, force=True)
        _pump(app)
        assert canvas._project is None, "切到没有 MIDI 的歌曲 2 后仍在显示歌曲 1 的音符"
        assert "暂无 MIDI 数据" in workspace._roll_label.full_text(), \
            workspace._roll_label.full_text()
        assert workspace._roll_total == 0.0, workspace._roll_total
        assert workspace._track_paths == {}, workspace._track_paths
        assert panel._result is None, "切到没有 MIDI 的歌曲后仍残留上一首的结果"
        assert not hasattr(panel, "_track_rows"), "左侧面板仍保留已删除的 MIDI 乐器行"
        # 无结果时唯一的 BPM 控件必须禁用（显示「—」），不能沿用上一首的数值
        assert not workspace._bpm.spin_box().isEnabled(), "BPM 未禁用"
        print("  E01 无 MIDI 歌曲切过去后预览清空并提示「暂无 MIDI 数据」：PASS")

        # ------------------------------------------------ E02 歌曲 2 自己的 MIDI
        project_b = _project([MidiNote(0.0, 0.25, 72), MidiNote(0.25, 0.5, 74),
                              MidiNote(0.5, 0.75, 76)], tempo=96.0)
        result_b = _result(tmp, "b", project_b)
        b.results = [result_b]
        b.selected_result_id = result_b.result_id
        state.file_changed.emit(1)
        _pump(app)
        assert canvas._project is project_b, "歌曲 2 转写完成后没有显示自己的 MIDI"
        assert "b.wav" in workspace._roll_label.full_text(), \
            workspace._roll_label.full_text()
        assert abs(canvas.bpm() - 96.0) < 1e-6, canvas.bpm()
        print("  E02 歌曲 2 完成后显示歌曲 2 的 MIDI 与工程 BPM：PASS")

        # ------------------------------------------------ E03 反复切换不串用
        for round_index in range(3):
            workspace._set_active(0, force=True)
            _pump(app)
            assert canvas._project is project_a, f"第 {round_index} 轮切回歌曲 1 串台"
            assert len(a.results) == 1, a.results
            workspace._set_active(1, force=True)
            _pump(app)
            assert canvas._project is project_b, f"第 {round_index} 轮切到歌曲 2 串台"
            assert len(b.results) == 1, b.results
        # 结果集合本身不能被切换动作改写
        assert a.selected_result_id == result_a.result_id
        assert b.selected_result_id == result_b.result_id
        print("  E03 两歌反复切换 3 轮，结果与选中项互不影响：PASS")

        # ------------------------------------------------ E04 后台任务不串台
        # 停留在歌曲 1，让「歌曲 2」的任务在后台完成
        workspace._set_active(0, force=True)
        _pump(app)
        project_b2 = _project([MidiNote(0.0, 1.0, 50)], tempo=140.0)
        task_b2 = Task(id="tbind2", kind="transcribe", label="B2")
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
            "task_id": "tbind2",
            "raw_note_count": 1,
            "final_note_count": 1,
            "removed_count": 0,
        }
        tm._tasks["tbind2"] = task_b2
        tm._order.append("tbind2")
        workspace._task_index["tbind2"] = 1
        workspace._on_task_finished("tbind2")
        _pump(app)
        assert canvas._project is project_a, "后台任务把别的歌的音符画到了当前卷帘"
        assert len(b.results) == 3, b.results
        print("  E04 后台任务完成只写所属歌曲，不抢当前预览：PASS")

        # ------------------------------------------------ E05 播放目标三处一致
        workspace._set_active(0, force=True)
        _pump(app)
        workspace._play_stem(0, "bass")
        _pump(app, 0.1)
        label = workspace._wave_target_label.full_text()
        # 分轨试听：主波形保持「波形：原曲」，左侧选中态仍高亮贝斯
        assert label == "波形：原曲", label
        assert panel.active_stem() == "bass", panel.active_stem()
        holder = panel._stem_rows["bass"]["holder"]
        assert holder.objectName() == "trackRowActive", holder.objectName()
        spec, parts = workspace._wave_spec(0)
        assert spec[0] == "original", spec
        assert str(parts[0][0]) == str(tmp / "a.wav"), parts
        print("  E05 播放贝斯：主波形保持原曲、左侧选中态高亮贝斯：PASS")

        # ------------------------------------------------ E06 切歌清播放态
        assert a.play_mode == "stem" and a.active_stem == "bass"
        workspace._set_active(1, force=True)
        _pump(app)
        assert workspace._play_mode == "none", workspace._play_mode
        assert workspace._playing_sources == [], workspace._playing_sources
        assert a.play_mode == "none" and a.active_stem == "", (a.play_mode, a.active_stem)
        assert panel.active_stem() == "", panel.active_stem()
        assert b.play_mode == "none"
        print("  E06 切歌后上一首的播放状态被清除，不残留：PASS")

        # ------------------------------------------------ E07 导出/试听绑定当前歌
        # 选中项按各歌自己的 selected_result_id 解析，互不影响
        assert workspace._selected_result(1) is result_b, workspace._selected_result(1)
        assert workspace._selected_result(0) is a.results[0]
        workspace._play(1, "midi")
        _pump(app, 0.1)
        assert workspace._playing_index == 1
        roles = [s.role for s in workspace._playing_sources]
        assert roles and all(r == "midi" for r in roles), roles
        assert all(str(s.path).startswith(str(tmp)) for s in workspace._playing_sources)
        print("  E07 试听 / 结果选择绑定当前歌曲：PASS")
    finally:
        window._player.stop()
        QThreadPool.globalInstance().waitForDone(5000)
        tm.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)

    print("P2 数据归属回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
