"""P2 任务保护正向路径回归：G01–G05。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p2_guard.py

与 test_p2_tasks.py 互补：那边覆盖的是「取消 / 被拒绝」分支（offscreen 下
确认框恒返回 False），这里通过 ``set_confirm_hook`` 注入「用户点了确认」，
把「重新分离 / 重新转写」的正向路径也跑一遍。

覆盖点：
- G01 已分离歌曲再点分离：取消 → 不建任务；确认 → 才建新任务。
- G02 歌曲 1 正在分离时对歌曲 2 点分离：不建第二个任务，提示里点出正在跑的歌。
- G03 已转写歌曲再点转写：取消 → 不建任务；确认 → 才建新任务。
- G04 连续快速点击只产生一个任务，按钮点击后立即禁用。
- G05 取消任务后按钮恢复可用，可以再次提交。
"""

from __future__ import annotations

import os
import pathlib
import shutil
import sys
import tempfile
import threading
import time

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
from midi_ai.core.tasks import TaskManager, TaskState  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.state import (  # noqa: E402
    SEP_CANCELLED,
    SEP_DONE,
    SEP_RUNNING,
    AppState,
    TranscriptionResult,
)

import _models_fixture  # noqa: E402

SAMPLE = ROOT / "_research" / "test_so_sick_like.wav"


def _stems(tmp: pathlib.Path, tag: str) -> list[Stem]:
    out = []
    for key in ("drums", "bass", "other", "vocals"):
        path = tmp / f"{tag}_{key}.wav"
        shutil.copy(SAMPLE, path)
        out.append(Stem(key=key, name=key, path=path, duration=20.0,
                        sample_rate=44100, channels=2))
    return out


def _result(tmp: pathlib.Path, tag: str) -> TranscriptionResult:
    project = MidiProject(tracks=[MidiTrack(name="Piano", notes=[
        MidiNote(start=0.0, end=0.5, pitch=60),
    ])])
    render = tmp / f"{tag}_render.wav"
    shutil.copy(SAMPLE, render)
    return TranscriptionResult(
        task_id=f"t{tag}", engine="transkun", source="other", project=project,
        midi_path=tmp / f"{tag}.mid", render_path=render,
        variant="final", raw_note_count=1, final_note_count=1,
    )


class _Blocker:
    def __init__(self) -> None:
        self.release = threading.Event()

    def __call__(self, ctx) -> None:
        ctx.set_stage("运行中")
        deadline = time.monotonic() + 20.0
        while not self.release.is_set() and time.monotonic() < deadline:
            if ctx.is_cancelled():
                return
            time.sleep(0.01)


def settle(app, seconds: float = 0.4) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


def wait_active(app, task, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while task.state == TaskState.PENDING and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    settle(app)


def wait_inactive(app, task, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while task.is_active and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    settle(app)


def main() -> int:
    ensure_dirs()
    patch_runtime_env()
    app = build_application([sys.argv[0]])
    model_tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p2_guard_models_"))
    settings_backup = _models_fixture.install(model_tmp)
    state = AppState()
    tm = TaskManager(model_manager=default_model_manager())
    window = MainWindow(state, tm, default_model_manager())
    workspace = window._workspace
    panel = workspace._panel

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p2_guard_"))
    try:
        a = state.add_file(AudioInfo(path=str(tmp / "a.wav"), duration=20.0,
                                    sample_rate=44100, channels=2))
        shutil.copy(SAMPLE, tmp / "a.wav")
        a.stems = _stems(tmp, "a")
        a.selected_source = "other"
        a.separation_state = SEP_DONE
        a.results = [_result(tmp, "a")]
        a.selected_result_id = a.results[0].result_id

        b = state.add_file(AudioInfo(path=str(tmp / "b.wav"), duration=20.0,
                                    sample_rate=44100, channels=2))
        shutil.copy(SAMPLE, tmp / "b.wav")

        window.show()
        window.resize(1320, 860)
        settle(app, 0.2)

        asked: list[tuple[str, str, str]] = []

        def reject(title: str, text: str, ok: str) -> bool:
            asked.append((title, text, ok))
            return False

        def accept(title: str, text: str, ok: str) -> bool:
            asked.append((title, text, ok))
            return True

        # ------------------------------------------- G01 已分离：取消 / 确认
        workspace._set_active(0, force=True)
        settle(app)
        assert panel._btn_separate.text() == "重新分离", panel._btn_separate.text()
        before = len(tm.tasks())
        workspace.set_confirm_hook(reject)
        asked.clear()
        workspace._start_separate(0)
        settle(app, 0.2)
        assert len(tm.tasks()) == before, "取消重新分离后仍然创建了任务"
        assert asked and "已经完成音轨分离" in asked[0][1], asked
        assert asked[0][2] == "重新分离", asked[0]
        assert a.separation_state == SEP_DONE, a.separation_state
        assert panel._status.text().startswith("已取消重新分离"), panel._status.text()

        blocker = _Blocker()
        original_make = workspace._make_separate_task
        workspace._make_separate_task = lambda item: blocker
        workspace.set_confirm_hook(accept)
        asked.clear()
        workspace._start_separate(0)
        settle(app, 0.3)
        assert asked and asked[0][0] == "已有分离结果", asked
        assert len(tm.tasks()) == before + 1, "确认重新分离后没有创建任务"
        redo = next(t for t in tm.tasks() if t.is_active)
        wait_active(app, redo)
        assert a.separation_state == SEP_RUNNING, a.separation_state
        print("  G01 已分离歌曲：取消不建任务，确认才重新分离：PASS")

        # ------------------------------------------- G02 另一首歌等待提示
        workspace._set_active(1, force=True)
        settle(app)
        assert panel._btn_separate.text() == "分离音轨", panel._btn_separate.text()
        count = len(tm.tasks())
        workspace._start_separate(1)
        settle(app, 0.2)
        assert len(tm.tasks()) == count, "已有分离任务时又创建了第二个任务"
        status = panel._status.text()
        assert "正在分离" in status, status
        assert "a.wav" in status, f"提示未指出正在分离的歌曲：{status}"
        assert b.separation_state != SEP_RUNNING, b.separation_state
        print("  G02 分离进行中对其它歌曲提交被拒，并提示占用者：PASS")

        # ------------------------------------------- G04 连点只建一个
        count = len(tm.tasks())
        for _ in range(5):
            workspace._start_separate(1)
            settle(app, 0.05)
        assert len(tm.tasks()) == count, "连续点击创建了重复任务"
        print("  G04 连续点击 5 次不产生重复任务：PASS")

        # ------------------------------------------- G05 取消后恢复
        tm.cancel(redo.id)
        wait_inactive(app, redo)
        assert a.separation_state == SEP_CANCELLED, a.separation_state
        workspace._set_active(0, force=True)
        settle(app)
        assert panel._btn_separate.isEnabled(), "取消后分离按钮未恢复"
        workspace._make_separate_task = original_make
        workspace.set_confirm_hook(reject)
        print("  G05 取消任务后按钮恢复可用：PASS")

        # ------------------------------------------- G03 转写确认
        workspace._set_active(0, force=True)
        settle(app)
        count = len(tm.tasks())
        asked.clear()
        workspace.set_confirm_hook(reject)
        workspace._start_transcribe(0)
        settle(app, 0.2)
        assert len(tm.tasks()) == count, "取消重新转写后仍然创建了任务"
        assert asked and "是否重新转写" in asked[0][1], asked
        assert asked[0][2] == "重新转写", asked[0]
        assert len(a.results) == 1

        blocker2 = _Blocker()
        original_tr = workspace._make_transcribe_task
        workspace._make_transcribe_task = lambda item, engine, source: blocker2
        asked.clear()
        workspace.set_confirm_hook(accept)
        workspace._start_transcribe(0)
        settle(app, 0.3)
        assert asked and asked[0][0] == "已有转写结果", asked
        assert len(tm.tasks()) == count + 1, "确认重新转写后没有创建任务"
        tr = next(t for t in tm.tasks() if t.is_active)
        wait_active(app, tr)
        assert a.transcription_states.get("other") == SEP_RUNNING
        # 点击后立即禁用，防连点
        assert not panel._btn_transcribe.isEnabled(), "提交后转写按钮未立即禁用"
        assert panel._btn_transcribe.text() == "转写中…", panel._btn_transcribe.text()
        print("  G03 已转写歌曲：取消不建任务，确认才重新转写且按钮立即禁用：PASS")

        # 转写进行中，切到另一首歌不应继承「转写中」
        workspace._set_active(1, force=True)
        settle(app)
        assert panel._btn_transcribe.isEnabled(), "切歌后转写按钮仍被别的歌禁用"
        assert panel._btn_transcribe.text() == "开始转写", panel._btn_transcribe.text()
        print("  G03 转写进行中切歌，按钮状态不串台：PASS")

        tm.cancel(tr.id)
        wait_inactive(app, tr)
        assert a.transcription_states.get("other") == SEP_CANCELLED
        workspace._make_transcribe_task = original_tr
        workspace._set_active(0, force=True)
        settle(app)
        assert panel._btn_transcribe.isEnabled(), "取消转写后按钮未恢复"
        print("  G05 取消转写后按钮恢复：PASS")
    finally:
        window._player.stop()
        QThreadPool.globalInstance().waitForDone(5000)
        tm.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)
        _models_fixture.restore(settings_backup)
        shutil.rmtree(model_tmp, ignore_errors=True)

    print("P2 任务保护回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
