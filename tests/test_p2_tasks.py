"""P2 任务层回归：多歌曲状态隔离（A04）、分离/转写重复提交保护（A05/A06）。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p2_tasks.py

覆盖点：
- 每首歌的分离 / 转写状态互相独立，切歌不继承「分离中」。
- 已分离的歌曲再次点击分离只弹确认，取消时保留原结果、不建任务。
- 有分离 / 转写任务在跑时再次提交被任务层拒绝（TaskConflict），
  不是靠按钮禁用。
- 任务终态（完成 / 失败 / 取消）后按钮恢复，允许重试。
"""

from __future__ import annotations

import os
import shutil
import sys
import pathlib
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
from midi_ai.core.tasks import TaskConflict, TaskManager, TaskState  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.state import (  # noqa: E402
    SEP_CANCELLED,
    SEP_DONE,
    SEP_IDLE,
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
        task_id=f"t{tag}", engine="transkun", source="original", project=project,
        midi_path=tmp / f"{tag}.mid", render_path=render,
        variant="final", raw_note_count=1, final_note_count=1,
    )


class _Blocker:
    """占住 worker 的假任务：模拟「分离中 / 转写中」。"""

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
    """泵事件循环：worker 线程改的是任务对象，GUI 收尾走排队信号。

    只等 ``task.is_active`` 变 False 会早于 ``task_finished`` 被主线程处理，
    必须再泵一小段事件循环，``_on_task_finished`` 才会真正执行。
    """
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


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
    model_tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p2_tasks_models_"))
    settings_backup = _models_fixture.install(model_tmp)
    state = AppState()
    tm = TaskManager(model_manager=default_model_manager())
    window = MainWindow(state, tm, default_model_manager())
    workspace = window._workspace
    panel = workspace._panel
    # 「开始转写 / 分离音轨」每次都会弹卡顿确认：默认注入放行，
    # 需要验证「取消」语义的分支再临时换成 reject。
    workspace.set_confirm_hook(lambda title, text, ok: True)

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p2_tasks_"))
    blockers: list[_Blocker] = []
    try:
        # ---------------------------------------------------------- A04 状态隔离
        a = state.add_file(AudioInfo(path=str(tmp / "a.wav"), duration=20.0,
                                     sample_rate=44100, channels=2))
        shutil.copy(SAMPLE, tmp / "a.wav")
        a.stems = _stems(tmp, "a")
        a.separation_state = SEP_DONE
        a.results = [_result(tmp, "a")]
        a.selected_result_id = a.results[0].result_id

        b = state.add_file(AudioInfo(path=str(tmp / "b.wav"), duration=20.0,
                                     sample_rate=44100, channels=2))
        shutil.copy(SAMPLE, tmp / "b.wav")

        workspace._set_active(0, force=True)
        assert panel._btn_separate.text() == "重新分离", panel._btn_separate.text()
        assert panel._btn_separate.isEnabled()

        workspace._set_active(1, force=True)
        assert b.separation_state == SEP_IDLE, b.separation_state
        assert panel._btn_separate.text() == "分离音轨", panel._btn_separate.text()
        assert panel._btn_separate.isEnabled(), "未分离的歌曲必须允许启动分离"
        assert panel._stem_rows == {}, "歌曲 2 不应显示歌曲 1 的音轨"
        print("  A04 切歌不继承分离状态：PASS")

        # 歌曲 1 处于「分离中」时，切到歌曲 2 仍可分离
        a.separation_state = SEP_RUNNING
        workspace._set_active(0, force=True)
        assert panel._btn_separate.text() == "分离中…", panel._btn_separate.text()
        assert not panel._btn_separate.isEnabled()
        workspace._set_active(1, force=True)
        assert panel._btn_separate.isEnabled(), "歌曲 2 被歌曲 1 的「分离中」污染"
        assert panel._btn_separate.text() == "分离音轨"
        a.separation_state = SEP_DONE
        print("  A04 别的歌在分离时本歌仍可分离：PASS")

        # ---------------------------------------------------------- A05 分离防重复
        # 端到端：把分离任务换成阻塞函数，走真实的 _start_separate 路径，
        # 验证第二次点击不会创建新任务，且任务结束后按钮恢复。
        blocker = _Blocker()
        blockers.append(blocker)
        original_make = workspace._make_separate_task
        workspace._make_separate_task = lambda item: blocker
        try:
            workspace._set_active(1, force=True)
            before = len(tm.tasks())
            workspace._start_separate(1)
            assert len(tm.tasks()) == before + 1, "首次分离未创建任务"
            first_id = tm.tasks()[-1].id
            assert b.separation_state == SEP_RUNNING, b.separation_state
            deadline = time.monotonic() + 5.0
            while tm.get(first_id).state != TaskState.RUNNING and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.01)
            assert tm.get(first_id).state == TaskState.RUNNING, tm.get(first_id).state

            before = len(tm.tasks())
            workspace._start_separate(1)
            assert len(tm.tasks()) == before, "冲突时不得创建新分离任务"
            status = panel._status.text()
            assert "正在分离" in status, status
            print("  A05 有分离任务在跑时拒绝重复提交：PASS")

            # 连续点击（同一段同步代码）只能成功一次
            before = len(tm.tasks())
            for _ in range(5):
                workspace._start_separate(1)
            assert len(tm.tasks()) == before, "连续点击创建了重复任务"
            print("  A05 连续点击不重复提交：PASS")

            # 取消 → 终态 → 按钮恢复
            tm.cancel(first_id)
            wait_inactive(app, tm.get(first_id))
            assert not tm.get(first_id).is_active, "取消后任务仍活跃"
            assert b.separation_state == SEP_CANCELLED, b.separation_state
            workspace._set_active(1, force=True)
            assert panel._btn_separate.isEnabled(), "任务结束后分离按钮未恢复"
            assert panel._btn_separate.text() == "分离音轨", panel._btn_separate.text()
            print("  A05 取消后按钮恢复、允许重试：PASS")
        finally:
            workspace._make_separate_task = original_make
            blocker.release.set()

        # 已分离完成 → 取消确认时不建任务、保留原结果
        workspace._set_active(0, force=True)
        before = len(tm.tasks())
        stems_before = list(a.stems)
        workspace.set_confirm_hook(lambda title, text, ok: False)
        try:
            workspace._start_separate(0)
        finally:
            workspace.set_confirm_hook(lambda title, text, ok: True)
        assert len(tm.tasks()) == before, "取消确认后不得创建分离任务"
        assert a.stems == stems_before, "取消重新分离不得丢弃已有音轨"
        assert a.separation_state == SEP_DONE
        print("  A05 已分离时取消重新分离保留原结果：PASS")

        # ---------------------------------------------------------- A06 转写防重复
        workspace._set_active(0, force=True)
        before = len(tm.tasks())
        workspace.set_confirm_hook(lambda title, text, ok: False)
        try:
            workspace._start_transcribe(0)
        finally:
            workspace.set_confirm_hook(lambda title, text, ok: True)
        assert len(tm.tasks()) == before, "已有转写结果时取消不得建任务"
        assert len(a.results) == 1
        print("  A06 已有结果时取消重新转写：PASS")

        # 同歌同源转写任务在跑 → 任务层拒绝（先给歌曲 2 备好 4 轨分离结果）
        b.stems = _stems(tmp, "b")
        b.selected_source = "other"
        workspace._set_active(1, force=True)
        assert not [r for r in b.results if r.source == "other"], "歌曲 2 不应有结果"
        blocker2 = _Blocker()
        blockers.append(blocker2)
        original_make_t = workspace._make_transcribe_task
        workspace._make_transcribe_task = lambda item, engine, source: blocker2
        try:
            before = len(tm.tasks())
            workspace._start_transcribe(1)
            assert len(tm.tasks()) == before + 1, "首次转写未创建任务"
            t_id = tm.tasks()[-1].id
            assert b.transcription_states.get("other") == SEP_RUNNING
            deadline = time.monotonic() + 5.0
            while tm.get(t_id).state != TaskState.RUNNING and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.01)
            assert tm.get(t_id).state == TaskState.RUNNING

            before = len(tm.tasks())
            workspace._start_transcribe(1)
            assert len(tm.tasks()) == before, "冲突时不得创建新转写任务"
            assert "正在转写" in panel._status.text(), panel._status.text()
            print("  A06 同歌同源转写冲突被任务层拒绝：PASS")

            # 任务失败 → 状态恢复、按钮可用、允许重试
            tm.cancel(t_id)
            wait_inactive(app, tm.get(t_id))
            assert b.transcription_states.get("other") == SEP_CANCELLED, \
                b.transcription_states
            workspace._set_active(1, force=True)
            assert panel._btn_transcribe.isEnabled(), "转写结束后按钮未恢复"
            print("  A06 取消后转写状态恢复：PASS")
        finally:
            workspace._make_transcribe_task = original_make_t
            blocker2.release.set()

        # ---------------------------------------------------------- A07 分轨转写闭环
        # 选分轨 → 点「开始转写」：提交 key/meta 固化为该音轨，且运行期再切
        # _source_box 不影响已提交任务（source 作为实参被闭包捕获）。
        b.stems = _stems(tmp, "b")
        b.selected_source = "other"
        recorded: dict[str, str] = {}
        blocker3 = _Blocker()
        blockers.append(blocker3)
        original_make_a07 = workspace._make_transcribe_task

        def _spy(item, engine, source):
            recorded["source"] = source
            return blocker3

        workspace._make_transcribe_task = _spy
        t_id = None
        try:
            before = len(tm.tasks())
            workspace._start_transcribe(1)
            assert len(tm.tasks()) == before + 1, "选分轨后未创建转写任务"
            t = tm.tasks()[-1]
            t_id = t.id
            assert t.key.endswith(":transcription:other"), t.key
            assert t.meta.get("source") == "other", t.meta
            assert recorded["source"] == "other", recorded
            # 闭包白盒：提交时固化的 source 进入闭包 cell
            probe = original_make_a07(b, "transkun", "other")
            cells = dict(zip(probe.__code__.co_freevars,
                             (c.cell_contents for c in probe.__closure__)))
            assert cells.get("source") == "other", cells.keys()
            # 提交后运行期切源，已提交任务不受影响
            b.selected_source = "vocals"
            assert recorded["source"] == "other", recorded
            assert t.meta.get("source") == "other", t.meta
            print("  A07 选分轨提交转写：key/meta/闭包 source 固化：PASS")
        finally:
            workspace._make_transcribe_task = original_make_a07
            blocker3.release.set()
            if t_id is not None:
                tm.cancel(t_id)
                wait_inactive(app, tm.get(t_id))

        # ---------------------------------------------------------- 唯一性原子检查
        holder = _Blocker()
        blockers.append(holder)
        key = workspace._separate_key(b)
        first = tm.submit("separate", "唯一性 1", holder, key=key)
        try:
            tm.submit("separate", "唯一性 2", holder, key=key)
        except TaskConflict as exc:
            assert exc.existing_id == first.id, (exc.existing_id, first.id)
        else:
            raise AssertionError("同 key 的第二次提交未被拒绝")
        holder.release.set()
        wait_inactive(app, first)
        assert not first.is_active
        print("  A05/A06 任务层 TaskConflict 原子性：PASS")

        # ---------------------------------------------------------- 失败后恢复
        fail_task = tm.submit("transcribe", "会失败的任务",
                              lambda ctx: (_ for _ in ()).throw(RuntimeError("模拟失败")),
                              key=workspace._transcribe_key(b, "drums"),
                              meta={"song_id": b.song_id, "source": "drums"})
        wait_inactive(app, fail_task)
        assert fail_task.state == TaskState.FAILED, fail_task.state
        # 同 key 在终态后必须能再次提交
        again = tm.submit("transcribe", "重试", lambda ctx: None,
                          key=workspace._transcribe_key(b, "drums"),
                          meta={"song_id": b.song_id, "source": "drums"})
        wait_inactive(app, again)
        assert again.state == TaskState.DONE, again.state
        print("  A05/A06 失败后同 key 可重试：PASS")
    finally:
        for b in blockers:
            b.release.set()
        QThreadPool.globalInstance().waitForDone(5000)
        tm.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)
        _models_fixture.restore(settings_backup)
        shutil.rmtree(model_tmp, ignore_errors=True)

    print("P2 任务回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
