"""GUI 异常路径测试：任务失败 + 任务取消。

覆盖：
1. 转写任务抛异常 → TaskState.FAILED → task_finished 信号 → item.last_error 写入。
2. 运行中取消 → TaskState.CANCELLED → 信号收尾。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_gui_error.py
"""

from __future__ import annotations

import os
import pathlib
import shutil
import sys
import tempfile
import time

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from midi_ai.app import build_application  # noqa: E402
from midi_ai.config import ensure_dirs, patch_runtime_env  # noqa: E402
from midi_ai.core.audio import probe_audio  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.tasks import TaskManager, TaskState  # noqa: E402
from midi_ai.exceptions import TranscriptionError  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.state import AppState  # noqa: E402

import _models_fixture  # noqa: E402

AUDIO = ROOT / "_research" / "audio"
SAMPLE = next(iter(sorted(AUDIO.glob("*.wav"))))


def _run_until(app: QApplication, condition, timeout_s: float) -> float:
    """跑事件循环直到 condition() 为真或超时。"""
    timer = QTimer()
    timer.setInterval(100)
    elapsed = [0.0]

    def poll() -> None:
        elapsed[0] += 0.1
        if condition():
            app.quit()
        elif elapsed[0] > timeout_s:
            app.quit()

    timer.timeout.connect(poll)
    timer.start()
    app.exec()
    timer.stop()
    return elapsed[0]


def main() -> int:
    ensure_dirs()
    patch_runtime_env()
    app = build_application(sys.argv)
    model_tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_gui_error_models_"))
    settings_backup = _models_fixture.install(
        model_tmp, real_from=_models_fixture.real_models_dir(ROOT))

    state = AppState()
    tm = TaskManager()
    window = MainWindow(state, tm, default_model_manager())
    workspace = window._workspace
    # 「开始转写 / 分离音轨」每次都会弹卡顿确认；自动化用注入钩子直接放行。
    workspace.set_confirm_hook(lambda title, text, ok: True)
    state.add_file(probe_audio(SAMPLE))

    # ---------------------------------------------------------------- 失败路径
    import midi_ai.gui.pages.workspace as ws

    def _boom(*_a, **_kw):
        raise TranscriptionError("模拟转写失败")

    original = ws.get_transcriber
    ws.get_transcriber = _boom
    try:
        workspace._start_transcribe(0)
        task_id = next(reversed(workspace._task_index))
        # 等 task_finished 信号真正投递到主线程：worker 线程会先把
        # task.state 置成 FAILED（此时 is_active 已为 False），再写日志、
        # 最后才 emit task_finished。只轮询 is_active 会抢在信号投递前退出。
        finished = []
        tm.signals.task_finished.connect(finished.append)
        _run_until(app, lambda: task_id in finished, 120.0)
    finally:
        ws.get_transcriber = original

    task = tm.get(task_id)
    item = state.files[0]
    print(f"失败路径：state={task.state.value} error={task.error!r} last_error={item.last_error!r}")
    assert task.state == TaskState.FAILED, task.state
    assert "模拟转写失败" in (task.error or ""), task.error
    assert "模拟转写失败" in (item.last_error or ""), item.last_error
    assert not item.midi_paths, item.midi_paths
    print("失败路径：PASS")

    # ---------------------------------------------------------------- 取消路径
    workspace._start_transcribe(0)
    cancel_id = next(reversed(workspace._task_index))
    time.sleep(2.0)
    tm.cancel(cancel_id)
    finished = []
    tm.signals.task_finished.connect(finished.append)
    _run_until(app, lambda: cancel_id in finished, 60.0)
    task = tm.get(cancel_id)
    print(f"取消路径：state={task.state.value} message={task.message!r}")
    assert task.state == TaskState.CANCELLED, task.state
    print("取消路径：PASS")

    window.close()
    tm.shutdown()
    _models_fixture.restore(settings_backup)
    shutil.rmtree(model_tmp, ignore_errors=True)
    print("异常路径测试：PASS")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        sys.exit(1)
