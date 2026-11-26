"""GUI 冒烟测试：构建主窗口、导入文件、提交任务、不崩溃。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_gui_smoke.py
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

from PySide6.QtCore import QCoreApplication, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from midi_ai.app import build_application  # noqa: E402
from midi_ai.config import ensure_dirs, patch_runtime_env  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.tasks import TaskManager  # noqa: E402
from midi_ai.core.audio import probe_audio  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.state import AppState, ImportedFile  # noqa: E402
from midi_ai.gui.style import STYLESHEET  # noqa: E402


def main() -> int:
    ensure_dirs()
    patch_runtime_env()
    app = build_application(sys.argv)
    app.setStyleSheet(STYLESHEET)

    state = AppState()
    model_manager = default_model_manager()
    task_manager = TaskManager(model_manager=model_manager)

    window = MainWindow(state, task_manager, model_manager)
    window.show()
    print("主窗口已构建，页面数 =", window._stack.count())
    for i in range(window._stack.count()):
        w = window._stack.widget(i)
        print(f"  页面 {i}: {w.objectName() or type(w).__name__}")

    audio = ROOT / "_research" / "audio" / "Viva la FAI (piano-vocals).opus"
    info = probe_audio(audio)
    state.add_file(info)
    print("导入文件:", state.files[0].display_name, "|", state.files[0].info.describe())

    # 切到任务页
    window._switch(1)
    print("切到任务页 ok")

    # 提交一个假任务验证 TaskManager 信号链路
    received: list[str] = []

    def on_finished(tid: str) -> None:
        received.append(tid)
        print("任务结束:", tid)

    task_manager.signals.task_finished.connect(on_finished)

    def noop(ctx) -> None:
        ctx.set_message("冒烟任务")
        ctx.update_progress(0.5, "half")
        ctx.check_cancel()

    tid = task_manager.submit("smoke", "冒烟任务", noop)
    print("已提交任务:", tid)

    # 让事件循环跑一会儿
    QCoreApplication.processEvents()
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(app.quit)
    timer.start(8000)
    app.exec()

    print("收到完成信号:", received)
    task_manager.shutdown()

    ok = window._stack.count() == 4 and len(state.files) == 1 and len(received) == 1
    print("冒烟结果:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
