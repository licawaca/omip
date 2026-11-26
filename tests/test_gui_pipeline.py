"""GUI 流水线联调：主窗口 → 任务管理器 → 分离/转写/导出/渲染全链路。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_gui_pipeline.py

验证 GUI 层提交的任务能跑完整条流水线，并把结果写回状态与钢琴卷帘。
"""

from __future__ import annotations

import os
import sys
import pathlib
import shutil
import tempfile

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
from midi_ai.core.tasks import TaskManager  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.state import AppState  # noqa: E402

import _models_fixture  # noqa: E402

TIMEOUT_SECONDS = 180


def main() -> int:
    ensure_dirs()
    patch_runtime_env()
    app = build_application(sys.argv)
    model_tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_gui_pipe_models_"))
    settings_backup = _models_fixture.install(
        model_tmp, real_from=_models_fixture.real_models_dir(ROOT))

    state = AppState()
    model_manager = default_model_manager()
    task_manager = TaskManager(model_manager=model_manager)
    window = MainWindow(state, task_manager, model_manager)
    window.show()
    # 每次「开始转写 / 分离音轨」都会弹卡顿确认，自动化注入放行钩子。
    window._workspace.set_confirm_hook(lambda title, text, ok: True)

    audio = ROOT / "_research" / "audio" / "Bach, JS - Minuet in G (Piano Performance by eldüendesüarez).wav"
    state.add_file(probe_audio(audio))
    index = 0
    item = state.files[index]
    print(f"导入：{item.display_name}")

    finished: list[str] = []
    task_manager.signals.task_finished.connect(lambda tid: finished.append(tid))

    workspace = window._workspace
    workspace._start_transcribe(index)
    task = workspace._tm.tasks()[-1]
    task_id = task.id
    print(f"任务已提交：{task_id} / {task.label}")

    timer = QTimer()
    timer.setInterval(200)
    elapsed = 0.0

    def poll() -> None:
        nonlocal elapsed
        elapsed += 0.2
        current = workspace._tm.get(task_id)
        # 必须等 task_finished 信号送达（GUI 收尾依赖它），否则事件循环提前退出会丢信号
        if task_id in finished and current is not None and not current.is_active:
            app.quit()
        elif elapsed > TIMEOUT_SECONDS:
            state = current.state if current else "?"
            print(f"超时：{elapsed:.0f}s，任务状态 = {state}")
            app.quit()

    timer.timeout.connect(poll)
    timer.start()
    app.exec()
    timer.stop()

    task = workspace._tm.get(task_id)
    print(f"任务终态：{task.state.value} | 进度 {task.progress:.2f} | 用时 {task.duration:.1f}s")
    if task.error:
        print(f"错误：{task.error}")

    midi_paths = list(item.midi_paths)
    render_paths = list(item.render_paths)
    print(f"MIDI：{[p.name for p in midi_paths]}")
    print(f"试听：{[p.name for p in render_paths]}")
    roll_project = workspace._roll._canvas._project
    print(f"钢琴卷帘：{roll_project.note_count if roll_project else None} 音符")
    print(f"结果条目：{[(r.result_id, r.variant, r.final_note_count) for r in item.results]}")

    ok = (
        task.state.value == "done"
        and len(midi_paths) >= 1
        and midi_paths[0].exists()
        and len(render_paths) >= 1
        and render_paths[0].exists()
        and roll_project is not None
        # P0-10：同一任务同时保留原始模型输出与后处理结果
        and len(item.results) >= 2
        and any(r.is_raw for r in item.results)
    )

    window.close()
    task_manager.shutdown()
    _models_fixture.restore(settings_backup)
    shutil.rmtree(model_tmp, ignore_errors=True)
    print("GUI 流水线结果：", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
