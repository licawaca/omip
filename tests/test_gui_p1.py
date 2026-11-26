"""GUI 层 P1 验收：MR-MT3 引擎选项 + 完整转写链路 + SoundFont 设置页。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_gui_p1.py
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

from midi_ai.app import build_application  # noqa: E402
from midi_ai.config import ensure_dirs, patch_runtime_env  # noqa: E402
from midi_ai.core.audio import probe_audio  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.tasks import TaskManager  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.state import AppState  # noqa: E402

import _models_fixture  # noqa: E402

TIMEOUT_SECONDS = 180
CLIP = ROOT / "_research" / "audio" / "_p1_minuet_20s.wav"


def wait_task(app, workspace, task_id: str, finished: list[str]) -> None:
    timer = QTimer()
    timer.setInterval(200)
    elapsed = 0.0

    def poll() -> None:
        nonlocal elapsed
        elapsed += 0.2
        current = workspace._tm.get(task_id)
        if task_id in finished and current is not None and not current.is_active:
            app.quit()
        elif elapsed > TIMEOUT_SECONDS:
            print(f"超时：{elapsed:.0f}s，状态 = {current.state if current else '?'}")
            app.quit()

    timer.timeout.connect(poll)
    timer.start()
    app.exec()
    timer.stop()


def main() -> int:
    ensure_dirs()
    patch_runtime_env()
    app = build_application(sys.argv)
    model_tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_gui_p1_models_"))
    settings_backup = _models_fixture.install(
        model_tmp, real_from=_models_fixture.real_models_dir(ROOT))

    state = AppState()
    model_manager = default_model_manager()
    task_manager = TaskManager(model_manager=model_manager)
    window = MainWindow(state, task_manager, model_manager)
    window.show()
    # 每次「开始转写 / 分离音轨」都会弹卡顿确认，自动化注入放行钩子。
    window._workspace.set_confirm_hook(lambda title, text, ok: True)

    # --- 1) 引擎下拉框（顶部全局播放栏）---
    state.add_file(probe_audio(CLIP))
    transport = window._workspace._transport
    engines = [transport._engine_box.itemData(i) for i in range(transport._engine_box.count())]
    labels = [transport._engine_box.itemText(i) for i in range(transport._engine_box.count())]
    print(f"[1] 引擎选项：{list(zip(engines, labels))}")
    assert "mr_mt3" in engines, f"引擎下拉缺少 mr_mt3：{engines}"
    assert "transkun" in engines and "basic_pitch" in engines

    # --- 2) 设置页 SoundFont 状态 ---
    settings = window._settings_page
    print(f"[2] SoundFont 控件：{settings._soundfont.text()}")
    print(f"    状态：{settings._sf_status.text()}")
    assert settings._sf_target().is_file(), f"SoundFont 不可用：{settings._sf_target()}"

    # --- 3) MR-MT3 完整链路 ---
    index = 0
    item = state.files[index]
    transport.set_engine("mr_mt3")
    finished: list[str] = []
    task_manager.signals.task_finished.connect(lambda tid: finished.append(tid))
    window._workspace._start_transcribe(index)
    task = window._workspace._tm.tasks()[-1]
    task_id = task.id
    print(f"[3] 提交任务：{task_id} / {task.label}")
    wait_task(app, window._workspace, task_id, finished)

    task = window._workspace._tm.get(task_id)
    print(f"    终态 {task.state.value} | 用时 {task.duration:.1f}s")
    if task.error:
        print(f"    错误：{task.error}")
    print(f"    MIDI：{[p.name for p in item.midi_paths]}")
    print(f"    试听：{[p.name for p in item.render_paths]}")

    ok = (
        task.state.value == "done"
        and len(item.midi_paths) == 1
        and item.midi_paths[0].exists()
        and len(item.render_paths) == 1
        and item.render_paths[0].exists()
    )

    window.close()
    task_manager.shutdown()
    _models_fixture.restore(settings_backup)
    shutil.rmtree(model_tmp, ignore_errors=True)
    print("GUI P1 结果：", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
