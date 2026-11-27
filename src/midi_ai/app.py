"""应用入口：创建 QApplication、状态、任务管理器与主窗口。"""

from __future__ import annotations

import gc
import sys
import threading

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from . import APP_NAME, __version__
from .core.model_manager import default_model_manager
from .core.tasks import TaskManager
from .config import RESOURCES_DIR, patch_runtime_env
from .gui.main_window import MainWindow
from .gui.state import AppState
from .logging_setup import get_logger, setup_logging
from .single_instance import (
    APP_MUTEX_NAME,
    SERVER_NAME,
    SingleInstanceGuard,
    notify_already_running,
)

log = get_logger("app")

APP_USER_MODEL_ID = "omip.App"


def _set_app_user_model_id() -> None:
    """Windows 任务栏按 AppUserModelID 分组；缺失会导致图标/跳转列表异常。"""
    if sys.platform != "win32":
        return
    try:
        import ctypes  # noqa: PLC0415

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            APP_USER_MODEL_ID)
    except Exception:  # noqa: BLE001 - 仅影响任务栏分组，不能阻断启动
        log.debug("设置 AppUserModelID 失败", exc_info=True)


def _load_window_icon() -> QIcon | None:
    """加载随包应用图标（窗口左上角 / 任务栏 / ALT+TAB）。"""
    from .config import RESOURCES_DIR as _resources  # noqa: PLC0415

    for name in ("app_icon.png", "app_icon.ico"):
        path = _resources / "icons" / name
        if path.is_file():
            icon = QIcon(str(path))
            if not icon.isNull():
                return icon
    return None


def build_application(argv: list[str] | None = None) -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(__version__)
    _set_app_user_model_id()
    icon = _load_window_icon()
    if icon is not None:
        app.setWindowIcon(icon)
    # 适度放宽分代 GC 阈值，减少加载大工程后高频 Gen2 全堆扫描带来的顿卡
    try:
        gc.set_threshold(2000, 15, 15)
    except Exception:  # noqa: BLE001
        pass
    return app


def _install_excepthook() -> None:
    """GUI 子系统没有控制台时，未捕获异常必须落到日志文件且不能终止进程。"""

    from .gui.exceptions import format_exc_info  # noqa: PLC0415

    def _hook(exc_type, exc, tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        log.error("未捕获异常（已拦截，进程继续运行）：%s",
                  format_exc_info(exc_type, exc, tb))

    def _threadhook(args) -> None:
        if issubclass(args.exc_type, KeyboardInterrupt):
            return
        log.error("后台线程未捕获异常（已拦截）：%s",
                  format_exc_info(args.exc_type, args.exc_value,
                                 args.exc_traceback))

    sys.excepthook = _hook
    threading.excepthook = _threadhook


def _raise_window(window) -> None:
    """单实例唤起点：把既有主窗口带到前台（任何异常都不得影响启动）。"""
    if window is None:
        return
    try:
        window.raise_and_activate()
    except Exception:  # noqa: BLE001 - 唤起失败最多是没置顶，不能拖垮启动
        log.debug("唤起既有主窗口失败", exc_info=True)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--render-worker" in args:
        from .core.render_worker import main as render_worker_main  # noqa: PLC0415

        worker_args = [a for a in args if a != "--render-worker"]
        return render_worker_main(worker_args)
    if "--selftest" in args:
        from .selftest import run_selftest  # noqa: PLC0415

        return run_selftest(args)
    if "--gui-selftest" in args:
        from .selftest import run_gui_selftest  # noqa: PLC0415

        return run_gui_selftest(args)

    patch_runtime_env()
    _install_excepthook()

    task_manager = None
    try:
        app = build_application(argv)

        # ---- 应用级单实例 -------------------------------------------------
        # 启动器（launcher.cs）拉起 pythonw 后立即退出并释放自己的互斥量，
        # 因此真正的「只允许一个主窗口」必须在这里裁定：首个实例接管本地服务
        # 名并持有命名互斥量（供安装/卸载判定软件是否在运行），后续实例只发
        # ACTIVATE 唤起既有窗口然后静默退出。
        window_holder: dict = {}
        guard = SingleInstanceGuard(
            server_name=SERVER_NAME,
            on_activate=lambda: _raise_window(window_holder.get("window")),
        )
        if not guard.start():
            # 次实例不开启 RotatingFileHandler，避免弹窗停留期间持锁影响首实例日志轮转
            setup_logging(log_to_file=False)
            log.info("检测到已有 %s 实例在运行（互斥量 %s），本次启动仅唤起既有窗口",
                     APP_NAME, APP_MUTEX_NAME)
            # ACTIVATE 已送达、既有主窗口已置前；再明确告知用户「软件已打开」，
            # 避免用户以为没点开而反复双击（只弹一次，不重复弹两个框）。
            try:
                notify_already_running(None)
            except Exception:  # noqa: BLE001 - 提示失败不能影响退出
                log.debug("弹出「已在运行」提示失败", exc_info=True)
            return 0
        setup_logging()
        log.info("启动 %s v%s", APP_NAME, __version__)
        app._single_instance_guard = guard  # noqa: SLF001 - 挂住守卫生命周期

        state = AppState()
        model_manager = default_model_manager()
        task_manager = TaskManager(model_manager=model_manager)

        window = MainWindow(state, task_manager, model_manager)
        window_holder["window"] = window
        window.show()

        rc = app.exec()
        log.info("退出，返回码 %d", rc)
        return rc
    except Exception as exc:  # noqa: BLE001 - 启动失败必须留痕
        log.exception("GUI 启动/运行失败：%s", exc)
        return 1
    finally:
        if task_manager is not None:
            try:
                task_manager.shutdown()
            except Exception:  # noqa: BLE001
                log.exception("关闭任务管理器失败")


if __name__ == "__main__":
    raise SystemExit(main())
