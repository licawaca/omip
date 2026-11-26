"""Windows 控制台与日志适配。

发布版使用 GUI 子系统（无控制台窗口）。当用户从终端以 ``--selftest`` /
``--gui-selftest`` 启动时，把父控制台挂回来，让自检输出可见；双击启动时
没有父控制台可挂，自检输出只进日志文件，不影响 GUI。
"""

from __future__ import annotations

import sys

SELFTEST_FLAGS = ("--selftest", "--gui-selftest")
ATTACH_PARENT_PROCESS = 0xFFFFFFFF


def is_selftest_invocation(argv: list[str] | None = None) -> bool:
    """判断本次启动是否为命令行自检。"""
    args = sys.argv if argv is None else argv
    return any(arg in SELFTEST_FLAGS for arg in args[1:])


def has_console() -> bool:
    """当前进程是否有可用控制台输出。"""
    return sys.stdout is not None and sys.stderr is not None


def attach_console() -> bool:
    """GUI 子系统进程挂回父控制台，返回是否成功。

    失败（例如双击启动、由资源管理器拉起）不算错误：调用方继续使用文件日志。
    """
    if sys.platform != "win32" or has_console():
        return has_console()
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        if not kernel32.AttachConsole(ATTACH_PARENT_PROCESS):
            return False
        out = open("CONOUT$", "w", encoding="utf-8", errors="replace")
        sys.stdout = out
        sys.stderr = out
        return True
    except Exception:  # noqa: BLE001 - 控制台只是增强，失败不阻断启动
        return False
