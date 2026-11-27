"""GUI 异常兜底：任何槽函数 / 后台回调抛出的异常都只记日志，绝不把进程带走。

背景：PySide6 在 C++ 侧回调 Python 槽时若异常逃逸，默认行为是打印栈后
``qFatal`` 直接终止进程（打包 EXE 表现为「点了按钮整个软件消失」）。
这里做两层防护：

1. ``safe`` 装饰器：包住槽函数体，异常转成日志 + 可选的状态文案。
2. ``install_uncaught_guard``：接管 ``sys.excepthook`` / ``threading.excepthook``，
   让任何漏网的未捕获异常也不至于让主线程崩掉。
"""

from __future__ import annotations

import functools
import inspect
import sys
import threading
import traceback
from typing import Callable, TypeVar

from ..logging_setup import get_logger

log = get_logger("gui_safe")

F = TypeVar("F", bound=Callable)


def safe(fn: F) -> F:
    """槽函数 / 回调装饰器：吞掉异常并记日志，保证 Qt 事件循环不受影响。"""
    try:
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        max_pos = sum(
            1
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
    except (TypeError, ValueError):
        has_varargs = True
        max_pos = 0

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):  # noqa: ANN002, ANN003
        try:
            call_args = args if has_varargs else args[:max_pos]
            return fn(*call_args, **kwargs)
        except Exception:  # noqa: BLE001 - 这就是本装饰器存在的意义
            log.error("GUI 回调异常已拦截：%s", getattr(fn, "__qualname__", fn),
                      exc_info=True)

    wrapper.__wrapped__ = fn  # type: ignore[attr-defined]
    return wrapper  # type: ignore[return-value]


def format_exc_info(exc_type, exc, tb) -> str:  # noqa: ANN001
    return "".join(traceback.format_exception(exc_type, exc, tb)).rstrip()


def install_uncaught_guard(logger=None) -> None:
    """接管未捕获异常钩子；重复调用不会叠加包装。"""
    target = logger or log

    def _excepthook(exc_type, exc, tb):  # noqa: ANN001
        if issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
            sys.__excepthook__(exc_type, exc, tb)
            return
        try:
            target.error("未捕获异常（已拦截，进程继续运行）：%s",
                         format_exc_info(exc_type, exc, tb))
        except Exception:  # noqa: BLE001
            pass

    def _threadhook(args) -> None:  # noqa: ANN001
        if issubclass(args.exc_type, (KeyboardInterrupt, SystemExit)):
            return
        try:
            target.error("后台线程未捕获异常（已拦截）：%s",
                         format_exc_info(args.exc_type, args.exc_value,
                                        args.exc_traceback))
        except Exception:  # noqa: BLE001
            pass

    sys.excepthook = _excepthook
    threading.excepthook = _threadhook
