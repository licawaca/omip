"""统一日志配置。

- 文件日志：``.cache/logs/midi_ai_YYYYMMDD.log``，DEBUG 级别，带轮转。
- 控制台日志：INFO 级别。
- 提供 ``QtHandler``，把日志转发到 GUI 信号（可选）。
"""

from __future__ import annotations

import logging
import logging.handlers
import pathlib
import sys
from typing import Any

from .config import LOG_DIR

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_configured = False


def setup_logging(level: int = logging.INFO, log_to_file: bool = True) -> logging.Logger:
    global _configured
    root = logging.getLogger("midi_ai")
    if _configured:
        root.setLevel(min(logging.DEBUG, level))
        for handler in root.handlers:
            if not isinstance(handler, logging.FileHandler):
                handler.setLevel(level)
        return root

    root.setLevel(logging.DEBUG)
    root.propagate = False

    fmt = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    # GUI 子系统（windowed）没有标准输出流；此时只保留文件日志，避免
    # StreamHandler 在 emit 时对 None 调用 write。
    if sys.stdout is not None:
        console = logging.StreamHandler(stream=sys.stdout)
        console.setLevel(level)
        console.setFormatter(fmt)
        root.addHandler(console)

    if log_to_file:
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            import datetime  # noqa: PLC0415
            stamp = datetime.datetime.now().strftime("%Y%m%d")
            file_handler = logging.handlers.RotatingFileHandler(
                pathlib.Path(LOG_DIR) / f"midi_ai_{stamp}.log",
                maxBytes=8 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(fmt)
            root.addHandler(file_handler)
        except Exception:
            root.debug("文件日志初始化失败", exc_info=True)

    # 压低第三方库噪声
    for noisy in ("demucs", "matplotlib", "numba", "PIL", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True
    return root


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"midi_ai.{name}")


class QtLogHandler(logging.Handler):
    """把日志记录转发到 Qt 信号。

    用法::

        class LogBridge(QObject):
            emitted = Signal(str, str)  # level, message
        handler = QtLogHandler(LogBridge().emitted)
    """

    def __init__(self, signal: Any):
        super().__init__(level=logging.INFO)
        self._signal = signal
        self.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self._signal.emit(record.levelname, msg)
        except Exception:
            self.handleError(record)
