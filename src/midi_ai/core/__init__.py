"""处理内核：与 GUI 完全解耦。

所有内核模块禁止导入 PySide6。GUI 通过 ``midi_ai.core.tasks`` 的
信号获取进度，内核只通过回调 / 日志与外界通信。
"""

from __future__ import annotations

__all__ = [
    "audio",
    "gpu",
    "model_manager",
    "separation",
    "transcription",
    "midi_project",
    "postprocess",
    "playback",
    "tasks",
]
