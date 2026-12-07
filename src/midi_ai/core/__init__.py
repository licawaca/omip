"""处理内核：与 UI 层完全解耦。

所有内核模块保持纯 Python / PyTorch 实现，仅通过回调、日志与无 Qt 任务队列（``midi_ai.core.task_runner``）对外通信。
"""

from __future__ import annotations

__all__ = [
    "audio",
    "gpu",
    "model_manager",
    "separation",
    "transcription",
    "pitch_radar",
    "midi_project",
    "postprocess",
    "playback",
    "task_runner",
]
