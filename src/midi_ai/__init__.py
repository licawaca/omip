"""omip — 音频分轨与转 MIDI 桌面工具。

包结构：

- ``midi_ai.core``      与界面完全解耦的处理内核（音频、分离、转写、后处理、播放、任务调度）
- ``midi_ai.server``    FastAPI + WebSocket 本地 AI 后端服务
- ``midi_ai.resources`` 随包资源（SoundFont、图标等）
"""

from __future__ import annotations

__version__ = "1.1.0"
APP_NAME = "omip"
APP_EN_NAME = "omip"

__all__ = ["__version__", "APP_NAME", "APP_EN_NAME"]
