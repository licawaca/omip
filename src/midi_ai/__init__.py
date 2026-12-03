"""omip — 音频分轨与转 MIDI 桌面工具。

包结构：

- ``midi_ai.core``      与 GUI 无关的处理内核（音频、分离、转写、后处理、播放、任务）
- ``midi_ai.gui``       PySide6 界面层
- ``midi_ai.resources`` 随包资源（SoundFont、图标等）
"""

from __future__ import annotations

__version__ = "1.0.1"
APP_NAME = "omip"
APP_EN_NAME = "omip"

__all__ = ["__version__", "APP_NAME", "APP_EN_NAME"]
