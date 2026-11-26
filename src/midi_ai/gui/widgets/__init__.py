"""界面控件。"""

from __future__ import annotations

from .instruments_panel import InstrumentsPanel
from .piano_roll import PianoRoll
from .task_item import TaskItem
from .timeline_waveform import TimelineWaveform
from .transport_bar import TransportBar
from .waveform_view import WaveformView

__all__ = [
    "InstrumentsPanel",
    "PianoRoll",
    "TaskItem",
    "TimelineWaveform",
    "TransportBar",
    "WaveformView",
]
