"""统一异常类型。

内核只抛出 ``MidiAiError`` 及其子类；GUI 层捕获后显示可读的错误信息。
"""


class MidiAiError(Exception):
    """所有业务异常基类。"""


class AudioDecodeError(MidiAiError):
    """音频探测 / 解码失败。"""


class ModelLoadError(MidiAiError):
    """模型加载失败（权重缺失、显存不足、依赖缺失）。"""


class SeparationError(MidiAiError):
    """音源分离失败。"""


class TranscriptionError(MidiAiError):
    """MIDI 转写失败。"""


class MidiPostprocessError(MidiAiError):
    """MIDI 后处理失败。"""


class ExportError(MidiAiError):
    """MIDI 导出失败。"""


class RenderError(MidiAiError):
    """MIDI 渲染 / 播放失败。"""


class TaskCancelled(MidiAiError):
    """任务被用户取消。"""


class CancelledError(TaskCancelled):
    """兼容别名。"""
