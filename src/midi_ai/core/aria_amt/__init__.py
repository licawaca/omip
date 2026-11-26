"""Aria-AMT（EleutherAI）纯 PyTorch 钢琴转写推理模块。

基于 EleutherAI/aria-amt 与 EleutherAI/aria-utils（均为 Apache-2.0 许可）
精简适配，移除了训练、ffmpeg 流式解码及强制 CUDA 假设：
- 支持 GPU（BF16/FP32）与 CPU（FP32）双路径；
- 音频解码走本项目无 ffmpeg 链路（soundfile / soxr）；
- 原生支持进度回调、实时取消与严格 safetensors 权重加载。
"""

from __future__ import annotations

from .audio import AriaAudioTransform, SAMPLE_RATE, slice_audio_segments
from .midi_dict import MidiDict, dict_to_midi, get_duration_ms
from .model import (
    DEFAULT_MEDIUM_DOUBLE_CONFIG,
    AmtEncoderDecoder,
    ModelConfig,
    strip_compiled_prefix,
)
from .tokenizer import AmtTokenizer
from .transcribe import transcribe_waveform

__all__ = [
    "AriaAudioTransform",
    "AmtEncoderDecoder",
    "AmtTokenizer",
    "DEFAULT_MEDIUM_DOUBLE_CONFIG",
    "MidiDict",
    "ModelConfig",
    "SAMPLE_RATE",
    "dict_to_midi",
    "get_duration_ms",
    "slice_audio_segments",
    "strip_compiled_prefix",
    "transcribe_waveform",
]
