"""v1.0.0 高精度钢琴与多乐器转写引擎包。

包含：
- ``ByteDanceHrTranscriber``：纯 PyTorch 内嵌 ByteDance High-Res（MIT 代码 / CC BY 4.0 权重）
- ``EnsembleProTranscriber``：Transkun 2.0 + Aria-AMT + ByteDance High-Res 极精共识融合
- ``MuScriptorTranscriber``：Kyutai & Mirelo MuScriptor Medium 条件多乐器转写（CC BY-NC 4.0）
"""

from __future__ import annotations

from .bytedance_hr import ByteDanceHrTranscriber, NotePedalModel
from .ensemble_pro import EnsembleProTranscriber, fuse_piano_projects
from .muscriptor_engine import (
    MuScriptorTranscriber,
    get_muscriptor_status,
    test_muscriptor_connectivity,
)

__all__ = [
    "ByteDanceHrTranscriber",
    "EnsembleProTranscriber",
    "MuScriptorTranscriber",
    "NotePedalModel",
    "fuse_piano_projects",
    "get_muscriptor_status",
    "test_muscriptor_connectivity",
]
