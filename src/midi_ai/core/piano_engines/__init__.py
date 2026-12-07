"""v1.0.0 高精度钢琴与多乐器转写引擎包。

包含：
- ``ByteDanceHrTranscriber``：纯 PyTorch 内嵌 ByteDance High-Res（MIT 代码 / CC BY 4.0 权重）
- ``EnsembleProTranscriber``：Transkun 2.0 + Aria-AMT + ByteDance High-Res 极精共识融合
- ``MuScriptorTranscriber``：Kyutai & Mirelo MuScriptor Medium 条件多乐器转写（CC BY-NC 4.0）
"""

from __future__ import annotations

from .bytedance_hr import ByteDanceHrTranscriber, NotePedalModel
from .drum_adtof import AdtofDrumTranscriber
from .ensemble_pro import (
    EnsembleProTranscriber,
    EnsembleUltraTranscriber,
    ensemble_ultra_status,
    fuse_piano_projects,
    select_ultra_muscriptor_member,
)
from .muscriptor_engine import (
    MuScriptorLargeTranscriber,
    MuScriptorTranscriber,
    get_muscriptor_status,
    test_muscriptor_connectivity,
)
from .muscriptor_gguf_engine import (
    MuScriptorGgufTranscriber,
    get_muscriptor_gguf_status,
)
from .vocal_rmvpe import RmvpeVocalTranscriber

__all__ = [
    "AdtofDrumTranscriber",
    "ByteDanceHrTranscriber",
    "EnsembleProTranscriber",
    "EnsembleUltraTranscriber",
    "ensemble_ultra_status",
    "MuScriptorGgufTranscriber",
    "MuScriptorLargeTranscriber",
    "MuScriptorTranscriber",
    "NotePedalModel",
    "RmvpeVocalTranscriber",
    "fuse_piano_projects",
    "select_ultra_muscriptor_member",
    "get_muscriptor_gguf_status",
    "get_muscriptor_status",
    "test_muscriptor_connectivity",
]
