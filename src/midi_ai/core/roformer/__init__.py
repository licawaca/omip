"""纯 PyTorch 内嵌 BS-RoFormer 音源分离模块（MIT）。

无第三方推理封装依赖、无 ``@beartype`` 装饰器，支持：
- 自定义安全 YAML 加载（``!!python/tuple``）；
- STFT / iSTFT 强制 float32 与混合精度隔离；
- PyTorch 2.x 原生 ``F.scaled_dot_product_attention``；
- 6 轨（``bs_roformer_6s``）与 4 轨（``bs_roformer_4s``）模型加载与 OOM 自适应降片/CPU 回退。
"""

from __future__ import annotations

from .bs_roformer import BSRoformer, build_bs_roformer_from_config
from .inference import (
    RoformerBundle,
    load_roformer_bundle,
    separate_with_roformer,
)

__all__ = [
    "BSRoformer",
    "RoformerBundle",
    "build_bs_roformer_from_config",
    "load_roformer_bundle",
    "separate_with_roformer",
]
