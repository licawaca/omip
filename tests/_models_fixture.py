# -*- coding: utf-8 -*-
"""测试辅助：把「模型存放目录」指向临时目录并写入占位权重。

工作台的 ``_require_model`` 会严格检查模型存放目录，未下载时阻止提交并弹提示。
涉及 ``_start_transcribe`` / ``_start_separate`` 的测试需要先调用
``install(tmp)``，结束后用 ``restore(backup)`` 还原 ``config.SETTINGS_PATH``。
"""

from __future__ import annotations

import os
import pathlib

from midi_ai import config

# 相对路径 -> 占位字节数（只需存在且非空）
_FILES: dict[str, tuple[str, int]] = {
    "transkun": ("transkun/2.0.pt", 64),
    "transkun_conf": ("transkun/2.0.conf", 16),
    "aria_amt": ("aria_amt/piano-medium-double-1.0.safetensors", 64),
    "demucs": ("demucs/htdemucs.th", 64),
    "demucs_6s": ("demucs_6s/5c90dfd2-34c22ccb.th", 64),
    "demucs_ft_0": ("demucs_ft/f7e0c4bc-ba3fe64a.th", 64),
    "demucs_ft_1": ("demucs_ft/d12395a8-e57c48e6.th", 64),
    "demucs_ft_2": ("demucs_ft/92cfc3b6-ef3bcb9c.th", 64),
    "demucs_ft_3": ("demucs_ft/04573f0d-f3cf25b2.th", 64),
}


def real_models_dir(project_root: pathlib.Path) -> pathlib.Path:
    """本机真实权重目录。

    统一模型目录（打包态 ``%LOCALAPPDATA%\\MIDI AI Studio\\.cache\\models``）优先；
    可用环境变量 ``MIDI_REAL_MODELS_DIR`` 覆盖；再退回历史暂存目录
    ``src/midi_ai/models``。
    """
    override = os.environ.get("MIDI_REAL_MODELS_DIR")
    if override:
        return pathlib.Path(override).expanduser()
    base = os.environ.get("LOCALAPPDATA")
    if not base:
        base = str(pathlib.Path.home() / "AppData" / "Local")
    local = pathlib.Path(base) / "MIDI AI Studio" / ".cache" / "models"
    if (local / "transkun" / "2.0.pt").is_file():
        return local
    return project_root / "src" / "midi_ai" / "models"


def placeholder_bytes(rel: str, size: int = 64) -> bytes:
    """占位权重内容：``.safetensors`` 生成结构完整的最小文件（通过完整性校验），
    其余格式写 ``size`` 个零字节即可（只需存在且非空）。"""
    if rel.lower().endswith(".safetensors"):
        import json
        import struct

        header = json.dumps(
            {"w": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}
        ).encode("utf-8")
        header += b" " * (-len(header) % 8)
        return struct.pack("<Q", len(header)) + header + b"\0\0\0\0"
    return b"\0" * size


def install(
    root: pathlib.Path,
    real_from: pathlib.Path | None = None,
) -> pathlib.Path:
    """把模型目录指向 ``root/models``，返回原 SETTINGS_PATH。

    ``real_from`` 给需要真实权重的端到端测试用：直接把模型目录指向已 staging 的
    真实权重目录（默认 :func:`real_models_dir`），不复制、不改动其内容。
    """
    backup = config.SETTINGS_PATH
    config.SETTINGS_PATH = root / "settings.json"
    if real_from is not None:
        config.set_model_root_dir(str(real_from))
        return backup
    config.set_model_root_dir(str(root / "models"))
    for rel, size in _FILES.values():
        path = root / "models" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(placeholder_bytes(rel, size))
    return backup


def restore(backup: pathlib.Path) -> None:
    config.SETTINGS_PATH = backup
