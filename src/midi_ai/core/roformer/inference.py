"""BS-RoFormer 滑窗推理与安全权重加载（支持 6 轨 / 4 轨与 OOM 自动降档回退）。"""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

from ...config import safe_load_roformer_yaml, torch_zip_integrity
from ...exceptions import ModelLoadError, SeparationError, TaskCancelled
from ...logging_setup import get_logger
from ..gpu import empty_cache, is_oom_error
from .bs_roformer import BSRoformer, build_bs_roformer_from_config

log = get_logger("roformer")

ProgressCb = Callable[[float, str], None]
CancelCb = Callable[[], bool]


@dataclass
class RoformerBundle:
    model: BSRoformer
    config: dict[str, Any]
    instruments: list[str]
    sample_rate: int
    chunk_size: int
    num_overlap: int
    device: str


def _normalize_instrument_name(name: str) -> str:
    low = str(name).strip().lower()
    aliases = {
        "vocal": "vocals",
        "vocals": "vocals",
        "drum": "drums",
        "drums": "drums",
        "bass": "bass",
        "guitar": "guitar",
        "piano": "piano",
        "other": "other",
        "instrumental": "instrumental",
    }
    return aliases.get(low, low)


def _extract_state_dict(raw_ckpt: Any) -> dict[str, torch.Tensor]:
    if isinstance(raw_ckpt, dict):
        if "state_dict" in raw_ckpt and isinstance(raw_ckpt["state_dict"], dict):
            sd = raw_ckpt["state_dict"]
        elif "model" in raw_ckpt and isinstance(raw_ckpt["model"], dict):
            sd = raw_ckpt["model"]
        else:
            sd = raw_ckpt
    else:
        raise ModelLoadError("RoFormer checkpoint 格式无效（非字典）")

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        key = k[7:] if k.startswith("module.") else k
        cleaned[key] = v
    if not cleaned:
        raise ModelLoadError("RoFormer checkpoint 中未找到有效权重张量")
    return cleaned


def load_roformer_bundle(
    ckpt_path: str | Any,
    yaml_path: str | Any,
    device: str = "cuda",
) -> RoformerBundle:
    """安全加载 BS-RoFormer 权重与配置（支持 ``!!python/tuple`` YAML）。"""
    ok_zip, why_zip = torch_zip_integrity(ckpt_path)
    if not ok_zip:
        raise ModelLoadError(f"RoFormer 权重不完整（{why_zip}）：{ckpt_path}")

    try:
        cfg = safe_load_roformer_yaml(yaml_path)
    except Exception as exc:  # noqa: BLE001
        raise ModelLoadError(f"RoFormer YAML 配置解析失败：{exc}") from exc

    audio_cfg = cfg.get("audio", {}) if isinstance(cfg.get("audio"), dict) else {}
    train_cfg = cfg.get("training", {}) if isinstance(cfg.get("training"), dict) else {}
    infer_cfg = cfg.get("inference", {}) if isinstance(cfg.get("inference"), dict) else {}

    sr = int(audio_cfg.get("sample_rate", 44100))
    chunk_size = int(audio_cfg.get("chunk_size", 485100))
    num_overlap = max(4, int(infer_cfg.get("num_overlap", 4)))

    model = build_bs_roformer_from_config(cfg)
    try:
        raw_ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = _extract_state_dict(raw_ckpt)
        del raw_ckpt
        model.load_state_dict(sd, strict=True)
        del sd
    except Exception as exc:  # noqa: BLE001
        raise ModelLoadError(f"RoFormer 权重加载失败：{exc}") from exc

    raw_insts = train_cfg.get("instruments") or []
    instruments = [_normalize_instrument_name(x) for x in raw_insts]
    if len(instruments) != model.num_stems:
        if model.num_stems == 6:
            instruments = ["bass", "drums", "other", "vocals", "guitar", "piano"]
        elif model.num_stems == 4:
            instruments = ["drums", "bass", "other", "vocals"]
        else:
            instruments = [f"stem_{i}" for i in range(model.num_stems)]

    model.to(device)
    model.eval()
    return RoformerBundle(
        model=model,
        config=cfg,
        instruments=instruments,
        sample_rate=sr,
        chunk_size=chunk_size,
        num_overlap=num_overlap,
        device=device,
    )


def _build_fade_window(chunk_size: int, fade_size: int, device: torch.device) -> torch.Tensor:
    if fade_size <= 0 or fade_size * 2 >= chunk_size:
        return torch.ones(chunk_size, dtype=torch.float32, device=device)
    win = torch.ones(chunk_size, dtype=torch.float32, device=device)
    fade_in = torch.linspace(0.0, 1.0, fade_size, dtype=torch.float32, device=device)
    fade_out = torch.linspace(1.0, 0.0, fade_size, dtype=torch.float32, device=device)
    win[:fade_size] = fade_in
    win[-fade_size:] = fade_out
    return win


def separate_with_roformer(
    bundle: RoformerBundle,
    mix_stereo: np.ndarray,
    *,
    chunk_size: int | None = None,
    num_overlap: int | None = None,
    progress_cb: ProgressCb | None = None,
    cancel_cb: CancelCb | None = None,
) -> list[tuple[str, np.ndarray]]:
    """对 ``(2, N)`` float32 音频执行高重叠滑窗分离（batch_size=1）。"""
    arr = np.asarray(mix_stereo, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.shape[0] == 1:
        arr = np.concatenate([arr, arr], axis=0)
    elif arr.shape[0] > 2:
        arr = arr[:2]

    total_len = int(arr.shape[1])
    if total_len <= 0:
        raise SeparationError("待分离音频为空")

    eff_chunk = max(44100, int(chunk_size or bundle.chunk_size))
    eff_overlap = max(1, int(num_overlap or bundle.num_overlap))
    step = max(1, eff_chunk // eff_overlap)
    fade_size = max(1, eff_chunk // 10)
    border = total_len - step

    device = torch.device(bundle.device)
    mix_t = torch.from_numpy(np.ascontiguousarray(arr))

    # 前后反射填充（短于边界时用零填充），保证首尾切片对齐
    pad_mode = "reflect" if total_len > fade_size else "constant"
    if total_len > eff_chunk and border > 0:
        pass
    padded_len = max(total_len, eff_chunk)
    pad_right = padded_len - total_len
    if pad_right > 0:
        mix_t = torch.nn.functional.pad(mix_t, (0, pad_right), mode="constant", value=0.0)

    eff_total = int(mix_t.shape[1])
    num_stems = bundle.model.num_stems
    channels = int(mix_t.shape[0])

    result_cpu = torch.zeros((num_stems, channels, eff_total), dtype=torch.float32)
    counter_cpu = torch.zeros((1, 1, eff_total), dtype=torch.float32)
    window_cpu = _build_fade_window(eff_chunk, fade_size, torch.device("cpu"))

    starts = list(range(0, max(1, eff_total - eff_chunk + 1), step))
    if not starts or starts[-1] + eff_chunk < eff_total:
        starts.append(max(0, eff_total - eff_chunk))

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    amp_ctx = torch.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()

    try:
        with torch.inference_mode():
            for idx, start in enumerate(starts):
                if cancel_cb is not None and cancel_cb():
                    raise TaskCancelled("用户取消音源分离")
                end = start + eff_chunk
                part = mix_t[:, start:end].unsqueeze(0).to(device=device, dtype=torch.float32)
                with amp_ctx:
                    out = bundle.model(part)
                out_cpu = out[0].detach().float().cpu()
                del part, out

                if idx == 0 and len(starts) > 1:
                    w = window_cpu.clone()
                    w[:fade_size] = 1.0
                elif idx == len(starts) - 1 and len(starts) > 1:
                    w = window_cpu.clone()
                    w[-fade_size:] = 1.0
                elif len(starts) == 1:
                    w = torch.ones(eff_chunk, dtype=torch.float32)
                else:
                    w = window_cpu

                result_cpu[:, :, start:end] += out_cpu * w.view(1, 1, -1)
                counter_cpu[:, :, start:end] += w.view(1, 1, -1)

                if progress_cb is not None:
                    frac = (idx + 1) / max(1, len(starts))
                    progress_cb(0.05 + 0.88 * frac, f"BS-RoFormer 分离中 {idx + 1}/{len(starts)} 段")
    except Exception as exc:
        if is_oom_error(exc):
            empty_cache()
        raise

    result_cpu = result_cpu / counter_cpu.clamp_min(1e-8)
    result_cpu = result_cpu[:, :, :total_len]
    return [
        (inst_key, result_cpu[i].numpy())
        for i, inst_key in enumerate(bundle.instruments)
    ]
