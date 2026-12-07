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
from ..gpu import empty_cache, gpu_autocast, gpu_bf16_supported, gpu_stats, is_gpu_device, is_oom_error
from .bs_roformer import BSRoformer, build_bs_roformer_from_config
from .mel_band_roformer import MelBandRoformer, build_mel_band_roformer_from_config

log = get_logger("roformer")

ProgressCb = Callable[[float, str], None]
CancelCb = Callable[[], bool]


@dataclass
class RoformerBundle:
    model: BSRoformer | MelBandRoformer
    config: dict[str, Any]
    instruments: list[str]
    sample_rate: int
    chunk_size: int
    num_overlap: int
    device: str
    emit_residual_instrumental: bool = False
    residual_instrument: str | None = None
    arch: str = "bs_roformer"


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
        "instrument": "instrumental",
        "instrum": "instrumental",
        "inst": "instrumental",
        "accompaniment": "instrumental",
        "music": "instrumental",
        "noreverb": "noreverb",
        "no_reverb": "noreverb",
        "dry": "noreverb",
        "reverb": "reverb",
        "wet": "reverb",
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


def _infer_single_stem_pair(raw_insts: list[str], target_raw: str | None) -> tuple[str, str]:
    """为 1-stem 模型规范化 (主输出轨名, 残差伴随轨名)。"""
    target_inst = _normalize_instrument_name(target_raw or (raw_insts[0] if raw_insts else "vocals"))
    if target_inst == "other" and "vocals" in raw_insts:
        return "instrumental", "vocals"
    if target_inst == "vocals":
        return "vocals", "instrumental"
    if target_inst == "instrumental":
        return "instrumental", "vocals"
    if target_inst == "noreverb":
        return "noreverb", "reverb"
    for cand in raw_insts:
        if cand != target_inst:
            return target_inst, ("vocals" if target_inst == "other" else cand)
    return target_inst, "instrumental"


def load_roformer_bundle(
    ckpt_path: str | Any,
    yaml_path: str | Any,
    device: str = "cuda",
    *,
    arch: str = "auto",
) -> RoformerBundle:
    """安全加载 BS-RoFormer / HyperACE / Mel-Band RoFormer 权重与配置。"""
    ok_zip, why_zip = torch_zip_integrity(ckpt_path)
    if not ok_zip:
        raise ModelLoadError(f"RoFormer 权重不完整（{why_zip}）：{ckpt_path}")

    try:
        cfg = safe_load_roformer_yaml(yaml_path)
    except Exception as exc:  # noqa: BLE001
        raise ModelLoadError(f"RoFormer YAML 配置解析失败：{exc}") from exc

    audio_cfg = cfg.get("audio", {}) if isinstance(cfg.get("audio"), dict) else {}
    model_cfg = cfg.get("model", {}) if isinstance(cfg.get("model"), dict) else {}
    train_cfg = cfg.get("training", {}) if isinstance(cfg.get("training"), dict) else {}
    infer_cfg = cfg.get("inference", {}) if isinstance(cfg.get("inference"), dict) else {}

    sr = int(audio_cfg.get("sample_rate", 44100))
    chunk_size = int(audio_cfg.get("chunk_size", 485100))
    num_overlap = max(4, int(infer_cfg.get("num_overlap", 4)))

    try:
        raw_ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = _extract_state_dict(raw_ckpt)
        del raw_ckpt
    except Exception as exc:  # noqa: BLE001
        raise ModelLoadError(f"RoFormer 权重读取失败：{exc}") from exc

    req_arch = (arch or "auto").strip().lower()
    is_mel = req_arch == "mel_band_roformer" or (
        req_arch == "auto" and "num_bands" in model_cfg and "freqs_per_bands" not in model_cfg
    )
    if is_mel:
        resolved_arch = "mel_band_roformer"
        model: BSRoformer | MelBandRoformer = build_mel_band_roformer_from_config(cfg)
    else:
        use_hyperace = req_arch == "bs_roformer_hyperace" or any(".segm." in k for k in sd)
        resolved_arch = "bs_roformer_hyperace" if use_hyperace else "bs_roformer"
        model = build_bs_roformer_from_config(cfg, use_hyperace=use_hyperace)

    try:
        model.load_state_dict(sd, strict=True)
        del sd
    except Exception as exc:  # noqa: BLE001
        raise ModelLoadError(f"RoFormer 权重加载失败（{resolved_arch}）：{exc}") from exc

    raw_insts = [_normalize_instrument_name(x) for x in (train_cfg.get("instruments") or [])]
    instruments = list(raw_insts)
    emit_residual_instrumental = False
    residual_instrument: str | None = None
    if model.num_stems == 1:
        primary_inst, residual_inst = _infer_single_stem_pair(
            raw_insts, train_cfg.get("target_instrument")
        )
        instruments = [primary_inst]
        emit_residual_instrumental = True
        residual_instrument = residual_inst
    elif len(instruments) != model.num_stems:
        if model.num_stems == 6:
            instruments = ["bass", "drums", "other", "vocals", "guitar", "piano"]
        elif model.num_stems == 4:
            instruments = ["drums", "bass", "other", "vocals"]
        else:
            instruments = [f"stem_{i}" for i in range(model.num_stems)]

    if is_gpu_device(device) and chunk_size > 485100:
        try:
            st = gpu_stats()
            if st.available and 0 < st.total_mib <= 9216:
                log.info(
                    "8GB 显存防护（%s）：将 RoFormer chunk_size 从 %d 封顶为 485100",
                    resolved_arch,
                    chunk_size,
                )
                chunk_size = 485100
        except Exception:  # noqa: BLE001
            chunk_size = 485100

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
        emit_residual_instrumental=emit_residual_instrumental,
        residual_instrument=residual_instrument,
        arch=resolved_arch,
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

    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if gpu_bf16_supported(device) else torch.float16
        amp_ctx = gpu_autocast(device, dtype=amp_dtype)
    elif device.type == "xpu" and gpu_bf16_supported(device):
        # Intel XPU 下若不支持 bf16 则直接跑稳健 FP32（avoid float16 oneMKL FFT crash）
        amp_ctx = gpu_autocast(device, dtype=torch.bfloat16)
    else:
        amp_ctx = nullcontext()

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
                    stage_prefix = (
                        "Mel-Band 去混响中"
                        if bundle.arch == "mel_band_roformer"
                        else "BS-RoFormer HyperACE 分离中"
                        if bundle.arch == "bs_roformer_hyperace"
                        else "BS-RoFormer 分离中"
                    )
                    progress_cb(0.05 + 0.88 * frac, f"{stage_prefix} {idx + 1}/{len(starts)} 段")
    except Exception as exc:
        if is_oom_error(exc):
            empty_cache()
        raise

    result_cpu = result_cpu / counter_cpu.clamp_min(1e-8)
    result_cpu = result_cpu[:, :, :total_len]
    out_tracks = [
        (inst_key, result_cpu[i].numpy())
        for i, inst_key in enumerate(bundle.instruments)
    ]
    if bundle.emit_residual_instrumental and len(out_tracks) == 1:
        primary_key, primary_arr = out_tracks[0]
        res_key = bundle.residual_instrument or (
            "vocals" if primary_key == "instrumental" else "instrumental"
        )
        residual = (arr[:, :total_len] - primary_arr).astype(np.float32, copy=False)
        out_tracks.append((res_key, residual))
    return out_tracks
