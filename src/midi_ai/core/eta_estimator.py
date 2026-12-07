"""任务耗时区间预估与本地真实运行耗时自动校准。"""

from __future__ import annotations

import json
import os
import pathlib
import threading
from typing import Any

from ..config import user_data_dir

_CAL_LOCK = threading.Lock()
_CAL_SCHEMA_VERSION = 1

# 基准墙钟倍率（wall_sec / audio_sec），覆盖不同硬件档位。
# 对 180 秒（3 分钟）歌曲来说，RTF = 0.25 约等于 45 秒。
BASE_RTF_TABLE: dict[str, dict[str, float]] = {
    # ── 音源分离与预处理 ──
    "demucs": {
        "cuda_8g": 0.05,
        "cuda_6g": 0.07,
        "cuda_4g": 0.11,
        "rocm": 0.11,
        "xpu": 0.14,
        "cpu": 0.85,
    },
    "demucs_ft": {
        "cuda_8g": 0.12,
        "cuda_6g": 0.16,
        "cuda_4g": 0.26,
        "rocm": 0.24,
        "xpu": 0.30,
        "cpu": 2.10,
    },
    "bs_roformer_4s": {
        "cuda_8g": 0.14,
        "cuda_6g": 0.20,
        "cuda_4g": 0.34,
        "rocm": 0.30,
        "xpu": 0.38,
        "cpu": 3.40,
    },
    "bs_roformer_6s": {
        "cuda_8g": 0.18,
        "cuda_6g": 0.26,
        "cuda_4g": 0.44,
        "rocm": 0.38,
        "xpu": 0.48,
        "cpu": 4.20,
    },
    "bs_roformer_vocals": {
        "cuda_8g": 0.16,
        "cuda_6g": 0.22,
        "cuda_4g": 0.38,
        "rocm": 0.34,
        "xpu": 0.42,
        "cpu": 3.80,
    },
    "bs_roformer_hyperace": {
        "cuda_8g": 0.19,
        "cuda_6g": 0.27,
        "cuda_4g": 0.46,
        "rocm": 0.40,
        "xpu": 0.50,
        "cpu": 4.40,
    },
    "bs_roformer_resurrection": {
        "cuda_8g": 0.19,
        "cuda_6g": 0.27,
        "cuda_4g": 0.46,
        "rocm": 0.40,
        "xpu": 0.50,
        "cpu": 4.40,
    },
    "bs_roformer_revive2": {
        "cuda_8g": 0.18,
        "cuda_6g": 0.25,
        "cuda_4g": 0.42,
        "rocm": 0.36,
        "xpu": 0.45,
        "cpu": 4.00,
    },
    "bs_roformer_hyperace_2stage": {
        "cuda_8g": 0.36,
        "cuda_6g": 0.52,
        "cuda_4g": 0.88,
        "rocm": 0.76,
        "xpu": 0.96,
        "cpu": 8.40,
    },
    "bs_roformer_resurrection_2stage": {
        "cuda_8g": 0.36,
        "cuda_6g": 0.52,
        "cuda_4g": 0.88,
        "rocm": 0.76,
        "xpu": 0.96,
        "cpu": 8.40,
    },
    "bs_roformer_sw_2stage": {
        "cuda_8g": 0.33,
        "cuda_6g": 0.48,
        "cuda_4g": 0.80,
        "rocm": 0.70,
        "xpu": 0.88,
        "cpu": 7.80,
    },
    "dereverb_mel_band_roformer": {
        "cuda_8g": 0.16,
        "cuda_6g": 0.23,
        "cuda_4g": 0.38,
        "rocm": 0.34,
        "xpu": 0.42,
        "cpu": 3.80,
    },
    # ── 钢琴与多乐器转写 ──
    "transkun": {
        "cuda_8g": 0.06,
        "cuda_6g": 0.08,
        "cuda_4g": 0.12,
        "rocm": 0.12,
        "xpu": 0.16,
        "cpu": 0.65,
    },
    "bytedance_hr": {
        "cuda_8g": 0.05,
        "cuda_6g": 0.07,
        "cuda_4g": 0.11,
        "rocm": 0.11,
        "xpu": 0.15,
        "cpu": 0.75,
    },
    "aria_amt": {
        "cuda_8g": 0.16,
        "cuda_6g": 0.24,
        "cuda_4g": 0.38,
        "rocm": 0.36,
        "xpu": 0.48,
        "cpu": 2.90,
    },
    "ensemble_pro": {
        "cuda_8g": 0.28,
        "cuda_6g": 0.40,
        "cuda_4g": 0.62,
        "rocm": 0.58,
        "xpu": 0.78,
        "cpu": 4.30,
    },
    "ensemble_ultra": {
        "cuda_8g": 0.52,
        "cuda_6g": 0.75,
        "cuda_4g": 1.25,
        "rocm": 1.15,
        "xpu": 1.45,
        "cpu": 9.80,
    },
    "muscriptor_medium": {
        "cuda_8g": 0.26,
        "cuda_6g": 0.40,
        "cuda_4g": 0.75,
        "rocm": 0.70,
        "xpu": 0.90,
        "cpu": 5.80,
    },
    "muscriptor_large": {
        "cuda_8g": 0.55,
        "cuda_6g": 1.10,
        "cuda_4g": 2.40,
        "rocm": 1.90,
        "xpu": 2.40,
        "cpu": 14.00,
    },
    "muscriptor_gguf": {
        "cuda_8g": 0.18,
        "cuda_6g": 0.26,
        "cuda_4g": 0.40,
        "rocm": 0.35,
        "xpu": 0.42,
        "vulkan": 0.45,
        "cpu": 3.40,
    },
    "muscriptor_gguf_small": {
        "cuda_8g": 0.11,
        "cuda_6g": 0.16,
        "cuda_4g": 0.24,
        "rocm": 0.22,
        "xpu": 0.26,
        "vulkan": 0.28,
        "cpu": 1.85,
    },
    "muscriptor_gguf_medium": {
        "cuda_8g": 0.18,
        "cuda_6g": 0.26,
        "cuda_4g": 0.40,
        "rocm": 0.35,
        "xpu": 0.42,
        "vulkan": 0.45,
        "cpu": 3.40,
    },
    "muscriptor_gguf_large": {
        "cuda_8g": 0.34,
        "cuda_6g": 0.54,
        "cuda_4g": 0.90,
        "rocm": 0.78,
        "xpu": 0.92,
        "vulkan": 0.95,
        "cpu": 7.60,
    },
    "vocal_rmvpe": {
        "cuda_8g": 0.04,
        "cuda_6g": 0.06,
        "cuda_4g": 0.09,
        "rocm": 0.09,
        "xpu": 0.12,
        "cpu": 0.50,
    },
    "drum_adtof": {
        "cuda_8g": 0.04,
        "cuda_6g": 0.06,
        "cuda_4g": 0.09,
        "rocm": 0.09,
        "xpu": 0.12,
        "cpu": 0.45,
    },
}


def get_device_bucket(gpu_info: dict[str, Any] | None) -> str:
    """根据硬件探测字典映射到基准耗时档位标识。"""
    if not isinstance(gpu_info, dict):
        return "cpu"
    tier_raw = gpu_info.get("tier")
    tier_str = (
        str(tier_raw.get("tier") or "cpu").lower()
        if isinstance(tier_raw, dict)
        else str(tier_raw or "cpu").lower()
    )
    available = bool(gpu_info.get("available"))
    backend = str(
        gpu_info.get("backend")
        or (tier_raw.get("backend") if isinstance(tier_raw, dict) else "cpu")
        or "cpu"
    ).lower()
    if available and backend != "cpu":
        if backend == "rocm":
            return "rocm"
        if backend == "xpu":
            return "xpu"
        if tier_str == "8g":
            return "cuda_8g"
        if tier_str == "6g":
            return "cuda_6g"
        if tier_str == "4g":
            return "cuda_4g"
    if gpu_info.get("vulkan_available"):
        return "vulkan"
    return "cpu"


def _calibration_file_path(path: pathlib.Path | None = None) -> pathlib.Path:
    if path is not None:
        return pathlib.Path(path)
    return user_data_dir() / "eta_calibration.json"


def _empty_calibration() -> dict[str, Any]:
    return {"version": _CAL_SCHEMA_VERSION, "samples": {}}


def load_eta_calibration(path: pathlib.Path | None = None) -> dict[str, dict[str, Any]]:
    """读取本机自动校准倍速表：``{ "<model>::<bucket>": { "rtf": float, "count": int } }``。"""
    cal_path = _calibration_file_path(path)
    with _CAL_LOCK:
        if not cal_path.is_file():
            return {}
        try:
            raw = json.loads(cal_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        samples = raw.get("samples") if isinstance(raw, dict) else None
        if not isinstance(samples, dict):
            return {}
        out: dict[str, dict[str, Any]] = {}
        for k, v in samples.items():
            if not isinstance(k, str) or not isinstance(v, dict):
                continue
            try:
                rtf = float(v.get("rtf", 0.0))
                cnt = int(v.get("count", 0))
            except (TypeError, ValueError):
                continue
            if 0.005 <= rtf <= 60.0 and cnt > 0:
                out[k] = {"rtf": round(rtf, 4), "count": cnt}
        return out


def record_eta_sample(
    model_key: str,
    device_bucket: str,
    elapsed_sec: float,
    audio_duration_sec: float,
    *,
    path: pathlib.Path | None = None,
) -> dict[str, Any] | None:
    """用指数滑动平均（EMA alpha=0.35）记录一次真实耗时倍率并原子写盘（短音频片段不参与整曲校准）。"""
    if not model_key or audio_duration_sec < 15.0 or elapsed_sec < 0.1:
        return None
    eff_bucket = effective_bucket_for_model(model_key, device_bucket)
    observed_rtf = float(elapsed_sec) / float(audio_duration_sec)
    if not (0.005 <= observed_rtf <= 60.0):
        return None

    cal_path = _calibration_file_path(path)
    entry_key = f"{model_key}::{eff_bucket}"
    with _CAL_LOCK:
        data = _empty_calibration()
        if cal_path.is_file():
            try:
                loaded = json.loads(cal_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("samples"), dict):
                    data["samples"] = dict(loaded["samples"])
            except (OSError, ValueError):
                pass
        prev = data["samples"].get(entry_key)
        if isinstance(prev, dict) and float(prev.get("rtf", 0.0)) > 0:
            prev_rtf = float(prev["rtf"])
            prev_cnt = int(prev.get("count", 0))
            alpha = 0.35
            new_rtf = prev_rtf * (1.0 - alpha) + observed_rtf * alpha
            new_cnt = prev_cnt + 1
        else:
            new_rtf = observed_rtf
            new_cnt = 1
        record = {"rtf": round(new_rtf, 4), "count": new_cnt}
        data["samples"][entry_key] = record

        tmp_path = cal_path.with_name(f".{cal_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            cal_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp_path, cal_path)
        except OSError:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        return record


def effective_bucket_for_model(model_key: str, device_bucket: str) -> str:
    """仅有 GGUF 模型真正走 Vulkan，其它 PyTorch 模型在 vulkan 档位下按 CPU 估算。"""
    b = (device_bucket or "cpu").lower()
    if b == "vulkan" and not (model_key or "").startswith("muscriptor_gguf"):
        return "cpu"
    return b


def base_rtf_for_model(model_key: str, device_bucket: str) -> float:
    eff_bucket = effective_bucket_for_model(model_key, device_bucket)
    row = BASE_RTF_TABLE.get(model_key)
    if row is None:
        return 0.25 if eff_bucket != "cpu" else 1.8
    if eff_bucket in row:
        return float(row[eff_bucket])
    return float(row.get("cpu", 1.8))


def estimate_duration_range(
    model_key: str,
    audio_duration_sec: float,
    device_bucket: str,
    *,
    dereverb: bool = False,
    low_vram_safe: bool = False,
    calibration: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """返回诚实的耗时预估区间（秒）及是否已使用本机历史耗时校准。"""
    dur = max(1.0, float(audio_duration_sec or 0.0))
    eff_bucket = effective_bucket_for_model(model_key, device_bucket)
    cal_map = calibration if calibration is not None else load_eta_calibration()
    cal_key = f"{model_key}::{eff_bucket}"
    cal_entry = cal_map.get(cal_key) if isinstance(cal_map, dict) else None
    calibrated = isinstance(cal_entry, dict) and int(cal_entry.get("count", 0)) >= 1

    rtf = float(cal_entry["rtf"]) if calibrated else base_rtf_for_model(model_key, eff_bucket)
    overhead = 3.0 if eff_bucket != "cpu" else 4.0

    # 去混响预处理与低显存安全小切片叠加耗时
    extra_rtf = 0.0
    if dereverb:
        dr_key = f"dereverb_mel_band_roformer::{effective_bucket_for_model('dereverb_mel_band_roformer', device_bucket)}"
        dr_cal = cal_map.get(dr_key) if isinstance(cal_map, dict) else None
        extra_rtf += (
            float(dr_cal["rtf"])
            if isinstance(dr_cal, dict) and int(dr_cal.get("count", 0)) >= 1
            else base_rtf_for_model("dereverb_mel_band_roformer", device_bucket)
        )
        overhead += 2.0

    safe_mul = 1.25 if low_vram_safe else 1.0
    center = (dur * (rtf + extra_rtf) * safe_mul) + overhead
    lo_mul, hi_mul = (0.85, 1.20) if calibrated else (0.75, 1.35)
    min_sec = max(2, int(round(center * lo_mul)))
    max_sec = max(min_sec + 2, int(round(center * hi_mul)))
    return {
        "min_sec": min_sec,
        "max_sec": max_sec,
        "calibrated": bool(calibrated),
    }
