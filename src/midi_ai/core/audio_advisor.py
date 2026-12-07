"""导入曲目 ~1 秒轻量声学体检 + 结合硬件与曲风的 AI 双轨方案推荐。"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import threading
from typing import Any

import numpy as np

from ..config import CACHE_DIR
from ..logging_setup import get_logger
from .audio import decode_float

log = get_logger("audio_advisor")

ADVISOR_SCHEMA_VERSION = 5

_ALL_READY_CHECK_KEYS: dict[str, tuple[str, ...]] = {
    "demucs": ("demucs",),
    "demucs_ft": ("demucs_ft",),
    "bs_roformer_6s": ("bs_roformer_6s",),
    "bs_roformer_4s": ("bs_roformer_4s",),
    "bs_roformer_hyperace_2stage": ("bs_roformer_hyperace", "bs_roformer_6s"),
    "bs_roformer_resurrection_2stage": ("bs_roformer_resurrection", "bs_roformer_6s"),
    "bs_roformer_sw_2stage": ("bs_roformer_vocals", "bs_roformer_6s"),
    "dereverb_mel_band_roformer": ("dereverb_mel_band_roformer",),
    "transkun": ("transkun",),
    "bytedance_hr": ("bytedance_hr",),
    "aria_amt": ("aria_amt",),
    "ensemble_pro": ("transkun", "aria_amt", "bytedance_hr"),
    "ensemble_ultra": ("transkun", "aria_amt", "bytedance_hr"),
    "muscriptor_medium": ("muscriptor_medium",),
    "muscriptor_large": ("muscriptor_large",),
    "muscriptor_gguf": ("muscriptor_gguf_medium",),
    "muscriptor_gguf_small": ("muscriptor_gguf_small",),
    "muscriptor_gguf_medium": ("muscriptor_gguf_medium",),
    "muscriptor_gguf_large": ("muscriptor_gguf_large",),
}


def _advisor_cache_path(audio_path: pathlib.Path) -> pathlib.Path | None:
    try:
        st = audio_path.stat()
        sig = f"{ADVISOR_SCHEMA_VERSION}:{audio_path.resolve()}:{st.st_size}:{int(st.st_mtime_ns)}"
    except OSError:
        return None
    digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:24]
    return CACHE_DIR / "audio_advisor" / f"{digest}.json"


def _sample_representative_windows(arr: np.ndarray, sr: int, max_win_sec: float = 5.0) -> np.ndarray:
    """从整曲抽取最多 5 段 5 秒代表窗口（15%、35%、55%、72%、88%），防止前/尾奏短时独奏掩盖中段伴奏。"""
    win_samples = int(max(sr * 2, round(max_win_sec * sr)))
    total = int(arr.shape[0])
    if total <= int(win_samples * 5.1):
        return arr
    chunks: list[np.ndarray] = []
    for ratio in (0.15, 0.35, 0.55, 0.72, 0.88):
        center = int(total * ratio)
        start = max(0, min(total - win_samples, center - win_samples // 2))
        chunks.append(arr[start : start + win_samples])
    return np.concatenate(chunks, axis=0)


def diagnose_audio_for_recommendation(
    audio_path: str | pathlib.Path,
    *,
    use_cache: bool = True,
) -> dict[str, Any]:
    """抽样计算轻量声学指标并判别曲风场景：

    - ``solo_piano``: 纯钢琴独奏 / 无鼓无人声原声器乐
    - ``live_reverb``: 大混响现场 / 厅堂录制
    - ``dense_vocal_mix``: 人声重压 / 伴奏密集厚混音
    - ``pop_mix``: 常规流行 / 动漫多乐器混音
    """
    src = pathlib.Path(audio_path)
    if not src.is_file():
        raise FileNotFoundError(f"音频不存在：{src}")

    cache_file = _advisor_cache_path(src) if use_cache else None
    if cache_file is not None and cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("version") == ADVISOR_SCHEMA_VERSION and cached.get("scene"):
                return cached
        except (OSError, ValueError):
            pass

    target_sr = 22050
    y, actual_sr = decode_float(src, sample_rate=target_sr, channels=1)
    arr = np.asarray(y, dtype=np.float32).reshape(-1)
    sr = int(actual_sr or target_sr)
    if arr.size < sr // 2:
        result = {
            "version": ADVISOR_SCHEMA_VERSION,
            "scene": "solo_piano",
            "confidence": 0.55,
            "reason_code": "short_or_silent",
            "features": {
                "percussive_ratio": 0.0,
                "vocal_mid_ratio": 0.0,
                "reverb_tail_score": 0.0,
                "sub_bass_ratio": 0.0,
                "deep_sub_ratio": 0.0,
                "floor_ratio": 0.0,
                "spectral_flatness_p90": 0.0,
            },
        }
        return result

    seg = _sample_representative_windows(arr, sr)
    rms_peak = float(np.max(np.abs(seg))) if seg.size else 0.0
    if rms_peak > 1e-6:
        seg = seg / rms_peak

    percussive_ratio = 0.0
    vocal_mid_ratio = 0.0
    reverb_tail_score = 0.0
    sub_bass_ratio = 0.0
    deep_sub_ratio = 0.0
    floor_ratio = 0.0
    spectral_flatness_p90 = 0.0

    try:
        import librosa  # noqa: PLC0415

        n_fft = 2048
        hop = 512
        stft = librosa.stft(seg, n_fft=n_fft, hop_length=hop)
        mag = np.abs(stft)
        power = mag * mag
        total_power = float(np.sum(power)) + 1e-9

        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        sub_mask = freqs < 110.0
        deep_sub_mask = freqs < 80.0
        vocal_mask = (freqs >= 300.0) & (freqs <= 3200.0)
        sub_bass_ratio = float(np.sum(power[sub_mask, :]) / total_power)
        deep_sub_ratio = float(np.sum(power[deep_sub_mask, :]) / total_power)
        vocal_mid_ratio = float(np.sum(power[vocal_mask, :]) / total_power)

        flat_frames = librosa.feature.spectral_flatness(S=mag)[0]
        if flat_frames.size:
            spectral_flatness_p90 = float(np.percentile(flat_frames, 90))

        # HPSS 区分打击乐瞬态与持续谐波
        harm_spec, perc_spec = librosa.decompose.hpss(mag, margin=(1.4, 2.2))
        h_e = float(np.sum(harm_spec * harm_spec))
        p_e = float(np.sum(perc_spec * perc_spec))
        percussive_ratio = float(p_e / max(h_e + p_e, 1e-9))

        # 帧 RMS：看休止/间隙是否仍充斥高混响底噪（以及持续衰减平缓度）
        frame_rms = librosa.feature.rms(S=mag)[0]
        active = frame_rms[frame_rms > float(np.max(frame_rms)) * 0.02]
        if active.size >= 16:
            p15 = float(np.percentile(active, 15))
            p90 = float(np.percentile(active, 90))
            floor_ratio = p15 / max(p90, 1e-6)
            # 相邻帧能量连续拖尾比例
            smooth_diff = np.abs(np.diff(active))
            steadiness = 1.0 - min(1.0, float(np.mean(smooth_diff)) / max(float(np.mean(active)), 1e-6))
            reverb_tail_score = float(min(1.0, 0.65 * floor_ratio + 0.35 * max(0.0, steadiness - 0.55)))
    except Exception as exc:  # noqa: BLE001
        log.debug("librosa 快诊回退轻量 numpy 频谱分析：%s", exc)
        frame_len = 1024
        n_frames = max(1, seg.size // frame_len)
        mat = seg[: n_frames * frame_len].reshape((n_frames, frame_len))
        spec = np.abs(np.fft.rfft(mat * np.hanning(frame_len), axis=1))
        power = spec * spec
        freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)
        tot = float(np.sum(power)) + 1e-9
        sub_bass_ratio = float(np.sum(power[:, freqs < 110.0]) / tot)
        deep_sub_ratio = float(np.sum(power[:, freqs < 80.0]) / tot)
        vocal_mid_ratio = float(np.sum(power[:, (freqs >= 300.0) & (freqs <= 3200.0)]) / tot)
        frame_rms = np.sqrt(np.mean(mat * mat, axis=1))
        flux = np.maximum(0.0, np.diff(frame_rms))
        percussive_ratio = float(min(1.0, np.sum(flux) / max(float(np.sum(frame_rms)), 1e-6) * 1.4))
        p15 = float(np.percentile(frame_rms, 15))
        p90 = float(np.percentile(frame_rms, 90))
        floor_ratio = p15 / max(p90, 1e-6)
        reverb_tail_score = float(min(1.0, floor_ratio))
        geom = np.exp(np.mean(np.log(np.maximum(spec, 1e-9)), axis=1))
        arith = np.maximum(np.mean(spec, axis=1), 1e-9)
        spectral_flatness_p90 = float(np.percentile(geom / arith, 90))

    # 综合场景判别（优先级：大混响 -> 严格纯钢琴独奏 -> 厚混音重人声 -> 流行/伴奏混音）
    is_live_reverb = (
        reverb_tail_score >= 0.62
        or (reverb_tail_score >= 0.44 and percussive_ratio < 0.28 and sub_bass_ratio < 0.16)
    )
    is_clean_solo = (
        percussive_ratio < 0.12
        and sub_bass_ratio < 0.10
        and deep_sub_ratio < 0.035
        and reverb_tail_score < 0.35
        and floor_ratio < 0.27
        and (
            spectral_flatness_p90 < 0.0015
            or (sub_bass_ratio < 0.07 and deep_sub_ratio < 0.015 and floor_ratio < 0.26)
        )
    )
    if is_live_reverb:
        scene = "live_reverb"
        confidence = round(min(0.95, 0.64 + (reverb_tail_score - 0.44) * 0.6), 2)
        reason_code = "heavy_reverb_tail"
    elif is_clean_solo:
        scene = "solo_piano"
        confidence = round(min(0.94, 0.72 + (0.12 - percussive_ratio) * 0.8), 2)
        reason_code = "clean_harmonic_solo"
    elif vocal_mid_ratio >= 0.46 and (
        percussive_ratio >= 0.16
        or sub_bass_ratio >= 0.22
        or (sub_bass_ratio >= 0.14 and spectral_flatness_p90 >= 0.015)
    ):
        scene = "dense_vocal_mix"
        confidence = round(min(0.92, 0.65 + (vocal_mid_ratio - 0.46) * 0.8), 2)
        reason_code = "dense_vocal_mid"
    else:
        scene = "pop_mix"
        confidence = round(min(0.90, 0.66 + max(percussive_ratio, sub_bass_ratio) * 0.45), 2)
        reason_code = "balanced_multi_instrument"

    result = {
        "version": ADVISOR_SCHEMA_VERSION,
        "scene": scene,
        "confidence": confidence,
        "reason_code": reason_code,
        "features": {
            "percussive_ratio": round(percussive_ratio, 4),
            "vocal_mid_ratio": round(vocal_mid_ratio, 4),
            "reverb_tail_score": round(reverb_tail_score, 4),
            "sub_bass_ratio": round(sub_bass_ratio, 4),
            "deep_sub_ratio": round(deep_sub_ratio, 4),
            "floor_ratio": round(floor_ratio, 4),
            "spectral_flatness_p90": round(spectral_flatness_p90, 5),
        },
    }

    if cache_file is not None:
        tmp = cache_file.with_name(f".{cache_file.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, cache_file)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return result


def _missing_for_plan(
    workflow_mode: str,
    sep_model: str,
    dereverb: bool,
    transcribe_engine: str,
    gguf_variant: str,
    ready_models: set[str],
    gguf_ready_variants: set[str],
    muscriptor_native_ready: bool,
) -> tuple[list[str], list[str]]:
    req: list[str] = []
    if dereverb:
        req.append("dereverb_mel_band_roformer")
    if workflow_mode == "stem_first":
        req.extend(_ALL_READY_CHECK_KEYS.get(sep_model, (sep_model,)))

    if transcribe_engine == "ensemble_pro":
        base = ["transkun", "aria_amt", "bytedance_hr"]
        ready_cnt = sum(1 for k in base if k in ready_models)
        req.extend(base)
        if ready_cnt >= 2:
            # 融合至少 2 个成员已就绪，其余不算阻断，但若 <2 需要标缺失
            pass
    elif transcribe_engine == "ensemble_ultra":
        req.extend(["transkun", "aria_amt", "bytedance_hr"])
        if not muscriptor_native_ready and not any(v in gguf_ready_variants for v in ("medium", "large")):
            req.append("muscriptor_gguf_medium")
    elif transcribe_engine == "muscriptor_gguf":
        req.append(f"muscriptor_gguf_{gguf_variant or 'medium'}")
    else:
        req.extend(_ALL_READY_CHECK_KEYS.get(transcribe_engine, (transcribe_engine,)))

    dedup_req: list[str] = []
    for k in req:
        if k not in dedup_req:
            dedup_req.append(k)

    missing: list[str] = []
    for k in dedup_req:
        if k.startswith("muscriptor_gguf_"):
            var = k.replace("muscriptor_gguf_", "")
            if var not in gguf_ready_variants:
                missing.append(k)
        elif k in ("muscriptor_medium", "muscriptor_large"):
            if not muscriptor_native_ready or k not in ready_models:
                missing.append(k)
        elif k not in ready_models:
            if transcribe_engine in ("ensemble_pro", "ensemble_ultra") and k in ("transkun", "aria_amt", "bytedance_hr"):
                # 若已经有至少 2 个成员，剩余成员缺席不阻断运行
                if sum(1 for b in ("transkun", "aria_amt", "bytedance_hr") if b in ready_models) >= 2:
                    continue
            missing.append(k)
    return dedup_req, missing


def build_song_recommendation(
    diag: dict[str, Any],
    *,
    hardware_tier: str,
    gpu_backend: str,
    vulkan_available: bool,
    ram_free_gib: float,
    ready_models: set[str],
    gguf_ready_variants: set[str] | None = None,
    muscriptor_native_ready: bool = False,
) -> dict[str, Any]:
    """结合声学诊断与本机硬件/内存情况，生成「按当前配置匹配」与「最高精度最优配」两套方案。"""
    scene = str(diag.get("scene") or "pop_mix")
    tier = (hardware_tier or "cpu").lower()
    backend = (gpu_backend or "cpu").lower()
    gguf_vars = set(gguf_ready_variants or ())
    ens_ready = sum(1 for k in ("transkun", "aria_amt", "bytedance_hr") if k in ready_models) >= 2

    # 1. 最高精度最优配（忽略算力限制，取该曲风天花板）
    if scene == "solo_piano":
        has_ms = muscriptor_native_ready or any(v in gguf_vars for v in ("medium", "large"))
        best_eng = "ensemble_ultra" if has_ms else "ensemble_pro"
        best_raw = {
            "workflow_mode": "direct_orig",
            "sep_model": "bs_roformer_hyperace_2stage",
            "dereverb": False,
            "transcribe_engine": best_eng,
            "gguf_variant": "medium",
        }
    elif scene == "dense_vocal_mix":
        best_raw = {
            "workflow_mode": "stem_first",
            "sep_model": "bs_roformer_resurrection_2stage",
            "dereverb": False,
            "transcribe_engine": "ensemble_pro",
            "gguf_variant": "medium",
        }
    elif scene == "live_reverb":
        best_raw = {
            "workflow_mode": "stem_first",
            "sep_model": "bs_roformer_hyperace_2stage",
            "dereverb": True,
            "transcribe_engine": "ensemble_pro",
            "gguf_variant": "medium",
        }
    else:  # pop_mix
        best_raw = {
            "workflow_mode": "stem_first",
            "sep_model": "bs_roformer_hyperace_2stage",
            "dereverb": False,
            "transcribe_engine": "ensemble_pro",
            "gguf_variant": "medium",
        }

    # 2. 按当前配置匹配（结合显存档位、Vulkan 与物理空闲内存，防爆显存/长时间卡死）
    low_ram = 0.0 < float(ram_free_gib or 0.0) < 6.0
    if tier in ("6g", "8g") and backend != "cpu" and not low_ram:
        if scene == "solo_piano":
            hw_eng = (
                "ensemble_ultra"
                if (tier == "8g" and (muscriptor_native_ready or any(v in gguf_vars for v in ("medium", "large"))))
                else ("ensemble_pro" if ens_ready else "transkun")
            )
            hw_raw = {
                "workflow_mode": "direct_orig",
                "sep_model": "bs_roformer_hyperace_2stage",
                "dereverb": False,
                "transcribe_engine": hw_eng,
                "gguf_variant": "medium",
            }
        elif scene == "live_reverb":
            hw_raw = {
                "workflow_mode": "stem_first",
                "sep_model": "bs_roformer_hyperace_2stage" if tier == "8g" else "bs_roformer_6s",
                "dereverb": True,
                "transcribe_engine": "ensemble_pro" if ens_ready else "transkun",
                "gguf_variant": "medium",
            }
        elif scene == "dense_vocal_mix":
            hw_raw = {
                "workflow_mode": "stem_first",
                "sep_model": "bs_roformer_resurrection_2stage" if tier == "8g" else "bs_roformer_6s",
                "dereverb": False,
                "transcribe_engine": "ensemble_pro" if ens_ready else "transkun",
                "gguf_variant": "medium",
            }
        else:
            hw_raw = {
                "workflow_mode": "stem_first",
                "sep_model": "bs_roformer_hyperace_2stage" if tier == "8g" else "bs_roformer_6s",
                "dereverb": False,
                "transcribe_engine": "ensemble_pro" if ens_ready else "transkun",
                "gguf_variant": "medium",
            }
    elif tier == "4g" and backend != "cpu":
        hw_eng = "ensemble_pro" if ens_ready else ("bytedance_hr" if "bytedance_hr" in ready_models else "transkun")
        if scene == "solo_piano":
            hw_raw = {
                "workflow_mode": "direct_orig",
                "sep_model": "demucs",
                "dereverb": False,
                "transcribe_engine": hw_eng,
                "gguf_variant": "small",
            }
        else:
            hw_raw = {
                "workflow_mode": "stem_first",
                "sep_model": "demucs",
                "dereverb": False,
                "transcribe_engine": hw_eng,
                "gguf_variant": "small",
            }
    else:
        # 纯 CPU 或老 A/I 卡无 CUDA（支持 Vulkan 时纯钢琴优先 GGUF）
        if scene == "solo_piano":
            if vulkan_available and ("medium" in gguf_vars or "small" in gguf_vars):
                var = "medium" if "medium" in gguf_vars else "small"
                hw_eng = "muscriptor_gguf"
            else:
                var = "small"
                hw_eng = "transkun"
            hw_raw = {
                "workflow_mode": "direct_orig",
                "sep_model": "demucs",
                "dereverb": False,
                "transcribe_engine": hw_eng,
                "gguf_variant": var,
            }
        else:
            hw_eng = (
                "muscriptor_gguf"
                if (vulkan_available and ("medium" in gguf_vars or "small" in gguf_vars))
                else "transkun"
            )
            var = "medium" if "medium" in gguf_vars else "small"
            hw_raw = {
                "workflow_mode": "stem_first",
                "sep_model": "demucs",
                "dereverb": False,
                "transcribe_engine": hw_eng,
                "gguf_variant": var,
            }

    def _enrich(raw: dict[str, Any], force_overloaded: bool) -> dict[str, Any]:
        req, miss = _missing_for_plan(
            raw["workflow_mode"],
            raw["sep_model"],
            bool(raw["dereverb"]),
            raw["transcribe_engine"],
            raw["gguf_variant"],
            ready_models,
            gguf_vars,
            muscriptor_native_ready,
        )
        return {
            **raw,
            "required_models": req,
            "missing_models": miss,
            "is_overloaded": bool(force_overloaded),
        }

    # 判断 best_quality 在本机是否属于超载档位
    tier_rank_map = {"cpu": 0, "4g": 1, "6g": 2, "8g": 3}
    cur_rank = tier_rank_map.get(tier if backend != "cpu" else "cpu", 0)
    best_overloaded = (
        cur_rank < 2
        or (best_raw["workflow_mode"] == "stem_first" and cur_rank < 2)
        or (best_raw["transcribe_engine"] == "ensemble_ultra" and cur_rank < 2)
        or low_ram
    )

    hw_plan = _enrich(hw_raw, False)
    best_plan = _enrich(best_raw, best_overloaded)
    same_plan = (
        hw_plan["workflow_mode"] == best_plan["workflow_mode"]
        and hw_plan["sep_model"] == best_plan["sep_model"]
        and bool(hw_plan["dereverb"]) == bool(best_plan["dereverb"])
        and hw_plan["transcribe_engine"] == best_plan["transcribe_engine"]
        and hw_plan["gguf_variant"] == best_plan["gguf_variant"]
    )
    return {
        "scene": scene,
        "confidence": float(diag.get("confidence", 0.7)),
        "reason_code": str(diag.get("reason_code") or "balanced_multi_instrument"),
        "features": dict(diag.get("features") or {}),
        "hardware_tier": tier,
        "gpu_backend": backend,
        "vulkan_available": bool(vulkan_available),
        "ram_free_gib": round(float(ram_free_gib or 0.0), 2),
        "hardware_match": hw_plan,
        "best_quality": best_plan,
        "same_plan": same_plan,
    }
