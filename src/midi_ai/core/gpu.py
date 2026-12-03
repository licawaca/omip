"""GPU 状态查询与显存管理。

P0 只监控 + 释放，不做自动调度。所有函数在无 CUDA 环境下安全降级。
"""

from __future__ import annotations

from dataclasses import dataclass
import threading

from ..logging_setup import get_logger

log = get_logger("gpu")


@dataclass
class GpuStats:
    available: bool = False
    name: str = ""
    total_bytes: int = 0
    free_bytes: int = 0
    used_bytes: int = 0
    torch_allocated_bytes: int = 0
    torch_reserved_bytes: int = 0
    device_count: int = 0

    @property
    def total_mib(self) -> float:
        return self.total_bytes / 1024 / 1024

    @property
    def used_mib(self) -> float:
        return self.used_bytes / 1024 / 1024

    @property
    def torch_allocated_mib(self) -> float:
        return self.torch_allocated_bytes / 1024 / 1024

    @property
    def torch_reserved_mib(self) -> float:
        return self.torch_reserved_bytes / 1024 / 1024

    def describe(self) -> str:
        if not self.available:
            return "CUDA 不可用（CPU 模式）"
        return (
            f"{self.name} | 已用 {self.used_mib:.0f}/{self.total_mib:.0f} MiB | "
            f"PyTorch 分配 {self.torch_allocated_mib:.0f} MiB / "
            f"预留 {self.torch_reserved_mib:.0f} MiB"
        )

    def short_describe(self) -> str:
        """状态栏用的一行短文本：去掉厂商前缀与分隔符，保证窄栏也不被省略号裁切。"""
        if not self.available:
            return "GPU 不可用 · CPU 模式"
        name = self.name
        for prefix in ("NVIDIA GeForce ", "NVIDIA ", "GeForce "):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        text = f"{name} · 显存 {self.used_mib:.0f}/{self.total_mib:.0f} MiB"
        if self.torch_allocated_mib > 0 or self.torch_reserved_mib > 0:
            text += (
                f" · Torch {self.torch_allocated_mib:.0f}/"
                f"{self.torch_reserved_mib:.0f} MiB"
            )
        return text


def _torch():
    import torch  # noqa: PLC0415
    return torch


# ---------------------------------------------------------------------------
# CUDA 真实可用性探针
# ---------------------------------------------------------------------------
#
# 背景：``torch.cuda.is_available()`` 在「驱动过旧 / 驱动与 PyTorch 计算能力
# 不匹配」时会返回 True，但真正跑算子会抛
# ``CUDA error: no kernel image is available for execution on the device``
# （GTX 10 系 Pascal + 新驱动缺失 sm_61、或 RTX 50 系装到 cu124 包等场景）。
# 因此这里在 CUDA 上实跑极简矩阵乘 + ``torch.fft.rfft``，把这类「看起来有卡、
# 实际一算就崩」的情况提前捕获并无感回退 CPU。
#
# 结果进程内缓存：驱动状态不会在一次运行中变化，避免每个任务重复初始化 CUDA。

_CUDA_PROBE_CACHE: tuple[bool, str] | None = None
_GPU_NAME_CACHE: str | None = None
_CUDA_PROBE_LOCK = threading.Lock()

# 这些字样出现在异常文本里即判定为「PyTorch 未编译此显卡所需的算子」。
_KERNEL_MISMATCH_HINTS = (
    "no kernel image",
    "kernel image is available",
    "no kernel image is available",
    "cuda_error_no_kernel_image",
)


def is_cuda_probe_cached() -> bool:
    """CUDA 可用性探针是否已在进程内完成缓存。"""
    return _CUDA_PROBE_CACHE is not None


def reset_cuda_probe_cache() -> None:
    """清空 CUDA 探针与设备名缓存（测试或驱动切换后手动刷新用）。"""
    global _CUDA_PROBE_CACHE, _GPU_NAME_CACHE
    with _CUDA_PROBE_LOCK:
        _CUDA_PROBE_CACHE = None
        _GPU_NAME_CACHE = None


def _cuda_failure_reason(exc: BaseException) -> str:
    """把 CUDA 异常翻译成简短中文原因（供界面显示）。"""
    text = f"{type(exc).__name__}: {exc}"
    low = text.lower()
    if any(hint in low for hint in _KERNEL_MISMATCH_HINTS):
        return "显卡驱动与当前 PyTorch 的计算能力不匹配（缺少对应 sm_xx 算子）"
    if "out of memory" in low:
        return "显存不足"
    if "driver" in low and ("insufficient" in low or "version" in low):
        return "NVIDIA 驱动版本过低，无法支持当前 CUDA 运行时"
    if "cuda" in low or "nvml" in low:
        return "CUDA 初始化或运算失败"
    return "GPU 运算异常"


def probe_cuda_usable() -> tuple[bool, str]:
    """带缓存的 CUDA 真实可用性探针。

    不仅检查 ``torch.cuda.is_available()``，还在 CUDA 上实跑极简张量运算与
    ``torch.fft.rfft`` 频谱算子；捕获 ``no kernel image is available`` 等
    驱动 / 计算能力不兼容异常。

    返回 ``(True, "")`` 表示 GPU 可安全使用；否则 ``(False, 可读中文原因)``。
    """
    global _CUDA_PROBE_CACHE
    cached = _CUDA_PROBE_CACHE
    if cached is not None:
        return cached

    with _CUDA_PROBE_LOCK:
        cached = _CUDA_PROBE_CACHE
        if cached is not None:
            return cached

        try:
            torch = _torch()
        except Exception as exc:  # noqa: BLE001
            _CUDA_PROBE_CACHE = (
                False,
                f"PyTorch 未安装或导入失败（{type(exc).__name__}）",
            )
            return _CUDA_PROBE_CACHE

        try:
            if not torch.cuda.is_available():
                _CUDA_PROBE_CACHE = (
                    False,
                    "未检测到可用的 NVIDIA 独立显卡或 CUDA 驱动",
                )
                return _CUDA_PROBE_CACHE
            # 实跑：矩阵乘覆盖通用 SM 算子，rfft 覆盖 cuFFT 绑定；
            # 两者都会在实际 launch kernel 时才暴露「没有可用 kernel image」。
            a = torch.randn(64, 64, device="cuda")
            _ = float((a @ a).sum().item())
            spec = torch.fft.rfft(torch.randn(256, device="cuda"))
            _ = float(spec.abs().sum().item())
            torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001
            reason = _cuda_failure_reason(exc)
            log.warning("CUDA 探针失败，自动回退 CPU：%s（%s）", reason, exc)
            if is_oom_error(exc):
                # 瞬时 OOM 可能是其他进程短暂占用导致，不永久锁死在 CPU Cache 中
                try:
                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
                return False, reason
            _CUDA_PROBE_CACHE = (False, reason)
            return _CUDA_PROBE_CACHE

        _CUDA_PROBE_CACHE = (True, "")
        return _CUDA_PROBE_CACHE


def resolve_device(requested: str = "auto") -> tuple[str, str]:
    """把用户选择的设备解析为实际可用设备，返回 ``(device, note)``。

    - ``auto``：探针通过 → ``cuda``；失败 → ``cpu`` + 中文原因。
    - ``cuda`` / ``cuda:N``：探针失败同样无感回退 ``cpu``（旧驱动不再直接崩）。
    - ``cpu`` / 其他：原样返回，``note`` 为空。
    """
    req = (requested or "auto").strip().lower()
    if req not in ("auto", "cuda") and not req.startswith("cuda:"):
        return req, ""
    ok, reason = probe_cuda_usable()
    if ok:
        return (req if req.startswith("cuda:") else "cuda"), ""
    return "cpu", (reason or "CUDA 不可用")


# 显存分级档位：按总显存划分（扣掉 Windows 桌面与 CUDA 上下文约 1.0–1.5 GB 后
# 留出安全余量），用于在「模型」页高亮推荐档位并做显存预警。
VRAM_TIER_LABELS: dict[str, str] = {
    "cpu": "纯 CPU",
    "4g": "4G 轻量档",
    "6g": "6G 均衡档",
    "8g": "8G 高质档",
}

VRAM_TIER_BADGES: dict[str, str] = {
    "cpu": "纯 CPU",
    "4g": "4G+",
    "6g": "6G+",
    "8g": "8G+",
}

#: 按本机显存划分的配置推荐组合（v1.0.0：BS-RoFormer 双旗舰 + Ensemble Pro 三模型融合）
TIER_BUNDLES: dict[str, dict] = {
    "cpu": {
        "title": "纯 CPU 电脑",
        "models": ("transkun", "demucs"),
        "separation_model": "demucs",
        "size_hint": "约 134 MB",
        "summary": "推荐安装：Transkun 2.0 钢琴主力 + 标准 4 轨分离，无独显即可运行。",
    },
    "4g": {
        "title": "4G 显存",
        "models": ("transkun", "bytedance_hr", "demucs"),
        "separation_model": "demucs",
        "size_hint": "约 299 MB",
        "summary": "推荐安装：Transkun 2.0 + ByteDance High-Res 双引擎融合 + 标准 4 轨分离，4G 显存流畅运行。",
    },
    "6g": {
        "title": "6G 显存",
        "models": ("transkun", "aria_amt", "bytedance_hr", "bs_roformer_6s"),
        "separation_model": "bs_roformer_6s",
        "size_hint": "约 1.36 GB",
        "summary": "推荐安装：Ensemble Pro 三模型融合 + BS-RoFormer 旗舰 6 轨分离。",
    },
    "8g": {
        "title": "8G 及以上显存",
        "models": ("transkun", "aria_amt", "bytedance_hr", "bs_roformer_6s", "bs_roformer_4s"),
        "separation_model": "bs_roformer_6s",
        "size_hint": "约 1.89 GB",
        "summary": "推荐安装：Ensemble Pro 三模型极精融合 + BS-RoFormer 6 轨 & 4 轨双旗舰分离。",
    },
}


def recommended_bundle(tier: str | None = None) -> dict:
    """返回指定显存档位（缺省自动检测本机）对应的一键推荐套装。"""
    resolved = tier if tier in TIER_BUNDLES else recommend_vram_tier("auto")["tier"]
    return dict(TIER_BUNDLES.get(resolved, TIER_BUNDLES["cpu"]), tier=resolved)

_TIER_ORDER: dict[str, int] = {"cpu": 0, "4g": 1, "6g": 2, "8g": 3}

_OOM_HINTS = (
    "out of memory",
    "cudaerrormemoryallocation",
    "cublas_status_alloc_failed",
    "cudnn_status_alloc_failed",
    "not enough memory",
    "failed to allocate memory",
    "bfcarena",
)


def tier_rank(tier: str) -> int:
    return _TIER_ORDER.get((tier or "cpu").lower(), 0)


def model_fits_tier(model_min_tier: str, current_tier: str) -> bool:
    """判断本机显存档位是否满足模型推荐最低档位。"""
    return tier_rank(current_tier) >= tier_rank(model_min_tier)


def vram_tier_for_bytes(total_bytes: int, cuda_ok: bool = True) -> str:
    """按显卡总显存字节数划分推荐档位：``cpu`` / ``4g`` / ``6g`` / ``8g``。"""
    if not cuda_ok or total_bytes <= 0:
        return "cpu"
    gib = float(total_bytes) / (1024 ** 3)
    if gib < 3.5:
        return "cpu"
    if gib < 5.5:
        return "4g"
    if gib < 7.5:
        return "6g"
    return "8g"


def is_oom_error(exc: BaseException) -> bool:
    """判断异常是否为 CUDA / ONNX Runtime 显存不足（OOM）。"""
    try:
        torch = _torch()
        oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    except Exception:  # noqa: BLE001
        pass
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        low = f"{type(cur).__name__}: {cur}".lower()
        if any(hint in low for hint in _OOM_HINTS):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def recommend_vram_tier(requested: str = "auto") -> dict:
    """读取本机硬件并返回结构化显存分档推荐信息。"""
    device, note = resolve_device(requested)
    if device != "cuda":
        return {
            "tier": "cpu",
            "tier_label": VRAM_TIER_LABELS["cpu"],
            "device": "cpu",
            "gpu_name": "",
            "total_gib": 0.0,
            "free_gib": 0.0,
            "note": note,
        }
    stats = gpu_stats()
    tier = vram_tier_for_bytes(stats.total_bytes, cuda_ok=stats.available)
    return {
        "tier": tier,
        "tier_label": VRAM_TIER_LABELS[tier],
        "device": "cuda" if stats.available else "cpu",
        "gpu_name": stats.name or "NVIDIA GPU",
        "total_gib": stats.total_bytes / (1024 ** 3) if stats.total_bytes else 0.0,
        "free_gib": stats.free_bytes / (1024 ** 3) if stats.free_bytes else 0.0,
        "note": note,
    }


def _cached_gpu_name() -> str:
    global _GPU_NAME_CACHE
    cached = _GPU_NAME_CACHE
    if cached is not None:
        return cached
    with _CUDA_PROBE_LOCK:
        cached = _GPU_NAME_CACHE
        if cached is not None:
            return cached
        try:
            torch = _torch()
            if torch.cuda.is_available():
                _GPU_NAME_CACHE = torch.cuda.get_device_name(0) or ""
                return _GPU_NAME_CACHE
        except Exception:  # noqa: BLE001
            pass
    return ""


def hardware_tier_summary(
    requested: str = "auto", *, info: dict | None = None
) -> str:
    """模型页顶部使用的硬件摘要（简明自然，不堆砌术语）。"""
    if info is None:
        info = recommend_vram_tier(requested)
    if info["device"] == "cuda":
        name = info["gpu_name"]
        for prefix in ("NVIDIA GeForce ", "NVIDIA ", "GeForce "):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        return (
            f"当前显卡：{name} · {info['total_gib']:.1f} GB 显存"
            f"（可用 {info['free_gib']:.1f} GB）"
        )
    if info["note"]:
        return f"当前设备：CPU（{info['note']}，已自动切换）"
    return "当前设备：CPU（无独立显卡）"


def recommended_demucs_segment(
    device: str,
    free_bytes: int | None = None,
) -> float | None:
    """空闲显存偏低时自动缩小 Demucs 切片长度，降低峰值显存。"""
    if not (device or "").lower().startswith("cuda"):
        return None
    if free_bytes is None:
        stats = gpu_stats()
        if not stats.available:
            return None
        free_bytes = stats.free_bytes
    if free_bytes < int(3.0 * (1024 ** 3)):
        return 4.5
    return None


def current_device_label(requested: str = "auto") -> str:
    """界面用的「当前设备」一行文案（显卡名走缓存，不再反复抢 CUDA 显存查询锁）。"""
    device, note = resolve_device(requested)
    if device == "cuda":
        name = _cached_gpu_name() or "NVIDIA GPU"
        return f"当前设备：GPU · {name}"
    if note:
        return f"当前设备：CPU（{note}，已自动切换）"
    return "当前设备：CPU"


def gpu_stats() -> GpuStats:
    stats = GpuStats()
    try:
        torch = _torch()
    except Exception:
        return stats

    if not torch.cuda.is_available():
        return stats

    global _GPU_NAME_CACHE
    try:
        cnt = int(torch.cuda.device_count())
        if cnt <= 0:
            return stats
        name = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info(0)
        stats.available = True
        stats.device_count = cnt
        stats.name = name
        if name and _GPU_NAME_CACHE is None:
            _GPU_NAME_CACHE = name
        stats.total_bytes = int(total)
        stats.free_bytes = int(free)
        stats.used_bytes = int(total - free)
        stats.torch_allocated_bytes = int(torch.cuda.memory_allocated(0))
        stats.torch_reserved_bytes = int(torch.cuda.memory_reserved(0))
    except Exception:
        stats = GpuStats()
        log.debug("GPU 状态读取失败", exc_info=True)
    return stats


def empty_cache() -> None:
    try:
        torch = _torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        log.debug("empty_cache 失败", exc_info=True)


def reset_peak_memory() -> None:
    try:
        torch = _torch()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(0)
    except Exception:
        pass


def device_name() -> str:
    stats = gpu_stats()
    return stats.name if stats.available else "CPU"


def cuda_device_count() -> int:
    try:
        torch = _torch()
        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        return 0
