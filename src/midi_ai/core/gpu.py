"""GPU 状态查询与多厂商显存/算子管理（支持 NVIDIA CUDA / AMD ROCm / Intel XPU / CPU）。

所有函数在无独显、驱动不兼容或非本厂环境时安全降级到 CPU。
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import os
import re
import threading
from typing import Any

from ..logging_setup import get_logger

log = get_logger("gpu")


@dataclass
class GpuStats:
    available: bool = False
    backend: str = "cpu"  # "cuda" | "rocm" | "xpu" | "cpu"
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
            return "GPU 不可用（CPU 模式）"
        tag = self.backend.upper() if self.backend else "GPU"
        return (
            f"[{tag}] {self.name} | 已用 {self.used_mib:.0f}/{self.total_mib:.0f} MiB | "
            f"PyTorch 分配 {self.torch_allocated_mib:.0f} MiB / "
            f"预留 {self.torch_reserved_mib:.0f} MiB"
        )

    def short_describe(self) -> str:
        """状态栏用的一行短文本：去掉厂商前缀与分隔符，保证窄栏也不被省略号裁切。"""
        if not self.available:
            return "GPU 不可用 · CPU 模式"
        name = self.name
        for prefix in ("NVIDIA GeForce ", "NVIDIA ", "GeForce ", "AMD Radeon ", "Intel(R) "):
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


def detect_gpu_backend() -> str:
    """探测当前 PyTorch 环境激活的硬件加速后端：``cuda`` / ``rocm`` / ``xpu`` / ``cpu``。"""
    try:
        torch = _torch()
    except Exception:  # noqa: BLE001
        return "cpu"
    try:
        cuda_mod = getattr(torch, "cuda", None)
        if cuda_mod is not None and cuda_mod.is_available():
            hip_ver = getattr(getattr(torch, "version", None), "hip", None)
            return "rocm" if hip_ver else "cuda"
    except Exception:  # noqa: BLE001
        pass
    try:
        xpu_mod = getattr(torch, "xpu", None)
        if xpu_mod is not None and xpu_mod.is_available():
            return "xpu"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


def device_type_of(device: Any) -> str:
    """规范化提取 PyTorch 设备类型字符串（``cuda`` / ``xpu`` / ``cpu``）。"""
    if device is None:
        return "cpu"
    text = str(getattr(device, "type", device) or "cpu").strip().lower()
    if text.startswith("cuda") or text == "rocm":
        return "cuda"
    if text.startswith("xpu"):
        return "xpu"
    if ":" in text:
        head = text.split(":", 1)[0]
        if head in ("cuda", "xpu", "cpu"):
            return head
    return "cpu" if text in ("", "auto", "cpu") else text


def is_gpu_device(device: Any) -> bool:
    """判断设备是否为需要走 GPU 加速/显存释放路径的后端（CUDA / ROCm / Intel XPU）。"""
    return device_type_of(device) in ("cuda", "xpu")


def gpu_bf16_supported(device: Any = None) -> bool:
    """安全判断当前或指定设备是否硬件支持 bfloat16。"""
    try:
        torch = _torch()
    except Exception:  # noqa: BLE001
        return False
    dtype_dev = device_type_of(device) if device is not None else device_type_of(detect_gpu_backend())
    try:
        if dtype_dev == "cuda":
            fn = getattr(getattr(torch, "cuda", None), "is_bf16_supported", None)
            return bool(fn()) if callable(fn) else False
        if dtype_dev == "xpu":
            fn = getattr(getattr(torch, "xpu", None), "is_bf16_supported", None)
            return bool(fn()) if callable(fn) else False
    except Exception:  # noqa: BLE001
        return False
    return False


def gpu_autocast(device: Any, dtype: Any = None, enabled: bool = True):
    """统一的自动混合精度上下文（CUDA/ROCm/XPU 走 ``torch.amp.autocast``，CPU 降级 ``nullcontext``）。"""
    dev_type = device_type_of(device)
    if not enabled or dev_type not in ("cuda", "xpu"):
        return nullcontext()
    try:
        torch = _torch()
        amp = getattr(torch, "amp", None)
        if amp is not None and hasattr(amp, "autocast"):
            if dtype is not None:
                return amp.autocast(device_type=dev_type, dtype=dtype, enabled=True)
            return amp.autocast(device_type=dev_type, enabled=True)
        if dev_type == "cuda" and hasattr(torch, "autocast"):
            return torch.autocast("cuda", dtype=dtype, enabled=True) if dtype else torch.autocast("cuda", enabled=True)
    except Exception:  # noqa: BLE001
        pass
    return nullcontext()


def gpu_autocast_disabled(device: Any):
    """STFT / iSTFT / 复数算子专用的强制 FP32 保护上下文。"""
    dev_type = device_type_of(device)
    if dev_type not in ("cuda", "xpu"):
        return nullcontext()
    try:
        torch = _torch()
        amp = getattr(torch, "amp", None)
        if amp is not None and hasattr(amp, "autocast"):
            return amp.autocast(device_type=dev_type, enabled=False)
        if dev_type == "cuda" and hasattr(torch, "autocast"):
            return torch.autocast("cuda", enabled=False)
    except Exception:  # noqa: BLE001
        pass
    return nullcontext()


def gpu_synchronize(device: Any = None) -> None:
    try:
        torch = _torch()
        dev_type = device_type_of(device) if device is not None else device_type_of(detect_gpu_backend())
        if dev_type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        elif dev_type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.synchronize()
    except Exception:  # noqa: BLE001
        pass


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
_ADAPTER_CACHE: list[str] | None = None
_CUDA_PROBE_LOCK = threading.Lock()

_OFFICIAL_ROCM_WIN_RE = re.compile(
    r"RX\s*7\d{3}|RX\s*9\d{3}|Radeon\s+PRO\s+W7\d{3}|Radeon\s+8[89]0M|Radeon\s+80[56]0S|AI\s*Max",
    re.IGNORECASE,
)
_NVIDIA_RE = re.compile(r"\b(?:NVIDIA|GeForce|Quadro|TITAN|GTX|RTX)\b", re.IGNORECASE)
_AMD_RE = re.compile(r"\b(?:AMD|Radeon)\b", re.IGNORECASE)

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


def reset_adapter_cache() -> None:
    """清空本机显示适配器名称缓存（供单测使用）。"""
    global _ADAPTER_CACHE
    with _CUDA_PROBE_LOCK:
        _ADAPTER_CACHE = None


def detect_display_adapters(force: bool = False) -> list[str]:
    """零子进程读取本机显示适配器名称（Windows 注册表，带缓存）。"""
    global _ADAPTER_CACHE
    if not force and _ADAPTER_CACHE is not None:
        return list(_ADAPTER_CACHE)
    names: list[str] = []
    if os.name == "nt":
        try:
            import winreg  # noqa: PLC0415

            class_key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, class_key) as root:
                idx = 0
                while True:
                    try:
                        sub = winreg.EnumKey(root, idx)
                        idx += 1
                    except OSError:
                        break
                    if not sub.isdigit():
                        continue
                    try:
                        with winreg.OpenKey(root, sub) as sk:
                            val, _ = winreg.QueryValueEx(sk, "DriverDesc")
                            desc = str(val or "").strip()
                            if desc and desc not in names:
                                names.append(desc)
                    except OSError:
                        continue
        except Exception:  # noqa: BLE001
            pass
    _ADAPTER_CACHE = list(names)
    return list(names)


def detect_legacy_amd_gpu(adapters: list[str] | None = None) -> str:
    """识别不被 Windows 官方 PyTorch ROCm 7.2 支持的老款 AMD 显卡（RX 6000 及更早）。"""
    items = detect_display_adapters() if adapters is None else list(adapters)
    if any(_NVIDIA_RE.search(n) for n in items):
        return ""
    for name in items:
        if _AMD_RE.search(name) and not _OFFICIAL_ROCM_WIN_RE.search(name):
            return name
    return ""


def probe_vulkan_available() -> bool:
    """检测本机是否具备 Vulkan 运行库（支持老 A/I 卡 GGUF GPU 加速）。"""
    import ctypes  # noqa: PLC0415

    if os.name == "nt":
        try:
            ctypes.WinDLL("vulkan-1.dll")
            return True
        except OSError:
            return False
    for name in ("libvulkan.so.1", "libvulkan.so"):
        try:
            ctypes.CDLL(name)
            return True
        except OSError:
            continue
    return False


def reset_cuda_probe_cache() -> None:
    """清空 CUDA 探针与设备名缓存（测试或驱动切换后手动刷新用）。"""
    global _CUDA_PROBE_CACHE, _GPU_NAME_CACHE, _ADAPTER_CACHE
    with _CUDA_PROBE_LOCK:
        _CUDA_PROBE_CACHE = None
        _GPU_NAME_CACHE = None
        _ADAPTER_CACHE = None


def _cuda_failure_reason(exc: BaseException) -> str:
    """把 CUDA / ROCm / XPU 异常翻译成简短中文原因（供界面显示）。"""
    text = f"{type(exc).__name__}: {exc}"
    low = text.lower()
    if any(hint in low for hint in _KERNEL_MISMATCH_HINTS):
        return "显卡驱动与当前 PyTorch 的计算能力不匹配（缺少对应 sm_xx 算子）"
    if "ur_result_error_device_lost" in low or ("sycl" in low and "device_lost" in low):
        return "Intel XPU 驱动内核重置或算子不兼容，已安全切换 CPU"
    if "hiperror" in low or "rocfft" in low or "hip" in low and "no kernel" in low:
        return "AMD ROCm 算子库与当前显卡不兼容，已安全切换 CPU"
    if "out of memory" in low or "out_of_device_memory" in low:
        return "显存不足"
    if "driver" in low and ("insufficient" in low or "version" in low):
        return "显卡驱动版本过低，无法支持当前 GPU 运行时"
    if "cuda" in low or "nvml" in low:
        return "CUDA 初始化或运算失败"
    if "xpu" in low or "sycl" in low or "level_zero" in low:
        return "Intel XPU 初始化或运算失败"
    return "GPU 运算异常"


def probe_gpu_usable(force: bool = False) -> tuple[bool, str]:
    """带缓存的多厂商 GPU 真实可用性探针（CUDA / ROCm / Intel XPU）。

    实跑 FP32 矩阵乘 + ``torch.fft.rfft`` + ``torch.stft/istft``；
    捕获驱动 / 计算能力不匹配、oneMKL FFT / SYCL / HIP 运行异常并安全回退 CPU。
    """
    global _CUDA_PROBE_CACHE
    if not force:
        cached = _CUDA_PROBE_CACHE
        if cached is not None:
            return cached

    with _CUDA_PROBE_LOCK:
        if not force:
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

        backend = detect_gpu_backend()
        if backend == "cpu":
            _CUDA_PROBE_CACHE = (
                False,
                "未检测到可用的 GPU 加速卡或对应驱动（CUDA / ROCm / Intel XPU）",
            )
            return _CUDA_PROBE_CACHE

        probe_dev = "xpu" if backend == "xpu" else "cuda"
        try:
            # 实跑：矩阵乘 + rfft + stft/istft（XPU oneMKL FFT / ROCm / CUDA 核心链路一次过检）
            a = torch.randn(64, 64, device=probe_dev)
            _ = float((a @ a).sum().item())
            spec = torch.fft.rfft(torch.randn(256, device=probe_dev))
            _ = float(spec.abs().sum().item())
            if hasattr(torch, "stft") and hasattr(torch, "hann_window"):
                win = torch.hann_window(256, device=probe_dev)
                wav = torch.randn(512, device=probe_dev)
                stft_out = torch.stft(wav, n_fft=256, hop_length=64, window=win, return_complex=True)
                _ = float(stft_out.abs().sum().item())
                if hasattr(torch, "istft"):
                    inv = torch.istft(stft_out, n_fft=256, hop_length=64, window=win, length=512)
                    _ = float(inv.abs().sum().item())
            gpu_synchronize(probe_dev)
        except Exception as exc:  # noqa: BLE001
            reason = _cuda_failure_reason(exc)
            log.warning("%s 探针失败，自动回退 CPU：%s（%s）", backend.upper(), reason, exc)
            if is_oom_error(exc):
                empty_cache()
                return False, reason
            _CUDA_PROBE_CACHE = (False, reason)
            return _CUDA_PROBE_CACHE

        _CUDA_PROBE_CACHE = (True, "")
        return _CUDA_PROBE_CACHE


def probe_cuda_usable() -> tuple[bool, str]:
    """向后兼容别名：等同于 ``probe_gpu_usable()``。"""
    return probe_gpu_usable()


def resolve_device(requested: str = "auto") -> tuple[str, str]:
    """把用户选择的设备解析为实际可用设备，返回 ``(device, note)``。

    - ``auto``：探针通过 → 按真实激活后端返回 ``cuda`` 或 ``xpu``；失败 → ``cpu`` + 中文原因。
    - ``cuda`` / ``xpu``：探针通过且后端匹配 → 返回；否则无感回退 ``cpu``。
    - ``cpu`` / 其他：原样返回，``note`` 为空。
    """
    req = (requested or "auto").strip().lower()
    if req == "rocm":
        req = "cuda"
    if req not in ("auto", "cuda", "xpu") and not req.startswith(("cuda:", "xpu:")):
        return req, ""

    ok, reason = probe_cuda_usable()
    if not ok:
        return "cpu", (reason or "GPU 不可用")

    backend = detect_gpu_backend()
    active_type = "xpu" if backend == "xpu" else ("cuda" if backend in ("cuda", "rocm") else "cpu")
    if active_type == "cpu":
        return "cpu", (reason or "GPU 不可用")

    if req == "auto":
        return active_type, ""

    req_type = device_type_of(req)
    if req_type != active_type:
        return "cpu", f"所选设备 {req} 与当前激活后端 {backend.upper()} 不匹配"
    return req, ""


def best_device_str() -> str:
    """快捷返回当前推荐可用计算设备（``cuda`` / ``xpu`` / ``cpu``）。"""
    dev, _ = resolve_device("auto")
    return dev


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
        "models": ("transkun", "aria_amt", "bytedance_hr", "bs_roformer_hyperace", "bs_roformer_6s"),
        "separation_model": "bs_roformer_hyperace_2stage",
        "size_hint": "约 1.64 GB",
        "summary": "推荐安装：Ensemble Pro 三模型融合 + HyperACE v2 & BS-RoFormer 6 轨两阶段超净分离。",
    },
    "8g": {
        "title": "8G 及以上显存",
        "models": ("transkun", "aria_amt", "bytedance_hr", "bs_roformer_hyperace", "bs_roformer_6s", "bs_roformer_resurrection"),
        "separation_model": "bs_roformer_hyperace_2stage",
        "size_hint": "约 1.83 GB",
        "summary": "推荐安装：Ensemble Pro 极精融合 + HyperACE v2 两阶段 6 轨（主力）与 Resurrection（难啃混音备选）。",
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
    "xpu out of memory",
    "sycl",
    "ur_result_error_out_of_resources",
    "ur_result_error_out_of_device_memory",
    "hip out of memory",
    "hiperroroutofmemory",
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
    """判断异常是否为 CUDA / ROCm / Intel XPU / ONNX 显存不足（OOM）。"""
    try:
        torch = _torch()
        for ns_name in ("cuda", "xpu"):
            ns = getattr(torch, ns_name, None)
            oom_cls = getattr(ns, "OutOfMemoryError", None) if ns is not None else None
            if oom_cls is not None and isinstance(exc, oom_cls):
                return True
    except Exception:  # noqa: BLE001
        pass
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        low = f"{type(cur).__name__}: {cur}".lower()
        # 避免普通 "sycl ..." 非 OOM 报错误判，需与内存关键字联合或明确 OOM hint
        if "sycl" in low and not any(k in low for k in ("memory", "out_of_resources", "alloc")):
            cur = cur.__cause__ or cur.__context__
            continue
        if any(hint in low for hint in _OOM_HINTS):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def recommend_vram_tier(requested: str = "auto") -> dict:
    """读取本机硬件并返回结构化显存分档推荐信息。"""
    device, note = resolve_device(requested)
    if not is_gpu_device(device):
        return {
            "tier": "cpu",
            "tier_label": VRAM_TIER_LABELS["cpu"],
            "device": "cpu",
            "backend": "cpu",
            "gpu_name": "",
            "total_gib": 0.0,
            "free_gib": 0.0,
            "note": note,
        }
    stats = gpu_stats()
    tier = vram_tier_for_bytes(stats.total_bytes, cuda_ok=stats.available)
    eff_dev = device_type_of(device)
    return {
        "tier": tier,
        "tier_label": VRAM_TIER_LABELS[tier],
        "device": eff_dev if stats.available else "cpu",
        "backend": stats.backend if stats.available else "cpu",
        "gpu_name": stats.name or f"{stats.backend.upper()} GPU",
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
            backend = detect_gpu_backend()
            if backend in ("cuda", "rocm") and torch.cuda.is_available():
                _GPU_NAME_CACHE = torch.cuda.get_device_name(0) or ""
                return _GPU_NAME_CACHE
            if backend == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
                fn = getattr(torch.xpu, "get_device_name", None)
                if callable(fn):
                    _GPU_NAME_CACHE = str(fn(0) or "")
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
    if is_gpu_device(info.get("device")):
        name = str(info.get("gpu_name") or "")
        for prefix in ("NVIDIA GeForce ", "NVIDIA ", "GeForce "):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        backend_tag = str(info.get("backend") or "gpu").upper()
        return (
            f"当前显卡 [{backend_tag}]：{name} · {info['total_gib']:.1f} GB 显存"
            f"（可用 {info['free_gib']:.1f} GB）"
        )
    if info["note"]:
        return f"当前设备：CPU（{info['note']}，已自动切换）"
    return "当前设备：CPU（无可用独显 / 老 A·I 卡可用 GGUF Vulkan 加速）"


def recommended_demucs_segment(
    device: str,
    free_bytes: int | None = None,
) -> float | None:
    """空闲显存偏低时自动缩小 Demucs 切片长度，降低峰值显存。"""
    if not is_gpu_device(device):
        return None
    if free_bytes is None:
        stats = gpu_stats()
        if not stats.available:
            return None
        free_bytes = stats.free_bytes
    if free_bytes > 0 and free_bytes < int(3.0 * (1024 ** 3)):
        return 4.5
    return None


def current_device_label(requested: str = "auto") -> str:
    """界面用的「当前设备」一行文案（显卡名走缓存，不再反复抢显存查询锁）。"""
    device, note = resolve_device(requested)
    if is_gpu_device(device):
        name = _cached_gpu_name() or f"{detect_gpu_backend().upper()} GPU"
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

    backend = detect_gpu_backend()
    if backend == "cpu":
        return stats

    global _GPU_NAME_CACHE
    try:
        if backend in ("cuda", "rocm") and torch.cuda.is_available():
            cnt = int(torch.cuda.device_count())
            if cnt <= 0:
                return stats
            name = torch.cuda.get_device_name(0)
            free, total = torch.cuda.mem_get_info(0)
            stats.available = True
            stats.backend = backend
            stats.device_count = cnt
            stats.name = name
            if name and _GPU_NAME_CACHE is None:
                _GPU_NAME_CACHE = name
            stats.total_bytes = int(total)
            stats.free_bytes = int(free)
            stats.used_bytes = int(total - free)
            stats.torch_allocated_bytes = int(torch.cuda.memory_allocated(0))
            stats.torch_reserved_bytes = int(torch.cuda.memory_reserved(0))
        elif backend == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
            xpu = torch.xpu
            cnt = int(xpu.device_count()) if hasattr(xpu, "device_count") else 1
            if cnt <= 0:
                return stats
            name_fn = getattr(xpu, "get_device_name", None)
            name = str(name_fn(0) if callable(name_fn) else "Intel XPU GPU")
            total = 0
            free = 0
            mem_info_fn = getattr(xpu, "mem_get_info", None)
            if callable(mem_info_fn):
                try:
                    f_val, t_val = mem_info_fn(0)
                    free, total = int(f_val), int(t_val)
                except Exception:
                    total = 0
            if total <= 0:
                props_fn = getattr(xpu, "get_device_properties", None)
                if callable(props_fn):
                    try:
                        props = props_fn(0)
                        total = int(getattr(props, "total_memory", 0) or 0)
                    except Exception:
                        total = 0
            alloc_fn = getattr(xpu, "memory_allocated", None)
            res_fn = getattr(xpu, "memory_reserved", None)
            alloc_b = int(alloc_fn(0)) if callable(alloc_fn) else 0
            res_b = int(res_fn(0)) if callable(res_fn) else 0
            if total > 0 and free <= 0:
                free = max(0, total - max(alloc_b, res_b))
            stats.available = True
            stats.backend = "xpu"
            stats.device_count = cnt
            stats.name = name
            if name and _GPU_NAME_CACHE is None:
                _GPU_NAME_CACHE = name
            stats.total_bytes = total
            stats.free_bytes = free
            stats.used_bytes = max(0, total - free) if total > 0 else alloc_b
            stats.torch_allocated_bytes = alloc_b
            stats.torch_reserved_bytes = res_b
    except Exception:
        stats = GpuStats()
        log.debug("GPU 状态读取失败", exc_info=True)
    return stats


def empty_cache() -> None:
    try:
        torch = _torch()
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            fn = getattr(torch.xpu, "empty_cache", None)
            if callable(fn):
                fn()
    except Exception:
        log.debug("empty_cache 失败", exc_info=True)


def reset_peak_memory() -> None:
    try:
        torch = _torch()
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(0)
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            fn = getattr(torch.xpu, "reset_peak_memory_stats", None)
            if callable(fn):
                fn(0)
    except Exception:
        pass


def device_name() -> str:
    stats = gpu_stats()
    return stats.name if stats.available else "CPU"


def system_memory_info() -> dict[str, float]:
    """零子进程读取本机系统物理内存总量与可用量（GiB）。"""
    if os.name == "nt":
        try:
            import ctypes  # noqa: PLC0415

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_uint32),
                    ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                gib = float(1024 ** 3)
                return {
                    "total_gib": round(float(stat.ullTotalPhys) / gib, 2),
                    "free_gib": round(float(stat.ullAvailPhys) / gib, 2),
                }
        except Exception:  # noqa: BLE001
            pass
    return {"total_gib": 0.0, "free_gib": 0.0}


def cuda_device_count() -> int:
    try:
        torch = _torch()
        backend = detect_gpu_backend()
        if backend in ("cuda", "rocm") and torch.cuda.is_available():
            return int(torch.cuda.device_count())
        if backend == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
            return int(torch.xpu.device_count())
        return 0
    except Exception:
        return 0
