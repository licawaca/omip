"""P7 全硬件兼容回归：真实 CUDA 算子探针 + 旧驱动 / 计算能力不匹配自动回退 CPU。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p7_gpu_fallback.py

覆盖点：
- ``probe_cuda_usable()`` 带缓存，且能识别 ``no kernel image is available``、
  驱动版本过低等真实 CUDA 异常并给出可读中文原因。
- ``resolve_device("auto"/"cuda")`` 在探针失败时统一返回 ``cpu``；
  ``config.default_device()`` 与 ``current_device_label()`` 同步无感回退。
"""

from __future__ import annotations

import os
import pathlib
import sys

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from midi_ai.config import default_device  # noqa: E402
from midi_ai.core import gpu as gpu_mod  # noqa: E402


class _FakeTensor:
    """极简张量替身：只支持测试里用到的链式调用。"""

    def __matmul__(self, other):  # noqa: D105
        return self

    def sum(self):  # noqa: D105
        return self

    def abs(self):  # noqa: D105
        return self

    def item(self):  # noqa: D105
        return 1.0


class _FakeCuda:
    def is_available(self) -> bool:
        return True

    def synchronize(self) -> None:
        return None


class _FakeFFT:
    def rfft(self, _x):
        return _FakeTensor()


class _FakeTorch:
    """模拟「is_available 为真但一 launch kernel 就崩」的旧驱动环境。"""

    def __init__(self) -> None:
        self.cuda = _FakeCuda()
        self.fft = _FakeFFT()

    def randn(self, *_shape, **_kw):
        raise RuntimeError(
            "CUDA error: no kernel image is available for execution on the device"
        )


def main() -> int:
    orig_torch = gpu_mod._torch
    try:
        # ---------------------------------------------------------- S01 异常文案映射
        kernel = RuntimeError(
            "CUDA error: no kernel image is available for execution on the device"
        )
        assert "计算能力" in gpu_mod._cuda_failure_reason(kernel), \
            "未识别 no kernel image（计算能力不匹配）"
        driver = RuntimeError(
            "CUDA driver version is insufficient for CUDA runtime version"
        )
        assert "驱动" in gpu_mod._cuda_failure_reason(driver), \
            "未识别驱动版本过低"
        generic = RuntimeError("unexpected boom")
        assert gpu_mod._cuda_failure_reason(generic) == "GPU 运算异常"
        print("  S01 CUDA 异常 → 可读中文原因映射：PASS")

        # ---------------------------------------------------------- S02 探针缓存
        gpu_mod.reset_cuda_probe_cache()
        assert gpu_mod._CUDA_PROBE_CACHE is None
        gpu_mod._CUDA_PROBE_CACHE = (False, "缓存命中原因")
        assert gpu_mod.probe_cuda_usable() == (False, "缓存命中原因"), \
            "探针结果应被进程内缓存"
        gpu_mod.reset_cuda_probe_cache()
        print("  S2 probe_cuda_usable 缓存与 reset：PASS")

        # ---------------------------------------------------------- S03 真实算子失败 → 回退
        gpu_mod._torch = lambda: _FakeTorch()
        gpu_mod.reset_cuda_probe_cache()
        ok, reason = gpu_mod.probe_cuda_usable()
        assert ok is False, "模拟 no kernel image 时探针必须判失败"
        assert "计算能力" in reason, f"原因应为计算能力不匹配，实际：{reason}"
        print(f"  S03 实跑算子捕获 kernel 缺失：PASS（{reason}）")

        # ---------------------------------------------------------- S04 auto 无感回退
        gpu_mod.probe_cuda_usable = lambda: (False, "模拟：驱动过旧")
        gpu_mod.reset_cuda_probe_cache()
        device, note = gpu_mod.resolve_device("auto")
        assert device == "cpu" and note, "auto 探针失败应回退 cpu"
        assert gpu_mod.resolve_device("cuda")[0] == "cpu", \
            "显式 cuda 也应无感回退 cpu"
        assert gpu_mod.resolve_device("cpu") == ("cpu", "")
        assert default_device() == "cpu", "default_device 必须跟随探针"
        label = gpu_mod.current_device_label("auto")
        assert label.startswith("当前设备：CPU"), f"界面文案错误：{label}"
        assert "已自动切换" in label, "回退文案应说明已自动切换"
        print(f"  S04 auto/显式 cuda 自动回退 CPU：PASS（{label}）")
    finally:
        gpu_mod._torch = orig_torch
        gpu_mod.reset_cuda_probe_cache()

    print("P7 GPU 兼容回退回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
