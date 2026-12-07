#!/usr/bin/env python
"""v1.5 体验精简、交互重做与老 A 卡探测专项测试。"""

from __future__ import annotations

import pathlib
import sys
import tempfile
from unittest import mock

from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from midi_ai.core import gpu as gpu_mod  # noqa: E402
from midi_ai.core.task_runner import TaskRunner  # noqa: E402
from midi_ai.server import create_app  # noqa: E402
from midi_ai.server import routes as routes_mod  # noqa: E402


def test_video_export_completely_removed() -> None:
    assert not (ROOT / "src" / "midi_ai" / "core" / "video_export.py").exists()
    with tempfile.TemporaryDirectory(prefix="omip_v15_novid_") as td:
        runner = TaskRunner()
        app = create_app(
            token="v15_tok",
            task_runner=runner,
            persist_session=False,
            session_path=pathlib.Path(td) / "sess.json",
        )
        client = TestClient(app)
        r = client.post(
            "/api/songs/nonexistent/export/video",
            headers={"Authorization": "Bearer v15_tok"},
            json={"out_path": str(pathlib.Path(td) / "out.mp4")},
        )
        assert r.status_code == 404, f"预期 /export/video 返回 404，实际 {r.status_code}"

        r_sys = client.get("/api/system/info", headers={"Authorization": "Bearer v15_tok"})
        assert r_sys.status_code == 200
        gpu_info = r_sys.json()["gpu"]
        assert "legacy_amd_gpu" in gpu_info
        assert "vulkan_available" in gpu_info
        assert isinstance(gpu_info["vulkan_available"], bool)
        runner.stop()


def test_legacy_amd_gpu_detection_matrix() -> None:
    assert gpu_mod.detect_legacy_amd_gpu(["AMD Radeon RX 6700 XT"]) == "AMD Radeon RX 6700 XT"
    assert gpu_mod.detect_legacy_amd_gpu(["AMD Radeon RX 5700 XT"]) == "AMD Radeon RX 5700 XT"
    assert gpu_mod.detect_legacy_amd_gpu(["Radeon RX 580 Series"]) == "Radeon RX 580 Series"
    assert gpu_mod.detect_legacy_amd_gpu(["AMD Radeon(TM) Vega 8 Graphics"]) == "AMD Radeon(TM) Vega 8 Graphics"
    # 官方 Win11 ROCm 7.2 支持的 RDNA 3/4 与 N 卡绝不能误报为老 A 卡
    assert gpu_mod.detect_legacy_amd_gpu(["AMD Radeon RX 7900 XTX"]) == ""
    assert gpu_mod.detect_legacy_amd_gpu(["AMD Radeon RX 9070 XT"]) == ""
    assert gpu_mod.detect_legacy_amd_gpu(["AMD Radeon 890M Graphics"]) == ""
    assert gpu_mod.detect_legacy_amd_gpu(["NVIDIA GeForce RTX 5070 Laptop GPU"]) == ""
    assert gpu_mod.detect_legacy_amd_gpu(["AMD Radeon(TM) Graphics", "NVIDIA GeForce RTX 4060"]) == ""

    gpu_mod.reset_adapter_cache()
    try:
        with (
            mock.patch.object(gpu_mod, "detect_display_adapters", return_value=["AMD Radeon RX 6800 XT"]),
            mock.patch.object(routes_mod, "gpu_stats", return_value=gpu_mod.GpuStats(available=False, backend="cpu")),
            mock.patch.object(
                routes_mod,
                "recommend_vram_tier",
                return_value={"tier": "cpu", "label": "CPU", "detail": "", "note": ""},
            ),
            mock.patch.object(routes_mod, "probe_vulkan_available", return_value=True),
        ):
            with tempfile.TemporaryDirectory(prefix="omip_v15_amd_") as td:
                runner = TaskRunner()
                app = create_app(
                    token="amd_tok",
                    task_runner=runner,
                    persist_session=False,
                    session_path=pathlib.Path(td) / "sess.json",
                )
                client = TestClient(app)
                r_sys = client.get("/api/system/info", headers={"Authorization": "Bearer amd_tok"})
                assert r_sys.status_code == 200
                g = r_sys.json()["gpu"]
                assert g["legacy_amd_gpu"] == "AMD Radeon RX 6800 XT"
                assert g["vulkan_available"] is True
                runner.stop()
    finally:
        gpu_mod.reset_adapter_cache()


def test_frontend_static_hygiene_no_native_select_or_skull() -> None:
    comp_dir = ROOT / "frontend" / "src" / "components"
    for tsx in comp_dir.rglob("*.tsx"):
        text = tsx.read_text(encoding="utf-8")
        non_comment = "\n".join(
            line for line in text.splitlines() if not line.lstrip().startswith("//")
        )
        assert "<select" not in non_comment, f"发现未替换的原生 <select>: {tsx}"
        assert "Skull" not in text, f"发现未清理的 Skull 图标引用: {tsx}"


def main() -> int:
    test_video_export_completely_removed()
    print("[PASS] v1.5 MP4 视频导出模块与路由已彻底移除")
    test_legacy_amd_gpu_detection_matrix()
    print("[PASS] v1.5 AMD RX 6000/5000 老 A 卡识别与 system/info 字段校验")
    test_frontend_static_hygiene_no_native_select_or_skull()
    print("[PASS] v1.5 前端组件零原生 <select> 与零 Skull 图标")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
