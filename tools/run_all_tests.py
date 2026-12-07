"""omip v1.0.0 分层自动化测试入口。

支持分层：
  core     核心引擎、管道修复、Updater 验签及无 Qt 回归测试
  server   纯 Python TaskRunner 与 FastAPI/WebSocket/Range 后端集成测试
  frontend OJO Design 静态红线扫描 + TypeScript 类型检查 + Vite 生产打包
  rust     Tauri 2 Rust 宿主单元测试 (cargo test)
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CORE_TESTS = [
    "tests/test_v1_midi_cc64_and_render.py",
    "tests/test_v1_aria_and_float32.py",
    "tests/test_v1_roformer_and_separation.py",
    "tests/test_v1_piano_engines.py",
    "tests/test_v1_3_roformer_upgrade_and_bugfixes.py",
    "tests/test_v1_4_upgrades.py",
    "tests/test_v1_6_advisor_eta_repair.py",
    "tests/test_v1_8_installer_and_gpu.py",
    "tests/test_v1_updater.py",
    "tests/test_p0_accuracy.py",
    "tests/test_p0_cache.py",
    "tests/test_p0_quality.py",
    "tests/test_p2_bpm.py",
    "tests/test_p7_gpu_fallback.py",
    "tests/test_p9_download_resume.py",
    "tests/test_p13_parallel_download.py",
    # 注：PySide6 / Qt 已于 v1.0.x 全面清零退场，对应纯 Python 核心与工作台测试已迁移至
    # test_v1_midi_cc64_and_render.py、test_v1_audit_fixes.py 及 test_v1_xray_and_editor.py。
]

SERVER_TESTS = [
    "tests/test_v1_server_and_task_runner.py",
    "tests/test_v1_audit_fixes.py",
    "tests/test_v1_xray_and_editor.py",
    "tests/test_v1_m2_play_and_export.py",
    "tests/test_v1_m3_multitrack_batch_ffmpeg.py",
    "tests/test_v1_m4_gguf_sidecar.py",
    "tests/test_v1_1_audit_and_features.py",
    "tests/test_v1_2_bugfixes_and_models.py",
    "tests/test_v1_5_ux_and_cleanup.py",
    "tests/test_v1_7_roll_score_polish.py",
    "tests/test_v1_e2e_update_and_resilience.py",
]

BANNED_FRONTEND_PATTERNS = [
    (r"#(?:0D0B1A|0F0E17|13111C|1A1625|1E1B2E)\b", "禁止使用 OJO 反模式暗紫黑背景色"),
    (r"Noto\s+Sans\s+SC", "禁止使用 Google Fonts CJK (Noto Sans SC)"),
    (r"backdrop-blur", "禁止使用多层玻璃模糊 backdrop-blur"),
    (r"(?:from|to)-(?:purple|fuchsia|violet|pink|cyan)-", "禁止紫蓝/粉青渐变"),
]


def _print_banner(title: str) -> None:
    print(f"\n{'=' * 64}\n[LAYER] {title}\n{'=' * 64}", flush=True)


def _run(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> tuple[bool, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode == 0, out


def _find_npm() -> str | None:
    found = shutil.which("npm.cmd") or shutil.which("npm")
    if found:
        return found
    opt = Path.home() / ".local" / "opt"
    if opt.is_dir():
        for cand in sorted(opt.glob("node-*/npm.cmd"), reverse=True):
            return str(cand)
    return None


def _find_cargo_env() -> tuple[str | None, dict[str, str]]:
    env = os.environ.copy()
    cargo_bin = Path.home() / ".cargo" / "bin"
    mingw_bin = Path.home() / ".local" / "opt" / "mingw" / "bin"
    extra = [str(p) for p in (cargo_bin, mingw_bin) if p.is_dir()]
    if extra:
        env["PATH"] = os.pathsep.join(extra) + os.pathsep + env.get("PATH", "")
    cargo = shutil.which("cargo", path=env["PATH"])
    return cargo, env


def run_python_suite(tests: list[str], label: str) -> bool:
    _print_banner(label)
    failed: list[str] = []
    for rel in tests:
        p = ROOT / rel
        if not p.is_file():
            print(f"[SKIP] 缺失测试文件: {rel}")
            failed.append(rel)
            continue
        ok, out = _run([sys.executable, str(p)], ROOT)
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {rel}")
        if not ok:
            print(out.strip())
            failed.append(rel)
    return len(failed) == 0


def run_frontend_layer() -> bool:
    _print_banner("frontend (OJO 静态红线审计 + typecheck + Vite build)")
    fe_dir = ROOT / "frontend"
    if not fe_dir.is_dir():
        print("[FAIL] 缺少 frontend/ 目录")
        return False

    # 1. OJO 设计规范与 uiverse-io/galaxy MIT 署名扫描
    scan_files = [fe_dir / "index.html", *sorted((fe_dir / "src").rglob("*.ts*")), *sorted((fe_dir / "src").rglob("*.css"))]
    violations: list[str] = []
    for fp in scan_files:
        text = fp.read_text(encoding="utf-8", errors="replace")
        for pat, reason in BANNED_FRONTEND_PATTERNS:
            if re.search(pat, text, flags=re.IGNORECASE):
                violations.append(f"{fp.relative_to(ROOT)}: {reason}")

    ui_dir = fe_dir / "src" / "components" / "ui"
    for comp in ("Button.tsx", "Dropzone.tsx", "Switch.tsx", "WaveLoader.tsx", "Badge.tsx", "Card.tsx"):
        cf = ui_dir / comp
        if not cf.is_file() or "uiverse-io/galaxy" not in cf.read_text(encoding="utf-8"):
            violations.append(f"{cf.relative_to(ROOT)}: 缺少 uiverse-io/galaxy MIT 来源署名")

    css_text = (fe_dir / "src" / "styles" / "global.css").read_text(encoding="utf-8")
    if "prefers-reduced-motion" not in css_text or "tabular-nums" not in css_text:
        violations.append("frontend/src/styles/global.css: 缺少 prefers-reduced-motion 或 tabular-nums 规则")

    if violations:
        print("[FAIL] OJO 前端规范校验未通过:")
        for v in violations:
            print("  -", v)
        return False
    print("[PASS] OJO 静态红线、深色主题与 uiverse-io/galaxy MIT 署名审计")

    npm = _find_npm()
    if not npm:
        print("[FAIL] 未找到 npm")
        return False

    node_dir = str(Path(npm).parent)
    env = os.environ.copy()
    env["PATH"] = node_dir + os.pathsep + env.get("PATH", "")

    for script_name in ("typecheck", "build"):
        ok, out = _run([npm, "run", script_name], fe_dir, env=env)
        print(f"[{'PASS' if ok else 'FAIL'}] npm run {script_name}")
        if not ok:
            print(out.strip())
            return False
    return True


def run_rust_layer() -> bool:
    _print_banner("rust (Tauri 2 cargo test)")
    tauri_dir = ROOT / "src-tauri"
    if not tauri_dir.is_dir():
        print("[FAIL] 缺少 src-tauri/ 目录")
        return False
    cargo, env = _find_cargo_env()
    if not cargo:
        print("[FAIL] 未找到 cargo")
        return False
    ok, out = _run([cargo, "test"], tauri_dir, env=env)
    print(f"[{'PASS' if ok else 'FAIL'}] cargo test (src-tauri)")
    if not ok:
        print(out.strip())
    return ok


def check_pyside6_retired() -> bool:
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    chk = (ROOT / "bootstrap" / "check_env.py").read_text(encoding="utf-8")
    for name in ("PySide6-Essentials", "PySide6-Addons", "shiboken6"):
        if name in req or f'"{name}"' in chk:
            print(f"[FAIL] {name} 尚未从 requirements.txt / bootstrap/check_env.py 移除")
            return False
    print("[PASS] PySide6 依赖已从打包与环境清单完整退场")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="omip v1.0.0 分层自动化测试")
    parser.add_argument(
        "--layer",
        choices=["all", "core", "server", "frontend", "rust"],
        default="all",
        help="要执行的测试层级",
    )
    args = parser.parse_args()

    results: list[bool] = []
    if args.layer in ("all", "core"):
        results.append(check_pyside6_retired())
        results.append(run_python_suite(CORE_TESTS, "core (核心引擎 + 硬伤修复 + 更新器 + 回归)"))
    if args.layer in ("all", "server"):
        results.append(run_python_suite(SERVER_TESTS, "server (TaskRunner + FastAPI + WS 首帧鉴权)"))
    if args.layer in ("all", "frontend"):
        results.append(run_frontend_layer())
    if args.layer in ("all", "rust"):
        results.append(run_rust_layer())

    all_ok = all(results)
    print("\n" + ("ALL LAYERS PASSED" if all_ok else "SOME LAYERS FAILED"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
