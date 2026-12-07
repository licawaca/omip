#!/usr/bin/env python
"""MIDI AI Studio 依赖自检引擎。

用法::

    python bootstrap\\check_env.py            # 人类可读报告
    python bootstrap\\check_env.py --json     # 机器可读 JSON（供 setup.ps1 / 启动器增量补装）
    python bootstrap\\check_env.py --quiet    # 只返回退出码，不打印报告

退出码：``0`` 全部齐全；``1`` 有缺失 / 版本不符；``2`` 自身用法错误。

设计约定：

- 以**当前解释器**（``sys.executable``）的 ``importlib.metadata`` 为准，
  启动器用 ``.venv\\Scripts\\python.exe`` 调用本脚本，因此检查的就是
  随包虚拟环境，而不是开发机全局 Python。
- ``onnxruntime`` 允许由发行版 ``onnxruntime-gpu`` 提供（CUDA 版包名不同、
  导入名相同）。
- ``ffmpeg`` 只做提示标记（``warnings``），不参与退出码：缺少时仍可启动，
  仅部分音频格式解码受限。
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import sys
from importlib import metadata as importlib_metadata

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
VENV_DIR = ROOT / ".venv"
VENV_PYTHON = VENV_DIR / "Scripts" / "python.exe"

#: 发行版名 -> (版本约束, 说明)。约束支持 ``==`` / ``>=`` / ``*``。
REQUIRED: dict[str, tuple[str, str]] = {
    "torch": ("*", "深度学习框架（按显卡档位选择 cu128 / cu124 / rocm / xpu / cpu 构建）"),
    "torchaudio": ("*", "音频读取、重采样与 Mel 频谱"),
    "setuptools": ("==80.9.0", "固定构建工具版本，避免旧版打包缺文件"),
    "transkun": ("==2.0.1", "钢琴转写主力模型 Transkun 2.0"),
    "safetensors": (">=0.4", "Aria-AMT 钢琴旗舰权重加载"),
    # transkun 以 --no-deps 安装，其真实导入链需要的子依赖在此单独锁定。
    "moduleconf": ("*", "Transkun 模型配置解析"),
    "mir-eval": (">=0.6", "Transkun Evaluation 导入依赖"),
    "pydub": ("*", "Transkun 音频读取（readAudio）"),
    "pyyaml": (">=5.1", "Demucs 与 BS-RoFormer 模型配置解析"),
    "tqdm": (">=4.60", "转写与分离进度条"),
    "demucs": (">=4.0", "音源分离 htdemucs / htdemucs_ft"),
    "einops": (">=0.8", "BS-RoFormer 张量重排"),
    "rotary-embedding-torch": (">=0.8", "BS-RoFormer RoPE 旋转位置编码"),
    "fastapi": (">=0.115", "本地 AI 后端 HTTP REST 服务"),
    "uvicorn": (">=0.30", "本地 ASGI 服务器"),
    "websockets": (">=12.0", "实时任务进度 WebSocket"),
    "cryptography": (">=42.0", "更新器 Ed25519 签名校验"),
    "mido": (">=1.2", "MIDI 读写"),
    "pretty_midi": ("*", "MIDI 时间 / 音符处理"),
    "tinysoundfont": (">=0.3.0", "SF3 软波表回放"),
    "scipy": (">=1.10", "信号处理"),
    "librosa": (">=0.10", "音频分析与静音检测"),
    "soundfile": (">=0.12", "WAV 读写"),
    "soxr": (">=1.0", "高质量音频重采样"),
}

#: 允许互为等价提供者的发行版名（首个命中即视为已安装）。
PROVIDERS: dict[str, tuple[str, ...]] = {}

#: 可选增强包（缺失时不阻断启动，但会在检查报告中提示）。
OPTIONAL: dict[str, tuple[str, str]] = {
    "beat-this": ("*", "Beat This 真实节拍与强拍追踪（未装时回退 librosa/MIDI 追踪）"),
}


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).strip().lower()


def _version_tuple(text: str) -> tuple[int, ...]:
    parts = [int(p) for p in re.findall(r"\d+", text)[:4]]
    while len(parts) < 4:
        parts.append(0)
    return tuple(parts)


def _parse_constraint(spec: str) -> tuple[str, str]:
    spec = (spec or "*").strip()
    if spec in ("", "*"):
        return ("*", "")
    match = re.match(r"^(==|>=|<=|>|<)\s*(.+)$", spec)
    if not match:
        return ("*", "")
    return (match.group(1), match.group(2).strip())


def _satisfies(installed: str, spec: str) -> bool:
    op, want = _parse_constraint(spec)
    if op == "*":
        return True
    have = _version_tuple(installed)
    target = _version_tuple(want)
    if op == "==":
        return have[: len(target)] == target
    if op == ">=":
        return have >= target
    if op == ">":
        return have > target
    if op == "<=":
        return have <= target
    if op == "<":
        return have < target
    return True


def _distribution_version(dist_name: str) -> str | None:
    """按规范化名查询发行版版本，未安装返回 ``None``。"""
    try:
        return importlib_metadata.version(dist_name)
    except importlib_metadata.PackageNotFoundError:
        return None
    except Exception:  # noqa: BLE001 - 损坏的元数据当作未安装
        return None


def _resolve_distribution(dist_name: str) -> tuple[str | None, str | None]:
    """返回 ``(实际命中的发行版名, 版本)``。"""
    for candidate in PROVIDERS.get(_norm(dist_name), (dist_name,)):
        version = _distribution_version(candidate)
        if version:
            return (candidate, version)
    return (None, None)


def find_ffmpeg() -> str | None:
    """查找 ffmpeg：先软件内用户安装目录，再随包 ``tools\\ffmpeg\\ffmpeg.exe``，最后系统 PATH。"""
    local_app = os.environ.get("LOCALAPPDATA") or ""
    candidates: list[pathlib.Path] = []
    if local_app:
        candidates.append(pathlib.Path(local_app) / "omip" / "tools" / "ffmpeg" / "ffmpeg.exe")
    candidates.append(ROOT / "tools" / "ffmpeg" / "ffmpeg.exe")
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    found = shutil.which("ffmpeg")
    if found:
        return found
    return None


def inspect(verbose: bool = True) -> dict:
    """执行检查并返回结构化结果。"""
    problems: list[dict] = []
    installed: list[dict] = []

    for dist_name, (constraint, desc) in REQUIRED.items():
        real_name, version = _resolve_distribution(dist_name)
        if real_name is None:
            problems.append({
                "name": dist_name,
                "constraint": constraint,
                "installed": None,
                "provider": None,
                "reason": "missing",
                "detail": f"未安装（需要 {constraint or '任意版本'}）：{desc}",
            })
            continue
        item = {
            "name": dist_name,
            "constraint": constraint,
            "installed": version,
            "provider": real_name,
        }
        if not _satisfies(version, constraint):
            item["reason"] = "version_mismatch"
            item["detail"] = (
                f"版本不符（需要 {constraint}，当前 {version}）：{desc}")
            problems.append(item)
        else:
            installed.append(item)

    warnings: list[dict] = []
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        warnings.append({
            "name": "ffmpeg",
            "detail": "系统 PATH 与软件内工具目录均未找到 ffmpeg；"
                      "不阻断启动，可在「设置/导出」内一键安装 LGPL 版 FFmpeg。",
        })
    for opt_name, (opt_spec, opt_desc) in OPTIONAL.items():
        real_opt, opt_ver = _resolve_distribution(opt_name)
        if real_opt is None or (opt_ver and not _satisfies(opt_ver, opt_spec)):
            warnings.append({
                "name": opt_name,
                "detail": f"未安装可选增强依赖（不影响启动）：{opt_desc}",
            })

    gpu_backend = "cpu"
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            gpu_backend = "rocm" if getattr(getattr(torch, "version", None), "hip", None) else "cuda"
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            gpu_backend = "xpu"
    except Exception:  # noqa: BLE001
        gpu_backend = "cpu"

    legacy_amd_gpu = ""
    if gpu_backend == "cpu" and os.name == "nt":
        try:
            import winreg  # noqa: PLC0415

            adapters: list[str] = []
            cls_key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, cls_key) as root:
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
                            d = str(val or "").strip()
                            if d:
                                adapters.append(d)
                    except OSError:
                        continue
            if not any(re.search(r"\b(?:NVIDIA|GeForce|Quadro|TITAN|GTX|RTX)\b", a, re.I) for a in adapters):
                for a in adapters:
                    if re.search(r"\b(?:AMD|Radeon)\b", a, re.I) and not re.search(
                        r"RX\s*7\d{3}|RX\s*9\d{3}|Radeon\s+PRO\s+W7\d{3}|Radeon\s+8[89]0M|Radeon\s+80[56]0S|AI\s*Max",
                        a,
                        re.I,
                    ):
                        legacy_amd_gpu = a
                        break
        except Exception:  # noqa: BLE001
            legacy_amd_gpu = ""

    result = {
        "ok": not problems,
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "venv": str(VENV_DIR),
        "venv_python_exists": VENV_PYTHON.is_file(),
        "gpu_backend": gpu_backend,
        "legacy_amd_gpu": legacy_amd_gpu,
        "installed_count": len(installed),
        "problems": problems,
        "warnings": warnings,
        "ffmpeg": ffmpeg,
    }
    return result


def render_human(result: dict) -> str:
    lines = [
        "omip 依赖自检",
        f"Python: {result['python']} ({result['python_version']})",
        f"虚拟环境: {result['venv']}",
    ]
    if result["problems"]:
        lines.append(f"缺失 / 版本不符 {len(result['problems'])} 项：")
        for item in result["problems"]:
            lines.append(f"  - {item['name']}: {item['detail']}")
    else:
        lines.append(f"依赖齐全：已安装并满足版本约束 {result['installed_count']} 项。")
    for warn in result["warnings"]:
        lines.append(f"提示: {warn['name']} - {warn['detail']}")
    if result.get("gpu_backend") == "cpu" and result.get("legacy_amd_gpu"):
        lines.append(
            f"提示: 检测到 AMD RX 6000 或更早显卡（{result['legacy_amd_gpu']}），"
            "Windows 官方 PyTorch ROCm 7.2 仅支持 RX 7000/9000；通用运行将使用 CPU 模式（配置原生 GGUF 侧车后可启用 Vulkan 加速）。"
        )
    lines.append(
        "结果：通过（退出码 0）" if result["ok"]
        else f"结果：缺少 {len(result['problems'])} 项依赖（退出码 1）")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="MIDI AI Studio 运行环境依赖自检（支持增量补装清单输出）")
    parser.add_argument("--json", action="store_true",
                        help="输出 JSON 结构化结果")
    parser.add_argument("--quiet", action="store_true",
                        help="静默模式：不打印人类可读报告（JSON 模式仍输出）")
    args = parser.parse_args(argv)

    result = inspect()
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif not args.quiet:
        print(render_human(result))

    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
