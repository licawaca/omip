"""将上游 muscriptor.cpp CLI 适配包装为 omip JSON Lines 实时流式 Sidecar。

用法：可直接复制并打包为或由原生 wrapper 调用：
``python omip_sidecar_bridge.py --model ... --input ... --output ... --format jsonl``
当同目录存在上游 ``muscriptor-cli.exe`` / ``muscriptor.exe`` 时自动拉起并实时解析转换其 stdout/MIDI 产出。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def find_native_cli() -> pathlib.Path | None:
    here = pathlib.Path(__file__).resolve().parent
    for name in ("muscriptor-cli.exe", "muscriptor.exe", "muscriptor-cli", "muscriptor"):
        p = here / name
        if p.is_file():
            return p
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="omip muscriptor.cpp JSONL Sidecar Bridge")
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="vulkan")
    parser.add_argument("--format", default="jsonl")
    parser.add_argument("--instruments", default="")
    parser.add_argument("--resume-from", type=float, default=0.0)
    args = parser.parse_args(argv)

    native = find_native_cli()
    if native is None:
        emit({"type": "error", "message": "未找到底层 muscriptor.cpp 原生可执行文件 (muscriptor-cli.exe)"})
        return 2

    cmd = [
        str(native),
        str(args.input),
        "-m",
        str(args.model),
        "-d",
        str(args.device),
        "-f",
        "jsonl",
        "-o",
        "-",
    ]
    if args.instruments:
        cmd.extend(["--instruments", args.instruments])

    time_offset = max(0.0, float(args.resume_from or 0.0))
    if time_offset > 0.5:
        try:
            import soundfile as sf  # noqa: PLC0415

            audio_arr, sr = sf.read(str(args.input), dtype="float32")
            s_idx = int(round(time_offset * sr))
            if 0 < s_idx < len(audio_arr) - max(1, sr // 5):
                sliced_path = pathlib.Path(args.output).with_suffix(".slice.wav")
                sf.write(str(sliced_path), audio_arr[s_idx:], sr, subtype="FLOAT")
                cmd[1] = str(sliced_path)
            else:
                time_offset = 0.0
        except Exception:
            time_offset = 0.0

    emit({"type": "ready", "backend": args.device, "device": native.name})
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    step = 0
    for line in proc.stdout:
        txt = line.strip()
        if not txt:
            continue
        if txt.startswith("{"):
            try:
                ev = json.loads(txt)
                if isinstance(ev, dict) and time_offset > 0.0 and ("onset" in ev or "start" in ev):
                    if "onset" in ev:
                        ev["onset"] = float(ev["onset"]) + time_offset
                    if "offset" in ev:
                        ev["offset"] = float(ev["offset"]) + time_offset
                    if "start" in ev:
                        ev["start"] = float(ev["start"]) + time_offset
                    if "end" in ev:
                        ev["end"] = float(ev["end"]) + time_offset
                    txt = json.dumps(ev, ensure_ascii=False)
            except Exception:
                pass
            sys.stdout.write(txt + "\n")
            sys.stdout.flush()
            continue
        step += 1
        frac = min(0.95, 0.1 + 0.04 * step)
        emit(
            {
                "type": "progress",
                "progress": frac,
                "stage": txt[:80],
                "cursor_sec": round(time.monotonic() - t0, 2),
            }
        )

    rc = proc.wait()
    if rc != 0:
        emit({"type": "error", "message": f"muscriptor.cpp 退出码 {rc}"})
        return rc

    emit({"type": "done", "midi_path": str(args.output)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
