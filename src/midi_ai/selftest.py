"""离线自检：不创建窗口，跑一条音频的完整链路。

用法（开发态）：
    .venv\\Scripts\\python.exe main.py --selftest
    .venv\\Scripts\\python.exe main.py --selftest --audio some.wav --engine aria_amt

用法（打包态）：
    omip.exe --selftest

输出：``[selftest]`` 前缀的进度行 + 一行 ``SELFTEST_RESULT {...}`` JSON。
退出码 0 = 通过（MIDI + WAV 都产出且音符数 > 0）。
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
import wave

from .config import (
    DEFAULT_SOUNDFONT,
    MODEL_DIR,
    OUTPUT_DIR,
    PACKAGE_DIR,
    PROJECT_ROOT,
    USER_DATA_DIR,
    aria_amt_weight_path,
    default_device,
    ensure_dirs,
    resolve_soundfont,
    transkun_conf_path,
    transkun_weight_path,
)
from .exceptions import MidiAiError
from .logging_setup import get_logger, setup_logging

log = get_logger("selftest")


def _synth_audio(path: pathlib.Path, seconds: float = 8.0, sr: int = 44100) -> pathlib.Path:
    """合成一段带旋律的 WAV，作为没有测试音频时的输入。"""
    import numpy as np

    # C 大调音阶上下行 + 简单和弦垫底，给转写模型可辨识的音高序列
    melody = [261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88, 523.25,
              523.25, 493.88, 440.00, 392.00, 349.23, 329.63, 293.66, 261.63]
    beat = 0.5  # 每个音 0.5 s
    total = int(seconds * sr)
    buf = np.zeros(total, dtype=np.float64)
    per = int(beat * sr)
    for i, freq in enumerate(melody):
        start = i * per
        if start >= total:
            break
        n = min(per, total - start)
        t = np.arange(n) / sr
        env = np.minimum(1.0, np.arange(n) / (0.02 * sr)) * np.exp(-2.2 * t / beat)
        buf[start:start + n] += 0.35 * env * np.sin(2 * math.pi * freq * t)
        # 低八度垫底
        buf[start:start + n] += 0.12 * env * np.sin(2 * math.pi * (freq / 2) * t)
    # 轻微淡出
    fade = int(0.05 * sr)
    if total > fade:
        buf[-fade:] *= np.linspace(1.0, 0.0, fade)
    pcm = np.clip(buf, -1.0, 1.0)
    pcm16 = (pcm * 32767).astype("<i2")
    stereo = np.repeat(pcm16[:, None], 2, axis=1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(stereo.tobytes())
    return path


def _report(tag: str, **fields: object) -> None:
    print(f"[selftest] {tag}: {json.dumps(fields, ensure_ascii=False)}", flush=True)


def run_selftest(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="MIDI AI Studio --selftest")
    parser.add_argument("--audio", default="", help="输入音频；缺省则合成 8 s 旋律")
    parser.add_argument("--out", default="", help="输出目录；缺省用临时目录")
    parser.add_argument("--engine", default="transkun",
                        choices=["transkun", "aria_amt"])
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "xpu", "cpu"])
    parser.add_argument("--seconds", type=float, default=8.0, help="合成音频时长")
    # main() 会把 --selftest 一起传进来，先剔掉再交给 argparse
    raw = [a for a in (list(sys.argv[1:]) if argv is None else list(argv))
           if a != "--selftest"]
    args = parser.parse_args(raw)

    from .config import patch_runtime_env

    patch_runtime_env()
    setup_logging()

    ensure_dirs()
    work = pathlib.Path(args.out) if args.out else pathlib.Path(
        __import__("tempfile").gettempdir()) / "midi_ai_selftest"
    work.mkdir(parents=True, exist_ok=True)

    _report("env", python=sys.executable, version=sys.version.split()[0],
            frozen=getattr(sys, "frozen", False), meipass=getattr(sys, "_MEIPASS", ""))
    _report("paths", project_root=str(PROJECT_ROOT), package_dir=str(PACKAGE_DIR),
            output_dir=str(OUTPUT_DIR), user_data_dir=str(USER_DATA_DIR),
            model_dir=str(MODEL_DIR))
    _report("weights", transkun=str(transkun_weight_path()),
            transkun_conf=str(transkun_conf_path()),
            aria_amt=str(aria_amt_weight_path()))
    _report("soundfont", default=str(DEFAULT_SOUNDFONT),
            resolved=str(resolve_soundfont() or ""))

    audio = pathlib.Path(args.audio) if args.audio else _synth_audio(work / "_selftest_input.wav", args.seconds)
    if not audio.is_file():
        print(f"[selftest] 输入音频不存在：{audio}", flush=True)
        return 2

    from .core.audio import decode_wav, is_pcm16_wav, probe_audio, task_work_dir
    from .core.midi_project import export_midi
    from .core.playback import MidiRenderer
    from .core.postprocess import process_project
    from .core.transcription import (
        TranscribeParams,
        get_transcriber,
        read_audio_for_transkun,
    )

    device = default_device() if args.device == "auto" else args.device
    params = TranscribeParams(device=device)

    t0 = time.time()
    try:
        info = probe_audio(audio)
        _report("probe", seconds=round(info.duration, 2), sample_rate=info.sample_rate,
                channels=info.channels)

        work_dir = task_work_dir("selftest")
        wav = work_dir / "input.wav"
        if wav.exists():
            wav.unlink()
        wav = decode_wav(audio, out_path=wav)
        _report("decode", wav=str(wav), wav_bytes=wav.stat().st_size,
                pcm16=is_pcm16_wav(wav), elapsed=round(time.time() - t0, 2))

        t_read = time.time()
        fs, audio_data = read_audio_for_transkun(wav)
        import numpy as np

        _report("read", fs=fs, shape=list(audio_data.shape),
                pcm16=is_pcm16_wav(wav),
                min=round(float(np.min(audio_data)), 4),
                max=round(float(np.max(audio_data)), 4),
                absmean=round(float(np.abs(audio_data).mean()), 4),
                elapsed=round(time.time() - t_read, 2))

        raw_midi = work / f"selftest_{args.engine}_raw.mid"
        t1 = time.time()
        project = get_transcriber(args.engine).transcribe(
            wav, raw_midi, params, lambda f, s="": _report("progress", frac=round(f, 3), stage=s),
            lambda: False,
        )
        _report("transcribe", engine=args.engine, notes=project.note_count,
                tracks=project.track_count, elapsed=round(time.time() - t1, 2),
                programs=sorted({tr.program for tr in project.tracks}),
                drums=any(tr.is_drum for tr in project.tracks))

        project = process_project(project)
        midi_path = work / f"selftest_{args.engine}.mid"
        export_midi(project, midi_path)
        _report("export", midi=str(midi_path), midi_bytes=midi_path.stat().st_size,
                notes=project.note_count)

        wav_path = work / f"selftest_{args.engine}_preview.wav"
        t2 = time.time()
        MidiRenderer(resolve_soundfont()).render(midi_path, wav_path)
        _report("render", wav=str(wav_path), wav_bytes=wav_path.stat().st_size,
                elapsed=round(time.time() - t2, 2))
    except MidiAiError as exc:
        print(f"[selftest] 失败：{type(exc).__name__}: {exc}", flush=True)
        print(f"SELFTEST_RESULT {json.dumps({'ok': False, 'error': f'{type(exc).__name__}: {exc}'})}",
              flush=True)
        return 1
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        print(f"SELFTEST_RESULT {json.dumps({'ok': False, 'error': f'{type(exc).__name__}: {exc}'})}",
              flush=True)
        return 1

    ok = (midi_path.stat().st_size > 0 and wav_path.stat().st_size > 0
          and project.note_count > 0)
    result = {
        "ok": ok,
        "engine": args.engine,
        "device": device,
        "notes": project.note_count,
        "tracks": project.track_count,
        "midi": str(midi_path),
        "wav": str(wav_path),
        "elapsed": round(time.time() - t0, 2),
    }
    print(f"SELFTEST_RESULT {json.dumps(result, ensure_ascii=False)}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run_selftest())
