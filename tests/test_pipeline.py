"""端到端联调测试（无 GUI）：真实音频 → 分离 → 转写 → 后处理 → 导出 → 渲染。

    python tests/test_pipeline.py [音频路径 ...]

默认使用 ``_research/audio`` 中的钢琴文件与钢琴人声文件各一条。
"""

from __future__ import annotations

import os
import sys
import time
import pathlib
import tempfile
import shutil

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from midi_ai.config import OUTPUT_DIR, default_device, ensure_dirs, patch_runtime_env  # noqa: E402
from midi_ai.core.audio import default_decoder, probe_audio, waveform_peaks  # noqa: E402
from midi_ai.core.midi_project import export_midi  # noqa: E402
from midi_ai.core.playback import MidiRenderer  # noqa: E402
from midi_ai.core.postprocess import process_project  # noqa: E402
from midi_ai.core.separation import DemucsSeparator  # noqa: E402
from midi_ai.core.transcription import get_transcriber  # noqa: E402
from midi_ai.core.gpu import gpu_stats  # noqa: E402

import _models_fixture  # noqa: E402

ensure_dirs()
patch_runtime_env()


def progress(frac: float, stage: str) -> None:
    print(f"    [{frac * 100:5.1f}%] {stage}", flush=True)


def run_one(path: pathlib.Path, out_dir: pathlib.Path, with_separation: bool) -> None:
    print(f"\n=== {path.name} ===")
    t0 = time.time()

    info = probe_audio(path)
    print(f"  探测: {info.describe()}")

    peaks = waveform_peaks(path, buckets=800)
    print(f"  波形: {peaks.shape}, min={peaks[:, 0].min():.3f}, max={peaks[:, 1].max():.3f}")

    device = default_device()
    print(f"  设备: {device} | {gpu_stats().describe()}")

    src = path
    if with_separation:
        stem_dir = out_dir / "stems" / path.stem
        stems = DemucsSeparator().separate(path, stem_dir, device, progress)
        print(f"  分离: {len(stems)} 条 → {[s.key for s in stems]}")
        src = next(s.path for s in stems if s.key == "other")

    wav = default_decoder().wav_path(src)
    print(f"  解码: {wav} ({wav.stat().st_size / 1024:.1f} KB)")

    transcriber = get_transcriber("transkun")
    from midi_ai.core.transcription import TranscribeParams  # noqa: E402

    raw_midi = out_dir / f"{path.stem}_raw.mid"
    project = transcriber.transcribe(
        wav,
        raw_midi,
        TranscribeParams(device=device),
        progress_cb=progress,
    )
    print(f"  转写: {project.note_count} 音符, {project.duration:.2f}s, 音域 {project.tracks[0].pitch_range}")

    processed = process_project(project)
    print(f"  后处理: {processed.note_count} 音符")

    final_midi = out_dir / f"{path.stem}.mid"
    export_midi(processed, final_midi)
    print(f"  导出: {final_midi} ({final_midi.stat().st_size} B)")

    renderer = MidiRenderer()
    wav_out = out_dir / f"{path.stem}_preview.wav"
    renderer.render(final_midi, wav_out, progress_cb=progress)
    print(f"  渲染: {wav_out} ({wav_out.stat().st_size / 1024 / 1024:.2f} MB)")

    print(f"  用时: {time.time() - t0:.1f}s | 峰值显存: {gpu_stats().describe()}")


def main() -> int:
    args = sys.argv[1:]
    if args:
        files = [pathlib.Path(a) for a in args]
    else:
        audio = ROOT / "_research" / "audio"
        files = [
            audio / "Bach, JS - Minuet in G (Piano Performance by eldüendesüarez).wav",
            audio / "Viva la FAI (piano-vocals).opus",
        ]

    out_dir = OUTPUT_DIR / "test_pipeline"
    out_dir.mkdir(parents=True, exist_ok=True)

    model_tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_pipeline_models_"))
    settings_backup = _models_fixture.install(
        model_tmp, real_from=_models_fixture.real_models_dir(ROOT))

    ok = 0
    for i, f in enumerate(files):
        if not f.exists():
            print(f"跳过（不存在）：{f}")
            continue
        try:
            run_one(f, out_dir, with_separation=(i == len(files) - 1))
            ok += 1
        except Exception as exc:
            import traceback  # noqa: PLC0415
            print(f"  失败：{type(exc).__name__}: {exc}")
            traceback.print_exc()

    print(f"\n完成 {ok}/{len(files)} 条")
    _models_fixture.restore(settings_backup)
    shutil.rmtree(model_tmp, ignore_errors=True)
    return 0 if ok == len(files) else 1


if __name__ == "__main__":
    raise SystemExit(main())
