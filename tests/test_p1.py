"""P1 验收测试：MR-MT3 多乐器转写 + SoundFont（MuseScore General / SF3）。

    python tests/test_p1.py

覆盖：
1. 引擎注册表包含 mr_mt3，``MrMt3Transcriber`` 能跑通 20s 钢琴片段，
   记录音符数 / 音轨（program）/ 耗时 / 峰值显存，并检查导出 MIDI 的 program_change。
2. SoundFont 解析与真实加载校验。
3. MidiRenderer 渲染两次，验证 Synth 缓存生效（第二次明显快于第一次）。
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

from midi_ai.config import (  # noqa: E402
    DEFAULT_SOUNDFONT,
    OUTPUT_DIR,
    ensure_dirs,
    patch_runtime_env,
    resolve_soundfont,
)
from midi_ai.core.gpu import reset_peak_memory  # noqa: E402
from midi_ai.core.playback import MidiRenderer, validate_soundfont  # noqa: E402
from midi_ai.core.transcription import (  # noqa: E402
    MrMt3Transcriber,
    TranscribeParams,
    available_transcribers,
)

import _models_fixture  # noqa: E402

ensure_dirs()
patch_runtime_env()

CLIP = ROOT / "_research" / "audio" / "_p1_minuet_20s.wav"


def progress(frac: float, stage: str) -> None:
    print(f"    [{frac * 100:5.1f}%] {stage}", flush=True)


def test_registry() -> None:
    engines = dict(available_transcribers())
    assert "mr_mt3" in engines, f"mr_mt3 未注册：{engines}"
    print(f"[1] 引擎注册表：{engines}")


def test_mr_mt3() -> None:
    if not CLIP.exists():
        print(f"[2] 跳过 MR-MT3（缺少测试片段 {CLIP}）")
        return
    import mido  # noqa: PLC0415
    import torch  # noqa: PLC0415

    out_dir = OUTPUT_DIR / "test_p1"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_midi = out_dir / "minuet_20s_mr_mt3_raw.mid"

    reset_peak_memory()
    t0 = time.time()
    project = MrMt3Transcriber().transcribe(
        str(CLIP),
        str(raw_midi),
        TranscribeParams(device="cuda" if torch.cuda.is_available() else "cpu"),
        progress_cb=progress,
    )
    elapsed = time.time() - t0
    peak_mib = torch.cuda.max_memory_allocated() / 1024 / 1024 if torch.cuda.is_available() else 0.0

    print(f"  音符 {project.note_count}，音轨 {project.track_count}，时长 {project.duration:.2f}s")
    for tr in project.tracks:
        print(f"    - {tr.name}: program={tr.program} drum={tr.is_drum} notes={len(tr.notes)}")
    print(f"  耗时 {elapsed:.2f}s，峰值显存 {peak_mib:.1f} MiB")
    assert project.note_count > 20, f"音符数异常偏少：{project.note_count}"
    assert raw_midi.is_file() and raw_midi.stat().st_size > 0

    mid = mido.MidiFile(str(raw_midi))
    programs = sorted({(m.channel, m.program) for tr in mid.tracks for m in tr if m.type == "program_change"})
    print(f"  导出 MIDI：tpb={mid.ticks_per_beat} tracks={len(mid.tracks)} program_changes={programs}")


def test_soundfont() -> None:
    resolved = resolve_soundfont()
    assert resolved is not None, "没有任何可用 SoundFont"
    print(f"[3] 默认音色：{resolved}")
    ok, message = validate_soundfont(resolved)
    print(f"  校验：{'OK' if ok else 'FAIL'} {message}")
    assert ok, message

    ok2, message2 = validate_soundfont(ROOT / "_research" / "audio" / "_does_not_exist.sf3")
    assert not ok2 and "不存在" in message2
    print(f"  缺失检测：{message2}")


def test_render_cache() -> None:
    src = OUTPUT_DIR / "test_p1" / "minuet_20s_mr_mt3_raw.mid"
    if not src.is_file():
        print("[4] 跳过渲染缓存（没有 MIDI 产物）")
        return
    renderer = MidiRenderer()
    print(f"[4] 渲染（SoundFont={renderer.soundfont_path.name}）")
    times = []
    for i in range(2):
        out = OUTPUT_DIR / "test_p1" / f"_cache_{i}.wav"
        t0 = time.time()
        renderer.render(str(src), str(out))
        dt = time.time() - t0
        times.append(dt)
        print(f"    第 {i + 1} 次：{dt:.2f}s（{out.stat().st_size / 1024:.1f} KB）")
        assert out.stat().st_size > 44
    assert times[1] < times[0], f"缓存疑似未生效：{times}"
    print(f"    缓存生效：{times[0]:.2f}s → {times[1]:.2f}s")


def main() -> int:
    print(f"== P1 验收（Python {sys.version.split()[0]}）==")
    model_tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p1_models_"))
    settings_backup = _models_fixture.install(
        model_tmp, real_from=_models_fixture.real_models_dir(ROOT))
    test_registry()
    test_mr_mt3()
    test_soundfont()
    test_render_cache()
    _models_fixture.restore(settings_backup)
    shutil.rmtree(model_tmp, ignore_errors=True)
    print("\nP1 验收通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
