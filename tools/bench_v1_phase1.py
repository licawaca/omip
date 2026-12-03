"""omip v1.0.0 阶段一 RTX 5070 8GB 三曲端到端验收实跑脚本。"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from midi_ai.config import DEFAULT_SOUNDFONT, ensure_dirs, patch_runtime_env  # noqa: E402
from midi_ai.core.gpu import empty_cache, reset_peak_memory  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.playback import MIDI_RENDER_VERSION, MidiRenderer  # noqa: E402
from midi_ai.core.postprocess import PostprocessParams, process_project  # noqa: E402
from midi_ai.core.separation import separate_audio  # noqa: E402
from midi_ai.core.transcription import TranscribeParams, get_transcriber  # noqa: E402

AUDIO_DIR = pathlib.Path(r"D:\gemini\midi\ceshimp3")
OUT_DIR = ROOT / "output" / "bench_v1_phase1"


def _query_nvsmi_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        )
        return int(out.strip().splitlines()[0].strip())
    except Exception:
        return 0


class VramMonitor:
    def __init__(self) -> None:
        self._stop = threading.Event()
        self.peak_nvsmi_mib = _query_nvsmi_used_mib()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            v = _query_nvsmi_used_mib()
            if v > self.peak_nvsmi_mib:
                self.peak_nvsmi_mib = v
            self._stop.wait(0.25)

    def __enter__(self):
        reset_peak_memory()
        self._th.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        self._th.join(timeout=1.0)


def _torch_peak_gib() -> tuple[float, float]:
    if not torch.cuda.is_available():
        return 0.0, 0.0
    alloc = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
    res = torch.cuda.max_memory_reserved(0) / (1024 ** 3)
    return alloc, res


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ensure_dirs()
    patch_runtime_env()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mm = default_model_manager()
    renderer = MidiRenderer(soundfont_path=DEFAULT_SOUNDFONT)
    ens = get_transcriber("ensemble_pro", mm)
    params = TranscribeParams(device="cuda", segment_hop=4.0)

    # ── 1. 《无尽幸福》：BS-RoFormer 6 轨分离 + piano 轨 Ensemble Pro ─────────
    song1 = AUDIO_DIR / "无尽幸福 - 凌晨一点的莱茵猫,二乘.mp3"
    print(f"\n=== [1/3] {song1.name} ===", flush=True)
    with VramMonitor() as mon1:
        t0 = time.time()
        stems = separate_audio(
            song1,
            OUT_DIR / "stems_wujinxingfu",
            model_key="bs_roformer_6s",
            device="cuda",
            model_manager=mm,
        )
        dt_sep = time.time() - t0
        alloc1, res1 = _torch_peak_gib()
    mm.unload_all()
    empty_cache()
    print(
        f"  [BS-RoFormer 6s] time={dt_sep:.1f}s | Torch alloc={alloc1:.2f}GB reserved={res1:.2f}GB | SysVRAM peak={mon1.peak_nvsmi_mib} MiB ({mon1.peak_nvsmi_mib/1024:.2f}GB)",
        flush=True,
    )
    for s in stems:
        print(f"    stem {s.key:8s}: rms={s.peak_rms:.5f} path={s.path.name}", flush=True)

    piano_stem = next(s for s in stems if s.key == "piano")
    with VramMonitor() as mon1t:
        t0 = time.time()
        raw1 = ens.transcribe(piano_stem.path, OUT_DIR / "wujinxingfu_raw.mid", params)
        dt_tr1 = time.time() - t0
        alloc1t, res1t = _torch_peak_gib()
    proc1 = process_project(raw1, PostprocessParams())
    proc1.save(OUT_DIR / "wujinxingfu_final.mid")
    wav1 = OUT_DIR / f"wujinxingfu_{MIDI_RENDER_VERSION}.wav"
    renderer.render_project(proc1, wav1)
    cc1 = sum(len(t.control_changes) for t in proc1.tracks)
    print(
        f"  [Ensemble Pro on piano] time={dt_tr1:.1f}s | notes={proc1.note_count} | CC={cc1} | Torch alloc={alloc1t:.2f}GB res={res1t:.2f}GB | SysVRAM peak={mon1t.peak_nvsmi_mib} MiB | render={renderer.last_render_stats.get('version')} rms={renderer.last_render_stats.get('output_rms_dbfs', 0):.1f}dBFS",
        flush=True,
    )

    # ── 2. 《月光奏鸣曲》：原曲直转 float32 + Ensemble Pro ───────────────────
    song2 = AUDIO_DIR / "月光奏鸣曲 - Ludwig van Beethoven.mp3"
    print(f"\n=== [2/3] {song2.name} ===", flush=True)
    with VramMonitor() as mon2:
        t0 = time.time()
        raw2 = ens.transcribe(song2, OUT_DIR / "moonlight_raw.mid", params)
        dt_tr2 = time.time() - t0
        alloc2, res2 = _torch_peak_gib()
    proc2 = process_project(raw2, PostprocessParams())
    proc2.save(OUT_DIR / "moonlight_final.mid")
    wav2 = OUT_DIR / f"moonlight_{MIDI_RENDER_VERSION}.wav"
    renderer.render_project(proc2, wav2)
    notes2 = proc2.tracks[0].notes
    early_ppp = sum(1 for n in notes2 if n.start < 60.0)
    late_fast = sum(1 for n in notes2 if n.start >= 300.0)
    cc2 = sum(len(t.control_changes) for t in proc2.tracks)
    print(
        f"  [Ensemble Pro original] time={dt_tr2:.1f}s | notes={proc2.note_count} (0-60s={early_ppp}, >=300s={late_fast}) | CC={cc2} | Torch alloc={alloc2:.2f}GB res={res2:.2f}GB | SysVRAM peak={mon2.peak_nvsmi_mib} MiB | render={renderer.last_render_stats.get('version')} rms={renderer.last_render_stats.get('output_rms_dbfs', 0):.1f}dBFS",
        flush=True,
    )

    # ── 3. 《诀别书》：原曲直转 float32 + Ensemble Pro ──────────────────────
    song3 = AUDIO_DIR / "诀别书 - 邓垚.mp3"
    print(f"\n=== [3/3] {song3.name} ===", flush=True)
    with VramMonitor() as mon3:
        t0 = time.time()
        raw3 = ens.transcribe(song3, OUT_DIR / "juebieshu_raw.mid", params)
        dt_tr3 = time.time() - t0
        alloc3, res3 = _torch_peak_gib()
    proc3 = process_project(raw3, PostprocessParams())
    proc3.save(OUT_DIR / "juebieshu_final.mid")
    wav3 = OUT_DIR / f"juebieshu_{MIDI_RENDER_VERSION}.wav"
    renderer.render_project(proc3, wav3)
    cc3 = sum(len(t.control_changes) for t in proc3.tracks)
    print(
        f"  [Ensemble Pro original] time={dt_tr3:.1f}s | notes={proc3.note_count} | CC={cc3} | Torch alloc={alloc3:.2f}GB res={res3:.2f}GB | SysVRAM peak={mon3.peak_nvsmi_mib} MiB | render={renderer.last_render_stats.get('version')} rms={renderer.last_render_stats.get('output_rms_dbfs', 0):.1f}dBFS",
        flush=True,
    )

    mm.unload_all()
    empty_cache()
    print("\nBENCH_V1_PHASE1_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
