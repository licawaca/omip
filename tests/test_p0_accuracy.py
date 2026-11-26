"""P0-10 转写准确度回归：真实音频 + 默认参数 + 后处理损失上限。

用法：
    python tests/test_p0_accuracy.py
    python tests/test_p0_accuracy.py --audio tests/fixtures/example.wav
    python tests/test_p0_accuracy.py --segment-compare

断言（不伪造准确率）：
1. Transkun 默认参数（segment 16s / hop 8s / minimum_note_length 60ms）能转出音符。
2. 默认后处理移除的音符不超过原始输出的 15%。
3. 原始输出与后处理结果都被保留（raw/final 两份 MIDI）。
4. 可选：小分段（8s/4s）结果不应比默认参数丢失超过 50%。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile
import time
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from midi_ai.config import default_device  # noqa: E402
from midi_ai.core.audio import default_decoder  # noqa: E402
from midi_ai.core.midi_project import export_midi  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.postprocess import DEFAULT_PARAMS, process_project  # noqa: E402
from midi_ai.core.transcription import TranscribeParams, get_transcriber  # noqa: E402
from midi_ai.core.transcription_quality import evaluate_postprocess, note_stats  # noqa: E402

import _models_fixture  # noqa: E402


def _transcribe(audio_path: pathlib.Path, work: pathlib.Path, tag: str, segment: float,
                hop: float, device: str):
    wav = default_decoder().wav_path(str(audio_path))
    out_midi = work / f"accuracy_{tag}.mid"
    params = TranscribeParams(
        device=device,
        segment_size=segment,
        segment_hop=hop,
        minimum_note_length=60.0,
    )
    started = time.time()
    project = get_transcriber("transkun", default_model_manager()).transcribe(
        str(wav), str(out_midi), params, lambda f, s: None, lambda: False
    )
    elapsed = time.time() - started
    return project, out_midi, elapsed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", default=str(ROOT / "_research" / "audio" / "_p1_minuet_20s.wav"))
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--workdir", default="")
    parser.add_argument("--segment-compare", action="store_true")
    args = parser.parse_args()

    model_tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p0_acc_models_"))
    settings_backup = _models_fixture.install(
        model_tmp, real_from=_models_fixture.real_models_dir(ROOT))

    audio = pathlib.Path(args.audio)
    if not audio.exists():
        print(f"P0-10 回归：SKIP（缺少测试音频 {audio}）")
        return 0

    work = pathlib.Path(args.workdir) if args.workdir else pathlib.Path(tempfile.mkdtemp(prefix="midi_p0_accuracy_"))
    work.mkdir(parents=True, exist_ok=True)

    raw, raw_midi, elapsed = _transcribe(audio, work, "default", 16.0, 8.0, args.device)
    final = process_project(raw, DEFAULT_PARAMS)
    final_midi = work / "accuracy_default_final.mid"
    export_midi(final, str(final_midi))

    raw_stats = note_stats(raw)
    final_stats = note_stats(final)
    removed = raw.note_count - final.note_count
    removed_ratio = removed / raw.note_count if raw.note_count else 0.0
    ev = evaluate_postprocess(raw, final)

    print(f"音频: {audio.name}")
    print(f"Transkun 16s/8s: {elapsed:.1f}s")
    print(f"原始输出: {json.dumps(raw_stats, ensure_ascii=False)}")
    print(f"后处理: {json.dumps(final_stats, ensure_ascii=False)}")
    print(f"移除: {removed} ({removed_ratio:.1%})")
    print(f"后处理评估: {json.dumps(ev, ensure_ascii=False)}")
    print(f"保留文件: {raw_midi.name}, {final_midi.name}")

    assert raw.note_count >= 50, f"原始输出音符过少: {raw.note_count}"
    assert final.note_count >= 50, f"后处理输出音符过少: {final.note_count}"
    assert removed_ratio <= 0.15, f"后处理移除比例过高: {removed_ratio:.1%}"
    assert raw_midi.exists() and final_midi.exists(), "原始/后处理 MIDI 必须都保留"

    if args.segment_compare:
        small, small_midi, small_elapsed = _transcribe(audio, work, "small", 8.0, 4.0, args.device)
        small_final = process_project(small, DEFAULT_PARAMS)
        print(f"Transkun 8s/4s: {small_elapsed:.1f}s, raw={small.note_count}, final={small_final.note_count}")
        assert small_final.note_count >= 0.5 * final.note_count, (
            f"小分段结果丢失过多: {small_final.note_count} vs {final.note_count}"
        )

    print("P0-10 转写回归：PASS")
    _models_fixture.restore(settings_backup)
    shutil.rmtree(model_tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
