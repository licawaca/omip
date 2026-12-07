"""P2 BPM 回归（纯 Python）：自动估算、静音拒绝与 MIDI tempo 导出。

    python tests/test_p2_bpm.py
"""

from __future__ import annotations

import os
import sys
import pathlib
import shutil
import tempfile

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from midi_ai.config import ensure_dirs, patch_runtime_env  # noqa: E402
from midi_ai.core.bpm import BpmEstimate, bpm_candidates, detect_bpm  # noqa: E402
from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack, export_midi  # noqa: E402

SAMPLE = ROOT / "_research" / "test_so_sick_like.wav"


def main() -> int:
    ensure_dirs()
    patch_runtime_env()

    # ---------------------------------------------------------- D01 检测本身
    est = detect_bpm(SAMPLE)
    assert isinstance(est, BpmEstimate)
    assert 20.0 <= est.bpm <= 400.0, est.bpm
    assert 0.0 <= est.confidence <= 1.0, est.confidence
    assert est.method == "librosa.beat", est.method
    assert "估算" in est.describe(), est.describe()
    for alt in est.alternatives:
        assert 30.0 <= alt <= 300.0, alt
        assert abs(alt - est.bpm) > 0.6, (alt, est.bpm)
    cands = bpm_candidates(est.bpm)
    assert cands and cands[0] == est.bpm, cands
    print(f"  D01 估算 = {est.bpm} BPM（可信度 {est.confidence:.2f}）：PASS")

    # 静音必须报错而不是伪造数值
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_bpm_"))
    try:
        silent = tmp / "silent.wav"
        import numpy as np  # noqa: PLC0415
        import soundfile as sf  # noqa: PLC0415
        sf.write(silent, np.zeros(22050 * 2, dtype=np.float32), 22050)
        try:
            detect_bpm(silent)
        except ValueError:
            print("  D01 静音音频不返回伪值：PASS")
        else:
            raise AssertionError("静音音频应抛 ValueError")

        # 导出时写入自定义 BPM 且不改变音符绝对时间
        project = MidiProject(
            tracks=[MidiTrack(name="Piano", notes=[
                MidiNote(start=1.0, end=1.5, pitch=60),
                MidiNote(start=2.0, end=2.5, pitch=62),
            ])],
            tempo=88.0,
        )
        out = tmp / "export.mid"
        export_midi(project, out)
        import mido  # noqa: PLC0415

        tempo_us = [m.tempo for m in mido.MidiFile(str(out)).tracks[0] if m.type == "set_tempo"]
        assert tempo_us, "导出文件缺少 tempo 事件"
        assert abs(tempo_us[0] - int(round(60000000 / 88))) < 500, tempo_us[0]
        reloaded = MidiProject.load(out)
        assert abs(reloaded.tracks[0].notes[0].start - 1.0) < 0.02
        print("  D02 导出使用自定义 BPM 且音符时间守恒：PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("P2 BPM 回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
