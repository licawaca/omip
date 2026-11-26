"""P2 状态与缓存回归：source_path_for 音源解析、clear() 清理临时渲染 WAV。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p2_state_cache.py

覆盖点：
- ``ImportedFile.source_path_for`` 按提交时音源精确解析本地路径，未命中回退原曲。
- ``AppState.clear()``（「重新导入」替换音频时）删除上一首的预览 / 分轨渲染
  WAV 与空的 ``*_tracks`` 目录，但保留 MIDI、原曲与 stems。
"""

from __future__ import annotations

import os
import shutil
import sys
import pathlib
import tempfile

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from midi_ai.config import ensure_dirs, patch_runtime_env  # noqa: E402
from midi_ai.core.audio import AudioInfo  # noqa: E402
from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.separation import Stem  # noqa: E402
from midi_ai.gui.state import AppState, TranscriptionResult  # noqa: E402

SAMPLE = ROOT / "_research" / "test_so_sick_like.wav"


def main() -> int:
    ensure_dirs()
    patch_runtime_env()

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p2_state_"))
    try:
        # ---------------------------------------------------------- S01 source_path_for
        song = tmp / "song.wav"
        shutil.copy(SAMPLE, song)
        other = tmp / "other.wav"
        shutil.copy(SAMPLE, other)
        state = AppState()
        item = state.add_file(AudioInfo(path=str(song), duration=20.0,
                                        sample_rate=44100, channels=2))
        item.stems = [Stem(key="other", name="other", path=other, duration=20.0,
                           sample_rate=44100, channels=2)]
        assert item.source_path_for("original") == song
        assert item.source_path_for("other") == other
        assert item.source_path_for("missing") == song, "未命中音源应回退原曲"
        print("  S01 source_path_for 精确解析并回退：PASS")

        # ---------------------------------------------------------- S02 clear() 清渲染缓存
        state = AppState()
        item = state.add_file(AudioInfo(path=str(song), duration=20.0,
                                        sample_rate=44100, channels=2))
        item.stems = [Stem(key="other", name="other", path=other, duration=20.0,
                           sample_rate=44100, channels=2)]
        render = tmp / "render.wav"
        raw_render = tmp / "raw_render.wav"
        track_dir = tmp / "song_tracks"
        track_dir.mkdir()
        track_a = track_dir / "drums.wav"
        track_b = track_dir / "bass.wav"
        for path in (render, raw_render, track_a, track_b):
            shutil.copy(SAMPLE, path)
        midi = tmp / "song.mid"
        midi.write_bytes(b"MThd\x00\x00\x00\x06")
        project = MidiProject(tracks=[MidiTrack(name="Piano", notes=[
            MidiNote(start=0.0, end=0.5, pitch=60),
        ])])
        item.results = [TranscriptionResult(
            task_id="t9300", engine="transkun", source="other", project=project,
            midi_path=midi, render_path=render,
            track_render_paths=[track_a, track_b],
            variant="final", raw_note_count=1, final_note_count=1,
        )]
        item.render_paths = [raw_render]
        item.midi_paths = [midi]

        state.clear()
        assert state.files == [], "clear() 后 files 应为空"
        assert not render.exists(), "clear() 未删除结果预览 WAV"
        assert not raw_render.exists(), "clear() 未删除历史预览 WAV"
        assert not track_a.exists() and not track_b.exists(), "clear() 未删除分轨渲染 WAV"
        assert not track_dir.exists(), "clear() 未清掉空的分轨渲染目录"
        assert midi.exists(), "clear() 不得删除 MIDI"
        assert song.exists() and other.exists(), "clear() 不得删除原曲 / stems"
        print("  S02 clear() 清理渲染 WAV 并保留 MIDI/原曲/stems：PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("P2 状态/缓存回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
