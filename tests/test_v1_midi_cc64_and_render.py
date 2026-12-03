"""v1.0.0 测试：全链路 CC64/CC66/CC67 延音踏板、postprocess 去重与 TinySoundFont 渲染。"""

from __future__ import annotations

import pathlib
import sys
import tempfile
import wave

import numpy as np
import pretty_midi

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from midi_ai.config import DEFAULT_SOUNDFONT  # noqa: E402
from midi_ai.core.midi_project import MidiControlChange, MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.playback import MIDI_RENDER_VERSION, MidiRenderer  # noqa: E402
from midi_ai.core.postprocess import PostprocessParams, process_project  # noqa: E402
from midi_ai.core.render_worker import MAX_POLYPHONY, sanitize_midi  # noqa: E402


def main() -> None:
    # 1. pretty_midi <-> MidiProject <-> mido 磁盘 <-> merge_all 全链路保真 CC64/CC66/CC67
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0, name="Piano")
    inst.notes.append(pretty_midi.Note(velocity=88, pitch=60, start=0.1, end=0.8))
    inst.notes.append(pretty_midi.Note(velocity=76, pitch=64, start=0.3, end=0.9))
    inst.control_changes.append(pretty_midi.ControlChange(number=64, value=127, time=0.08))
    inst.control_changes.append(pretty_midi.ControlChange(number=66, value=127, time=0.25))
    inst.control_changes.append(pretty_midi.ControlChange(number=67, value=90, time=0.30))
    inst.control_changes.append(pretty_midi.ControlChange(number=64, value=0, time=1.20))
    pm.instruments.append(inst)

    proj = MidiProject.from_pretty_midi(pm, source="test")
    assert len(proj.tracks[0].control_changes) == 4, proj.tracks[0].control_changes

    pm_back = proj.to_pretty_midi()
    assert len(pm_back.instruments[0].control_changes) == 4

    with tempfile.TemporaryDirectory(prefix="omip_v1_cc_") as td:
        tmp_dir = pathlib.Path(td)
        mid_path = tmp_dir / "pedal_test.mid"
        proj.save(mid_path)

        reloaded = MidiProject.load(mid_path)
        ccs = reloaded.tracks[0].control_changes
        nums = sorted(c.number for c in ccs)
        assert nums == [64, 64, 66, 67], f"磁盘重载 CC 丢失：{ccs}"

        # merge_all 多轨合并同样保留 CC
        tr2 = MidiTrack(
            name="Extra",
            notes=[MidiNote(1.5, 2.0, 67, 80)],
            control_changes=[MidiControlChange(1.45, 64, 127), MidiControlChange(2.1, 64, 0)],
        )
        multi = MidiProject(tracks=[reloaded.tracks[0], tr2])
        merged = multi.merge_all()
        assert len(merged.control_changes) == 6, len(merged.control_changes)

        # postprocess 透传并清洗同 tick / 重复值 CC
        dirty = MidiTrack(
            name="Dirty",
            notes=[MidiNote(0.1, 0.5, 60, 80)],
            control_changes=[
                MidiControlChange(0.1000, 64, 127),
                MidiControlChange(0.1005, 64, 127),  # 同 1ms 重复
                MidiControlChange(0.3000, 64, 127),  # 连续同值冗余
                MidiControlChange(0.8000, 64, 0),
            ],
        )
        proc = process_project(MidiProject(tracks=[dirty]), PostprocessParams())
        assert len(proc.tracks[0].control_changes) == 2, proc.tracks[0].control_changes
        assert proc.tracks[0].control_changes[0].value == 127
        assert proc.tracks[0].control_changes[1].value == 0

        # sanitize_midi 保留 CC64
        san_path = tmp_dir / "sanitized.mid"
        sanitize_midi(mid_path, san_path)
        san_proj = MidiProject.load(san_path)
        assert any(c.number == 64 for c in san_proj.tracks[0].control_changes)

        # 渲染版本与复音上限校验 + 真实 TinySoundFont 渲染出声 + 饱满响度与防爆音余量
        assert MIDI_RENDER_VERSION == "rms-v8-clean"
        assert MAX_POLYPHONY >= 192
        wav_path = tmp_dir / f"out_{MIDI_RENDER_VERSION}.wav"
        renderer = MidiRenderer(soundfont_path=DEFAULT_SOUNDFONT)
        assert renderer.max_polyphony >= 192
        prog_events: list[tuple[float, str]] = []
        renderer.render(
            mid_path,
            wav_path,
            progress_cb=lambda f, s: prog_events.append((float(f), str(s))),
        )
        assert wav_path.is_file() and wav_path.stat().st_size > 4096
        assert renderer.last_render_stats["output_peak"] <= 0.945, renderer.last_render_stats
        assert renderer.last_render_stats["output_rms_dbfs"] >= -13.5, renderer.last_render_stats
        assert len(prog_events) >= 4 and prog_events[0][0] <= 0.15 and prog_events[-1][0] == 1.0

        # 强奏和弦 + 延音踏板防爆音校验
        loud_mid = tmp_dir / "loud_chord.mid"
        loud_tracks = MidiTrack(
            name="LoudChord",
            notes=[
                MidiNote(0.05, 1.5, p, 120)
                for p in (48, 55, 60, 64, 67, 72, 76, 79)
            ],
            control_changes=[MidiControlChange(0.0, 64, 127), MidiControlChange(1.6, 64, 0)],
        )
        MidiProject(tracks=[loud_tracks]).save(loud_mid)
        loud_wav = tmp_dir / "loud_out.wav"
        renderer.render(loud_mid, loud_wav, force=True)
        assert renderer.last_render_stats["output_peak"] <= 0.945, renderer.last_render_stats
        assert renderer.last_render_stats["output_rms_dbfs"] >= -13.5, renderer.last_render_stats

        # 大动态反差钢琴曲（轻弹引入 vel 52 + 10 音强和弦 vel 124 + CC64 延音高潮）：
        # 既不能被单处高潮峰值压死整首响度，也绝不能出现 int16 硬削波或 689Hz 释放阶跃尖峰
        dyn_mid = tmp_dir / "high_dynamic_piano.mid"
        dyn_notes = [
            MidiNote(i * 0.45, i * 0.45 + 0.40, p, 52)
            for i in range(10)
            for p in (60, 64)
        ] + [
            MidiNote(4.8, 6.8, p, 124)
            for p in (36, 48, 55, 60, 64, 67, 72, 76, 79, 84)
        ]
        MidiProject(
            tracks=[
                MidiTrack(
                    name="DynamicPiano",
                    notes=dyn_notes,
                    control_changes=[MidiControlChange(4.7, 64, 127), MidiControlChange(6.9, 64, 0)],
                )
            ]
        ).save(dyn_mid)
        dyn_wav = tmp_dir / "dyn_out.wav"
        renderer.render(dyn_mid, dyn_wav, force=True)
        assert renderer.last_render_stats["output_peak"] <= 0.945, renderer.last_render_stats
        assert renderer.last_render_stats["output_rms_dbfs"] >= -13.5, renderer.last_render_stats
        with wave.open(str(dyn_wav), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
        hard_clipped = int(np.sum(np.abs(pcm) >= 32767))
        assert hard_clipped == 0, f"检测到硬削波样本：{hard_clipped}"
        stereo_f = pcm.reshape(-1, 2).astype(np.float32) / 32768.0
        d2_max = float(np.abs(np.diff(stereo_f[:, 0], n=2)).max())
        assert d2_max < 0.015, f"检测到过大二阶导波形阶跃跳变：max|d2|={d2_max:.5f}"

    print("PASS test_v1_midi_cc64_and_render")


if __name__ == "__main__":
    main()
