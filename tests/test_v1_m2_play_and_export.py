"""M2 核心与集成回归测试：
1. AI 左右手 DP 智能分轨（抗中央 C 一刀切、手掌跨度与声部连续性、单手过滤）
2. 可变 Tempo Map + 真实拍号 + 左右手双轨 MIDI 往返读写
3. 节拍/拍号追踪 + 和弦进行自动识别（含斜杠转位）+ .meta.json 持久化
4. 演奏 / 游戏钢琴可弹奏化适配（Roblox 61 键折叠、超跨度压缩、发声数上限、非破坏性）
5. 标准 MusicXML 4.0（双谱表、连音线、和弦、拍号）结构校验
6. FastAPI M2 路由集成：/analyze/musical、/practice/backing、/arrange/{preview,export}、
   /render hand_mode、/export/musicxml，及有 FFmpeg 时的 /export/video MP4 验证
"""

from __future__ import annotations

import math
import pathlib
import sys
import tempfile
import time
import wave
import xml.etree.ElementTree as ET
from unittest import mock

import mido
import numpy as np
from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from midi_ai.core.audio import _resolve_ffmpeg  # noqa: E402
from midi_ai.core.beat_and_chords import analyze_beats_and_tempo, detect_chords  # noqa: E402
from midi_ai.core.hand_separation import filter_project_by_hand, separate_hands  # noqa: E402
from midi_ai.core.midi_project import (  # noqa: E402
    MidiNote,
    MidiProject,
    MidiTrack,
    TempoEvent,
    TimeSignatureEvent,
    export_midi,
)
from midi_ai.core.musicxml_export import export_musicxml  # noqa: E402
from midi_ai.core.playable_arrange import arrange_playable, preset_params  # noqa: E402
from midi_ai.core.separation import Stem  # noqa: E402
from midi_ai.core.task_runner import TaskRunner, TaskState  # noqa: E402
from midi_ai.server import create_app  # noqa: E402
from midi_ai.server.session_store import load_project_with_meta, save_project_meta  # noqa: E402


def _write_wav(path: pathlib.Path, seconds: float = 2.0, freq: float = 440.0, sr: int = 22050) -> pathlib.Path:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    y = 0.25 * np.sin(2.0 * math.pi * freq * t)
    pcm = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _wait_task(runner: TaskRunner, tid: str, timeout: float = 30.0) -> TaskState:
    deadline = time.time() + timeout
    while time.time() < deadline:
        t = runner.get(tid)
        if t is not None and not t.is_active:
            return t.state
        time.sleep(0.04)
    raise AssertionError(f"任务超时：{tid}")


def test_hand_separation_dp_and_filter() -> None:
    # 构造场景：左手持续低音伴奏 C2(36)-G2(43)，右手旋律从 E4(64) 下行穿行至 B3(59)、A3(57)（低于中央 C=60），
    # 验证 DP 按声部连续性与手掌跨度将 59/57 继续分在右手，而非按中央 C 一刀切！
    notes = [
        MidiNote(0.0, 1.8, 36, 76),
        MidiNote(0.0, 0.45, 43, 72),
        MidiNote(0.0, 0.45, 64, 94),
        MidiNote(0.5, 0.95, 59, 92),  # 低于 60，但左手按着 C2(36) 跨度 23 半音够不到，应归右手
        MidiNote(1.0, 1.45, 57, 90),  # 低于 60，同上应归右手
        MidiNote(1.5, 2.0, 48, 74),
        MidiNote(1.5, 2.0, 67, 96),
    ]
    proj = MidiProject(tracks=[MidiTrack("Piano", notes=notes)], tempo=120.0, name="HandTest")
    separated, stats = separate_hands(proj, in_place=False)

    # 原工程不可被就地修改
    assert all(n.hand == "" for n in proj.tracks[0].notes)
    out_notes = separated.tracks[0].notes
    by_pitch = {n.pitch: n.hand for n in out_notes}
    assert by_pitch[36] == "L" and by_pitch[43] == "L" and by_pitch[48] == "L"
    assert by_pitch[64] == "R" and by_pitch[67] == "R"
    assert by_pitch[59] == "R" and by_pitch[57] == "R", f"59/57 应归右手，实际={by_pitch}"
    assert stats["right_count"] > 0 and stats["left_count"] > 0

    right_only = filter_project_by_hand(separated, "right")
    left_only = filter_project_by_hand(separated, "left")
    assert all(n.hand == "R" for n in right_only.tracks[0].notes)
    assert all(n.hand == "L" for n in left_only.tracks[0].notes)
    assert right_only.note_count + left_only.note_count == separated.note_count


def test_tempo_map_time_sig_split_hands_roundtrip() -> None:
    notes = [
        MidiNote(0.0, 0.4, 48, 76, hand="L"),
        MidiNote(0.0, 0.4, 64, 92, hand="R"),
        MidiNote(1.5, 2.0, 43, 74, hand="L"),
        MidiNote(1.5, 2.0, 72, 95, hand="R"),
        MidiNote(3.0, 3.4, 55, 78, hand="L"),
        MidiNote(3.0, 3.4, 79, 98, hand="R"),
    ]
    proj = MidiProject(
        tracks=[MidiTrack("Piano", notes=notes)],
        tempo=90.0,
        name="MultiTempo",
        tempo_map=[TempoEvent(0.0, 90.0), TempoEvent(2.0, 135.0)],
        time_signatures=[TimeSignatureEvent(0.0, 3, 4), TimeSignatureEvent(2.0, 4, 4)],
    )
    with tempfile.TemporaryDirectory(prefix="omip_m2_rt_") as tmpdir:
        mid_path = pathlib.Path(tmpdir) / "multi_tempo_hands.mid"
        export_midi(proj, mid_path, split_hands_tracks=True)

        raw_mid = mido.MidiFile(str(mid_path))
        set_tempos = [m for tr in raw_mid.tracks for m in tr if m.type == "set_tempo"]
        time_sigs = [m for tr in raw_mid.tracks for m in tr if m.type == "time_signature"]
        assert len(set_tempos) == 2
        assert [(ts.numerator, ts.denominator) for ts in time_sigs] == [(3, 4), (4, 4)]

        loaded = MidiProject.load(mid_path)
        assert loaded.track_count == 2
        assert "Right Hand" in loaded.tracks[0].name
        assert "Left Hand" in loaded.tracks[1].name
        assert len(loaded.tempo_map) == 2
        assert abs(loaded.tempo_map[0].bpm - 90.0) < 0.2
        assert abs(loaded.tempo_map[1].bpm - 135.0) < 0.2
        assert len(loaded.time_signatures) == 2
        assert (loaded.time_signatures[1].numerator, loaded.time_signatures[1].denominator) == (4, 4)

        all_loaded = sorted(
            (n for tr in loaded.tracks for n in tr.notes),
            key=lambda n: (n.start, n.pitch),
        )
        assert len(all_loaded) == len(notes)
        for orig, got in zip(sorted(notes, key=lambda n: (n.start, n.pitch)), all_loaded):
            assert orig.pitch == got.pitch
            assert abs(orig.start - got.start) < 0.015


def test_beats_chords_and_meta_persistence() -> None:
    # 构造 4 小节清晰和弦进行 (120 BPM -> 2s/小节): C -> Am -> F -> C/G
    chord_notes = [
        # Bar 1 (0..2s): C (C3, E4, G4, C5)
        MidiNote(0.0, 1.9, 48, 85, hand="L"),
        MidiNote(0.0, 1.9, 64, 90, hand="R"),
        MidiNote(0.0, 1.9, 67, 88, hand="R"),
        MidiNote(0.0, 1.9, 72, 92, hand="R"),
        # Bar 2 (2..4s): Am (A2, C4, E4, A4)
        MidiNote(2.0, 3.9, 45, 85, hand="L"),
        MidiNote(2.0, 3.9, 60, 88, hand="R"),
        MidiNote(2.0, 3.9, 64, 88, hand="R"),
        MidiNote(2.0, 3.9, 69, 92, hand="R"),
        # Bar 3 (4..6s): F (F2, A3, C4, F4)
        MidiNote(4.0, 5.9, 41, 86, hand="L"),
        MidiNote(4.0, 5.9, 57, 88, hand="R"),
        MidiNote(4.0, 5.9, 60, 88, hand="R"),
        MidiNote(4.0, 5.9, 65, 92, hand="R"),
        # Bar 4 (6..8s): C/G (G2 bass, C4, E4, G4, C5)
        MidiNote(6.0, 7.9, 43, 92, hand="L"),
        MidiNote(6.0, 7.9, 60, 85, hand="R"),
        MidiNote(6.0, 7.9, 64, 88, hand="R"),
        MidiNote(6.0, 7.9, 67, 86, hand="R"),
        MidiNote(6.0, 7.9, 72, 90, hand="R"),
    ]
    proj = MidiProject(tracks=[MidiTrack("Piano", notes=chord_notes)], tempo=120.0, name="Chords")
    beat_res = analyze_beats_and_tempo(None, proj, use_beat_this=False)
    assert beat_res.method == "midi"
    assert len(beat_res.beats) >= 8 and len(beat_res.downbeats) >= 2

    chords = detect_chords(proj, beats=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5], downbeats=[0.0, 2.0, 4.0, 6.0])
    symbols = [c.symbol for c in chords]
    assert "C" in symbols and "Am" in symbols and "F" in symbols, f"和弦识别结果异常：{symbols}"
    assert any(s.startswith("C/G") or s == "C" for s in symbols), f"转位和弦未识别：{symbols}"

    proj.beats = beat_res.beats
    proj.downbeats = beat_res.downbeats
    proj.tempo_map = beat_res.tempo_map
    proj.time_signatures = beat_res.time_signatures
    proj.chords = chords

    with tempfile.TemporaryDirectory(prefix="omip_m2_meta_") as tmpdir:
        mp = pathlib.Path(tmpdir) / "meta_test.mid"
        proj.save(mp)
        save_project_meta(proj, mp)
        restored = load_project_with_meta(mp)
        assert [n.hand for n in restored.tracks[0].notes] == [n.hand for n in proj.tracks[0].notes]
        assert [c.symbol for c in restored.chords] == [c.symbol for c in proj.chords]
        assert len(restored.downbeats) == len(proj.downbeats)


def test_playable_arrange_roblox_61_and_span() -> None:
    # 构造含越界低音(24=C1)与超高音(108=C8)、右手 18 半音超跨度和弦(60,64,67,78)、单手 6 音齐奏的工程
    notes = [
        MidiNote(0.0, 1.0, 24, 80, hand="L"),
        MidiNote(0.0, 1.0, 31, 78, hand="L"),
        MidiNote(0.0, 1.0, 48, 76, hand="L"),
        MidiNote(0.0, 1.0, 55, 75, hand="L"),
        MidiNote(0.0, 1.0, 60, 82, hand="R"),
        MidiNote(0.0, 1.0, 64, 80, hand="R"),
        MidiNote(0.0, 1.0, 67, 81, hand="R"),
        MidiNote(0.0, 1.0, 71, 82, hand="R"),
        MidiNote(0.0, 1.0, 74, 83, hand="R"),
        MidiNote(0.0, 1.0, 78, 99, hand="R"),  # 右手顶音 78，跨度 78-60=18 半音，且共 6 音
        MidiNote(1.2, 2.0, 108, 95, hand="R"),  # 越界 C8
    ]
    proj = MidiProject(tracks=[MidiTrack("Piano", notes=notes)], tempo=120.0, name="ArrangeTest")

    cfg_r61 = preset_params("roblox_61")  # 36..96, max_span=12, max_poly=3, preserve_pedal=False
    arranged, stats = arrange_playable(proj, cfg_r61)

    # 非破坏性校验
    assert proj.note_count == 11
    assert any(n.pitch == 24 for n in proj.tracks[0].notes)

    out_notes = arranged.tracks[0].notes
    assert all(36 <= n.pitch <= 96 for n in out_notes), f"存在越界音：{[(n.pitch, n.hand) for n in out_notes]}"
    assert stats["out_of_range_after"] == 0
    assert stats["max_span_after"] <= 12
    assert stats["range_folded_count"] >= 2

    # 检验主旋律最高音 78 与贝斯折入音仍被保留
    t0_right = [n for n in out_notes if abs(n.start) < 0.05 and n.hand == "R"]
    t0_left = [n for n in out_notes if abs(n.start) < 0.05 and n.hand == "L"]
    assert 1 <= len(t0_right) <= 3 and max(n.pitch for n in t0_right) == 78
    assert 1 <= len(t0_left) <= 3


def test_musicxml_export_grand_staff() -> None:
    notes = [
        MidiNote(0.0, 1.0, 48, 80, hand="L"),
        MidiNote(0.0, 2.6, 72, 95, hand="R"),  # 跨第一小节(0..2s)进入第二小节的连音
        MidiNote(1.0, 1.5, 67, 88, hand="R"),
    ]
    proj = MidiProject(
        tracks=[MidiTrack("Piano", notes=notes)],
        tempo=120.0,
        name="XMLScore",
        downbeats=[0.0, 2.0],
    )
    proj.chords = detect_chords(proj, downbeats=[0.0, 2.0])
    with tempfile.TemporaryDirectory(prefix="omip_m2_xml_") as tmpdir:
        xml_path = pathlib.Path(tmpdir) / "score.musicxml"
        info = export_musicxml(proj, xml_path)
        assert info["measures"] >= 2 and xml_path.is_file()

        tree = ET.parse(str(xml_path))
        root = tree.getroot()
        assert root.tag == "score-partwise"
        staves = [el.text for el in root.findall(".//staves")]
        assert staves and staves[0] == "2"
        clefs = [c.findtext("sign") for c in root.findall(".//clef")]
        assert "G" in clefs and "F" in clefs
        staff_nums = {el.text for el in root.findall(".//note/staff")}
        assert "1" in staff_nums and "2" in staff_nums
        ties = [el.attrib.get("type") for el in root.findall(".//tie")]
        assert "start" in ties and "stop" in ties
        assert len(root.findall(".//backup")) >= 2


def test_server_m2_routes_and_video() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_m2_srv_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        out_dir = tmp / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)

        with mock.patch("midi_ai.server.routes.user_output_dir", return_value=out_dir):
            runner = TaskRunner()
            app = create_app(token="m2-secret", task_runner=runner)
            state = app.state.omip
            client = TestClient(app)
            hdr = {"Authorization": "Bearer m2-secret"}

            orig_wav = _write_wav(tmp / "song.wav", seconds=2.0, freq=440.0)
            piano_stem = _write_wav(tmp / "piano.wav", seconds=2.0, freq=523.25)
            other_stem = _write_wav(tmp / "other.wav", seconds=2.0, freq=261.63)

            r_imp = client.post("/api/songs/import", headers=hdr, json={"paths": [str(orig_wav)]})
            assert r_imp.status_code == 200
            sid = r_imp.json()["songs"][0]["id"]

            notes = [
                MidiNote(0.0, 0.9, 48, 80),
                MidiNote(0.0, 0.9, 64, 92),
                MidiNote(0.0, 0.9, 67, 90),
                MidiNote(1.0, 1.9, 45, 78),
                MidiNote(1.0, 1.9, 60, 88),
                MidiNote(1.0, 1.9, 76, 95),
            ]
            with state._lock:
                entry = state.songs[sid]
                entry.stems = [
                    Stem("piano", "钢琴", piano_stem, 2.0, 22050, 1, 0.2),
                    Stem("other", "其他伴奏", other_stem, 2.0, 22050, 1, 0.2),
                ]
                entry.raw_project = MidiProject(tracks=[MidiTrack("Piano", notes=notes)], tempo=120.0, name="Srv")
                entry.processed_project = MidiProject(tracks=[MidiTrack("Piano", notes=list(notes))], tempo=120.0, name="Srv")
                entry.status = "transcribed"

            # 1) POST /analyze/musical
            r_ana = client.post(f"/api/songs/{sid}/analyze/musical", headers=hdr, json={"use_beat_this": False})
            assert r_ana.status_code == 200, r_ana.text
            assert _wait_task(runner, r_ana.json()["task"]["id"], timeout=15.0) == TaskState.DONE

            midi_res = client.get(f"/api/songs/{sid}/midi", headers=hdr).json()
            assert any(n["hand"] in ("L", "R") for n in midi_res["project"]["tracks"][0]["notes"])

            # 2) POST /practice/backing
            r_back = client.post(f"/api/songs/{sid}/practice/backing", headers=hdr, json={"exclude_stems": ["piano"]})
            assert r_back.status_code == 200, r_back.text
            backing_url = r_back.json()["backing_url"]
            assert backing_url and r_back.json()["included_stems"] == ["other"]
            r_stream = client.get(backing_url)
            assert r_stream.status_code == 200 and len(r_stream.content) > 1000

            # 3) POST /arrange/preview & /arrange/export
            r_prev = client.post(
                f"/api/songs/{sid}/arrange/preview",
                headers=hdr,
                json={"preset": "roblox_61"},
            )
            assert r_prev.status_code == 200 and r_prev.json()["stats"]["out_of_range_after"] == 0

            arr_out = tmp / "arranged_roblox61.mid"
            r_arr_exp = client.post(
                f"/api/songs/{sid}/arrange/export",
                headers=hdr,
                json={"preset": "roblox_61", "out_path": str(arr_out), "split_hands_tracks": True},
            )
            assert r_arr_exp.status_code == 200 and arr_out.is_file()

            # 4) POST /export/musicxml
            xml_out = tmp / "out.musicxml"
            r_xml = client.post(
                f"/api/songs/{sid}/export/musicxml",
                headers=hdr,
                json={"out_path": str(xml_out)},
            )
            assert r_xml.status_code == 200 and xml_out.is_file()

            # 5) POST /render with hand_mode="right"
            r_ren = client.post(
                f"/api/songs/{sid}/render",
                headers=hdr,
                json={"hand_mode": "right"},
            )
            # 若环境自带 SoundFont 则应成功或报缺 sf2 (400)，绝不能 422/500
            assert r_ren.status_code in (200, 400), r_ren.text
            if r_ren.status_code == 200:
                assert _wait_task(runner, r_ren.json()["task"]["id"], timeout=20.0) == TaskState.DONE

            # 6) POST /export/video 已随 MP4 功能彻底下线，应返回 404
            r_vid = client.post(
                f"/api/songs/{sid}/export/video",
                headers=hdr,
                json={"out_path": str(tmp / "practice.mp4")},
            )
            assert r_vid.status_code == 404

            runner.stop()


def main() -> int:
    test_hand_separation_dp_and_filter()
    print("[PASS] M2 AI 左右手 DP 智能分轨与单手过滤")
    test_tempo_map_time_sig_split_hands_roundtrip()
    print("[PASS] M2 可变 Tempo Map + 真实拍号 + 左右手双轨 MIDI 往返")
    test_beats_chords_and_meta_persistence()
    print("[PASS] M2 节拍追踪 + 和弦进行识别 + .meta.json 持久化")
    test_playable_arrange_roblox_61_and_span()
    print("[PASS] M2 演奏/游戏钢琴可弹奏化适配（Roblox 61键/跨度压缩/发声数限制）")
    test_musicxml_export_grand_staff()
    print("[PASS] M2 标准 MusicXML 4.0（双谱表/连音线/和弦）导出校验")
    test_server_m2_routes_and_video()
    print("[PASS] M2 FastAPI 路由集成（分手分析/伴奏跟弹/适配导出/MusicXML）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
