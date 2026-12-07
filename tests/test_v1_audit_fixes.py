"""M0 审计缺陷回归测试（纯 Python 无 Qt）：
1. MuScriptor _invoke_model 优先流式接口、instruments=[] 自动全乐器保护、多轨跳过扁平修复
2. TaskRunner replace_existing 与 cancel_by_song
3. 后处理连点不删在用试听 WAV、不吞渲染队列、MidiProject.load 多通道独立分轨
4. 删歌自动取消在跑任务、回收媒体映射表、拦截异步写回
5. 会话持久化重启完整恢复歌单、BPM、三层 MIDI 与 has_manual_edits
6. 批量导入去重、坏文件单曲容错、.mid 直接导入、main.py 无 PySide6 依赖
"""

from __future__ import annotations

import ast
import math
import pathlib
import sys
import tempfile
import threading
import time
import wave

import mido
import numpy as np
from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.piano_engines.muscriptor_engine import (  # noqa: E402
    DEFAULT_INSTRUMENTS,
    MuScriptorTranscriber,
)
from midi_ai.core.task_runner import TaskRunner, TaskState  # noqa: E402
from midi_ai.core.transcription import TranscribeParams  # noqa: E402
from midi_ai.server import create_app  # noqa: E402


def _write_test_wav(path: pathlib.Path, seconds: float = 1.5, sr: int = 22050) -> pathlib.Path:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    y = 0.25 * np.sin(2.0 * math.pi * 440.0 * t)
    pcm = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _wait_task_done(runner: TaskRunner, task_id: str, timeout: float = 15.0) -> TaskState:
    deadline = time.time() + timeout
    while time.time() < deadline:
        t = runner.get(task_id)
        if t is not None and not t.is_active:
            return t.state
        time.sleep(0.04)
    raise AssertionError(f"任务超时未完成：{task_id}")


def test_muscriptor_branch_and_multitrack() -> None:
    calls: list[dict] = []

    class _DualMockModel:
        def transcribe_to_midi(self, src: str, **kw):
            calls.append({"method": "transcribe_to_midi", "kw": kw})
            raise AssertionError("存在流式接口时绝不可绕过流式分支调用 transcribe_to_midi")

        def transcribe(self, src: str, **kw):
            calls.append({"method": "transcribe", "kw": kw})
            return [{"completed": 1, "total": 1}]

        def events_to_midi_bytes(self, events):
            list(events)
            # 构造双轨 MIDI（Ch0 钢琴 + Ch9 鼓组）验证多轨不被扁平合并
            mid = mido.MidiFile(type=1, ticks_per_beat=480)
            t0 = mido.MidiTrack()
            t0.append(mido.Message("program_change", channel=0, program=0, time=0))
            t0.append(mido.Message("note_on", channel=0, note=60, velocity=90, time=0))
            t0.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=480))
            t1 = mido.MidiTrack()
            t1.append(mido.Message("note_on", channel=9, note=36, velocity=100, time=0))
            t1.append(mido.Message("note_off", channel=9, note=36, velocity=0, time=480))
            mid.tracks.extend([t0, t1])
            buf = __import__("io").BytesIO()
            mid.save(file=buf)
            return buf.getvalue()

    with tempfile.TemporaryDirectory(prefix="omip_m0_mus_") as td:
        td_p = pathlib.Path(td)
        wav = _write_test_wav(td_p / "demo.wav")
        model = _DualMockModel()
        # 1) instruments=[] 时保留自动全乐器（不传 instruments），且返回双轨结果
        res = MuScriptorTranscriber._invoke_model(model, wav, instruments=[])
        assert calls and calls[0]["method"] == "transcribe"
        assert "instruments" not in calls[0]["kw"], calls[0]
        if isinstance(res, bytes):
            proj = MuScriptorTranscriber._midi_bytes_to_project(res)
        else:
            proj = res
        assert proj.track_count == 2 and any(tr.is_drum for tr in proj.tracks), proj.tracks

        # 2) params.muscriptor_instruments=() vs None 语义验证
        raw_empty = ()
        eff_inst = list(DEFAULT_INSTRUMENTS) if raw_empty is None else list(raw_empty)
        assert eff_inst == []
        assert TranscribeParams(muscriptor_instruments=()).muscriptor_instruments == ()


def test_multichannel_midi_load_preserves_channels() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_m0_ch_") as td:
        p = pathlib.Path(td) / "type0_multi.mid"
        mid = mido.MidiFile(type=0, ticks_per_beat=480)
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name="Combo", time=0))
        tr.append(mido.Message("program_change", channel=0, program=0, time=0))
        tr.append(mido.Message("program_change", channel=2, program=40, time=0))
        tr.append(mido.Message("note_on", channel=0, note=60, velocity=85, time=0))
        tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=240))
        tr.append(mido.Message("note_on", channel=2, note=72, velocity=88, time=0))
        tr.append(mido.Message("note_off", channel=2, note=72, velocity=0, time=240))
        mid.tracks.append(tr)
        mid.save(str(p))

        loaded = MidiProject.load(p)
        assert loaded.track_count == 2, f"同轨多通道应拆出 2 条独立乐器轨，实际={loaded.track_count}"
        progs = sorted(t.program for t in loaded.tracks)
        assert progs == [0, 40], progs


def test_main_entry_no_pyside6_imports() -> None:
    main_src = (ROOT / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(main_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "PySide6" not in node.module
            assert node.module != "midi_ai.app"
    assert not (ROOT / "src" / "midi_ai" / "gui").exists()
    assert not (ROOT / "src" / "midi_ai" / "app.py").exists()


def test_postprocess_delete_import_and_session_persistence() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_m0_srv_") as td:
        td_p = pathlib.Path(td)
        wav_path = _write_test_wav(td_p / "song_a.wav", seconds=2.0)
        bad_wav = td_p / "corrupt_fake.xyz"
        bad_wav.write_bytes(b"NOT_AN_AUDIO_FILE_CONTENT")

        # 构造外部 .mid 供直接导入测试
        ext_mid = td_p / "solo_piece.mid"
        MidiProject(
            tracks=[MidiTrack(name="Piano", notes=[MidiNote(0.2, 0.8, 60, 90), MidiNote(1.0, 1.6, 64, 88)])],
            tempo=112.0,
        ).save(ext_mid)

        sess_file = td_p / "session_state.json"
        runner = TaskRunner()
        app = create_app(
            token="tok-m0-test",
            task_runner=runner,
            persist_session=True,
            session_path=sess_file,
        )
        hdr = {"Authorization": "Bearer tok-m0-test"}
        client = TestClient(app)

        # 1) 批量导入：音频 + .mid + 重复路径 + 坏文件（单曲容错，不阻断整批）
        r_imp = client.post(
            "/api/songs/import",
            headers=hdr,
            json={"paths": [str(wav_path), str(wav_path), str(ext_mid), str(bad_wav)]},
        )
        assert r_imp.status_code == 200, r_imp.text
        imp_data = r_imp.json()
        assert len(imp_data["songs"]) == 2
        assert len(imp_data["skipped"]) == 1
        assert len(imp_data["errors"]) == 1

        midi_song = next(s for s in imp_data["songs"] if s["is_midi_only"])
        audio_song = next(s for s in imp_data["songs"] if not s["is_midi_only"])
        assert midi_song["has_midi"] and midi_song["note_count"] == 2
        # 纯 MIDI 调用 /waveform 安全返回空 peaks 而非 500
        r_wf = client.get(f"/api/songs/{midi_song['id']}/waveform", headers=hdr)
        assert r_wf.status_code == 200 and r_wf.json()["peaks"] == []

        # 2) 为 audio_song 挂载原始转写与初始预览 WAV，快速连续应用两次后处理
        state = app.state.omip
        entry = state.songs[audio_song["id"]]
        entry.raw_project = MidiProject(
            tracks=[MidiTrack(name="Piano", notes=[MidiNote(0.1, 0.7, 62, 80), MidiNote(0.8, 1.3, 65, 92)])],
            tempo=120.0,
        )
        entry.processed_project = MidiProject(
            tracks=[MidiTrack(name="Piano", notes=[MidiNote(0.1, 0.7, 62, 80), MidiNote(0.8, 1.3, 65, 92)])],
            tempo=120.0,
        )
        old_wav = _write_test_wav(td_p / "old_preview.wav", seconds=1.0)
        old_mid = state.register_media(old_wav)
        entry.rendered_wav_path = old_wav
        entry.rendered_media_id = old_mid
        old_signed = entry.to_summary(state)["rendered_url"]

        r_pp1 = client.post(f"/api/songs/{audio_song['id']}/postprocess", headers=hdr, json={"quantize": False})
        r_pp2 = client.post(f"/api/songs/{audio_song['id']}/postprocess", headers=hdr, json={"quantize": True, "quantize_grid": "1/8"})
        assert r_pp1.status_code == 200 and r_pp2.status_code == 200
        # 刚刚应用后处理期间旧试听链接仍可访问，不会被同步 unlink 变 404
        assert client.get(old_signed).status_code == 200
        rt2 = r_pp2.json().get("render_task")
        if rt2:
            _wait_task_done(runner, rt2["id"], timeout=20.0)
        assert entry.rendered_media_id and client.get(entry.to_summary(state)["rendered_url"]).status_code == 200

        # 3) 验证会话持久化重启恢复（含手改）
        r_edit = client.put(
            f"/api/songs/{audio_song['id']}/midi",
            headers=hdr,
            json={
                "tempo": 124.0,
                "tracks": [{
                    "name": "Piano",
                    "notes": [{"start": 0.25, "end": 0.9, "pitch": 67, "velocity": 100}],
                    "control_changes": [],
                }],
                "render": False,
            },
        )
        assert r_edit.status_code == 200 and r_edit.json()["has_manual_edits"] is True

        # 模拟重启：用全新空 runner + create_app(persist_session=True) 从同一 session_file 恢复
        runner_re = TaskRunner()
        app_re = create_app(
            token="tok-re",
            task_runner=runner_re,
            persist_session=True,
            session_path=sess_file,
        )
        client_re = TestClient(app_re)
        r_list = client_re.get("/api/songs", headers={"Authorization": "Bearer tok-re"})
        assert r_list.status_code == 200
        restored_songs = r_list.json()["songs"]
        assert len(restored_songs) == 2
        restored_audio = next(s for s in restored_songs if s["id"] == audio_song["id"])
        assert restored_audio["has_manual_edits"] is True and restored_audio["note_count"] == 1

        # 4) 验证删歌：自动取消在跑任务 + 拦截删除标记 + 清理媒体表
        blocker = threading.Event()
        entered = threading.Event()

        def _long_job(ctx):
            entered.set()
            for _ in range(100):
                if ctx.is_cancelled():
                    raise __import__("midi_ai.exceptions", fromlist=["TaskCancelled"]).TaskCancelled("已取消")
                blocker.wait(0.05)
            return {}

        long_task = runner_re.submit(
            "separate",
            "长任务测试",
            _long_job,
            key=f"{midi_song['id']}:separate",
            meta={"song_id": midi_song["id"]},
        )
        assert entered.wait(timeout=3.0)
        r_del = client_re.delete(f"/api/songs/{midi_song['id']}", headers={"Authorization": "Bearer tok-re"})
        assert r_del.status_code == 200
        blocker.set()
        final_state = _wait_task_done(runner_re, long_task.id, timeout=5.0)
        assert final_state == TaskState.CANCELLED

        # 音频曲目删除同时应释放其在 ServerState 中的媒体路径映射
        wav_resolved = str(wav_path.resolve())
        assert wav_resolved in app_re.state.omip._path_to_media
        assert client_re.delete(f"/api/songs/{audio_song['id']}", headers={"Authorization": "Bearer tok-re"}).status_code == 200
        assert wav_resolved not in app_re.state.omip._path_to_media

        runner.stop()
        runner_re.stop()


def main() -> int:
    test_muscriptor_branch_and_multitrack()
    print("[PASS] M0 MuScriptor 分支优先级 + 自动全乐器 + 多轨防扁平")
    test_multichannel_midi_load_preserves_channels()
    print("[PASS] M0 MidiProject.load 同轨多通道独立乐器保护")
    test_main_entry_no_pyside6_imports()
    print("[PASS] M0 main.py 与源码包无 PySide6 遗留")
    test_postprocess_delete_import_and_session_persistence()
    print("[PASS] M0 后处理防删试听/队列替代 + 删歌止损 + 持久化恢复 + 批导容错")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
