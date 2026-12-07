"""M3 自动化集成回归测试：
1. MuScriptor 多乐器权威表与多轨调色板（含鼓轨区分）
2. GET /api/system/info 完整返回 muscriptor_instruments / ffmpeg / muscriptor_gguf
3. POST /api/songs/batch 串行批量队列：单曲失败不阻断后续曲目 + 支持取消
4. FFmpeg (LGPL) 零配置安装器：防 Zip Slip 解包、user_ffmpeg_dir 优先级覆盖与接口调度
"""

from __future__ import annotations

import math
import pathlib
import sys
import tempfile
import threading
import time
import wave
import zipfile
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from midi_ai import config as app_config  # noqa: E402
from midi_ai.core import audio as audio_mod  # noqa: E402
from midi_ai.core import ffmpeg_installer  # noqa: E402
from midi_ai.core.midi_project import (  # noqa: E402
    MidiNote,
    MidiProject,
    MidiTrack,
    assign_track_colors,
)
from midi_ai.core.piano_engines.muscriptor_engine import (  # noqa: E402
    MUSCRIPTOR_VALID_INSTRUMENTS,
    get_muscriptor_instrument_options,
)
from midi_ai.core.task_runner import TaskRunner, TaskState  # noqa: E402
from midi_ai.server import create_app  # noqa: E402


def _write_wav(path: pathlib.Path, seconds: float = 1.2, freq: float = 440.0, sr: int = 22050) -> pathlib.Path:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    y = 0.25 * np.sin(2.0 * math.pi * freq * t)
    pcm = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _wait_task(runner: TaskRunner, tid: str, timeout: float = 20.0) -> TaskState:
    deadline = time.time() + timeout
    while time.time() < deadline:
        t = runner.get(tid)
        if t is not None and not t.is_active:
            return t.state
        time.sleep(0.03)
    raise AssertionError(f"任务超时：{tid}")


def test_muscriptor_instruments_and_track_colors() -> None:
    opts = get_muscriptor_instrument_options()
    assert len(opts) >= 12
    keys = {o["key"] for o in opts}
    assert {"acoustic_piano", "violin", "electric_guitar", "acoustic_guitar", "drums"}.issubset(keys) or {
        "acoustic_piano", "violin", "acoustic_guitar", "clean_electric_guitar", "drums"
    }.issubset(keys)
    for o in opts:
        assert o["key"] in MUSCRIPTOR_VALID_INSTRUMENTS

    tracks = [
        MidiTrack("Piano", notes=[MidiNote(0.0, 0.5, 60, 80)], program=0, is_drum=False),
        MidiTrack("Violin", notes=[MidiNote(0.0, 0.5, 72, 85)], program=40, is_drum=False),
        MidiTrack("Drums", notes=[MidiNote(0.0, 0.2, 36, 95)], program=0, is_drum=True),
    ]
    assign_track_colors(tracks)
    assert tracks[0].color != tracks[1].color
    assert tracks[2].color == "#e87979"


def test_ffmpeg_zero_config_installer_and_priority() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_m3_ff_") as td:
        td_path = pathlib.Path(td)
        fake_user_data = td_path / "user_data"
        zip_path = td_path / "ffmpeg-lgpl-test.zip"

        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("ffmpeg-master-win64-lgpl/bin/ffmpeg.exe", b"MZ_FAKE_FFMPEG")
            zf.writestr("ffmpeg-master-win64-lgpl/bin/ffprobe.exe", b"MZ_FAKE_FFPROBE")
            zf.writestr("ffmpeg-master-win64-lgpl/bin/avcodec-61.dll", b"MZ_FAKE_DLL")
            zf.writestr("ffmpeg-master-win64-lgpl/LICENSE.txt", b"LGPL-2.1")
            # 路径穿越脏条目必须被安全跳过
            zf.writestr("../../evil_escape.exe", b"BAD")

        with mock.patch.object(app_config, "user_data_dir", return_value=fake_user_data):
            status = ffmpeg_installer.install_ffmpeg_lgpl(
                urls=[str(zip_path)],
                target_dir=fake_user_data / "tools" / "ffmpeg",
                verify_binary=False,
            )
            assert not (td_path / "evil_escape.exe").exists()
            assert not (fake_user_data / "evil_escape.exe").exists()
            installed_dir = fake_user_data / "tools" / "ffmpeg"
            assert (installed_dir / "ffmpeg.exe").is_file()
            assert (installed_dir / "ffprobe.exe").is_file()
            assert (installed_dir / "avcodec-61.dll").is_file()
            assert status["available"] is True
            assert status["source"] == "user"
            assert pathlib.Path(audio_mod._resolve_ffmpeg() or "") == (installed_dir / "ffmpeg.exe")
            assert pathlib.Path(audio_mod._resolve_ffprobe() or "") == (installed_dir / "ffprobe.exe")


def test_batch_queue_resilience_and_routes() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_m3_srv_") as td:
        td_path = pathlib.Path(td)
        out_dir = td_path / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        w1 = _write_wav(td_path / "song_ok_1.wav", freq=440.0)
        w2 = _write_wav(td_path / "song_fail_2.wav", freq=523.25)
        w3 = _write_wav(td_path / "song_ok_3.wav", freq=659.25)

        runner = TaskRunner()
        try:
            app = create_app(token="m3-test-token", task_runner=runner)
            client = TestClient(app)
            headers = {"Authorization": "Bearer m3-test-token"}

            sys_res = client.get("/api/system/info", headers=headers)
            assert sys_res.status_code == 200
            sys_body = sys_res.json()
            assert "muscriptor_instruments" in sys_body and len(sys_body["muscriptor_instruments"]) >= 10
            assert "ffmpeg" in sys_body
            assert "muscriptor_gguf" in sys_body

            with mock.patch("midi_ai.server.routes.user_output_dir", return_value=out_dir):
                imp = client.post(
                    "/api/songs/import",
                    json={"paths": [str(w1), str(w2), str(w3)]},
                    headers=headers,
                )
                assert imp.status_code == 200
                songs = imp.json()["songs"]
                assert len(songs) == 3
                sids = [s["id"] for s in songs]

                class _FakeBatchTranscriber:
                    key = "transkun"
                    name = "FakeBatch"

                    def transcribe(self, audio_path, out_path, params, progress_cb=None, cancel_cb=None):
                        p = pathlib.Path(audio_path)
                        if "song_fail_2" in p.name:
                            raise RuntimeError("模拟单曲解码故障")
                        tr1 = MidiTrack("Piano", notes=[MidiNote(0.1, 0.6, 60, 90)], program=0)
                        tr2 = MidiTrack("Violin", notes=[MidiNote(0.2, 0.8, 72, 85)], program=40)
                        proj = MidiProject(tracks=[tr1, tr2], tempo=120.0, name=p.stem)
                        assign_track_colors(proj.tracks)
                        proj.save(out_path)
                        return proj

                with mock.patch(
                    "midi_ai.server.routes.get_transcriber",
                    return_value=_FakeBatchTranscriber(),
                ), mock.patch("midi_ai.server.routes.resolve_soundfont", return_value=None):
                    batch_res = client.post(
                        "/api/songs/batch",
                        json={
                            "song_ids": sids,
                            "mode": "transcribe",
                            "engine": "transkun",
                            "source": "original",
                        },
                        headers=headers,
                    )
                    assert batch_res.status_code == 200
                    tid = batch_res.json()["task"]["id"]
                    st = _wait_task(runner, tid)
                    assert st == TaskState.DONE
                    task_obj = runner.get(tid)
                    assert task_obj is not None
                    res = task_obj.result
                    assert res["succeeded"] == 2
                    assert len(res["errors"]) == 1
                    assert res["errors"][0]["song_id"] == sids[1]

                # 验证第 1 首与第 3 首正常完成并具备多轨着色，第 2 首失败未阻断第 3 首
                m1 = client.get(f"/api/songs/{sids[0]}/midi", headers=headers)
                m3 = client.get(f"/api/songs/{sids[2]}/midi", headers=headers)
                assert m1.status_code == 200 and m1.json()["project"]["note_count"] == 2
                assert m3.status_code == 200 and m3.json()["project"]["note_count"] == 2
                assert m1.json()["project"]["tracks"][0]["color"] != m1.json()["project"]["tracks"][1]["color"]

                # 验证 FFmpeg 状态路由与安装路由取消接口可正常响应
                ff_get = client.get("/api/system/ffmpeg", headers=headers)
                assert ff_get.status_code == 200 and "available" in ff_get.json()
                ff_cancel = client.post("/api/system/ffmpeg/cancel", headers=headers)
                assert ff_cancel.status_code == 200 and ff_cancel.json()["ok"] is True
        finally:
            runner.stop()


def main() -> int:
    tests = [
        test_muscriptor_instruments_and_track_colors,
        test_ffmpeg_zero_config_installer_and_priority,
        test_batch_queue_resilience_and_routes,
    ]
    for fn in tests:
        print(f"[RUN] {fn.__name__} ...", flush=True)
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
