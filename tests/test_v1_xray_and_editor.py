"""M1 旗舰功能回归测试：
1. 88 键 CQT 频谱计算与磁盘缓存
2. Ensemble Pro 投票置信度标注（3/2/1 模型共识）
3. 错音/漏音自动雷达检出（低共识 + 频谱极弱鬼音 + 漏音红区 + hotspots 排序）
4. 轻量修音 CRUD（PUT /midi 校验、POST /postprocess 二选一不冲掉手改、POST /midi/reset）
5. 框选局部重扒（POST /transcribe/region 精准替换选区内音符并保留区间外音符）
"""

from __future__ import annotations

import math
import pathlib
import sys
import tempfile
import time
import wave
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.piano_engines.ensemble_pro import fuse_piano_projects  # noqa: E402
from midi_ai.core.pitch_radar import analyze_pitch_radar, compute_piano_spectrogram  # noqa: E402
from midi_ai.core.task_runner import TaskRunner, TaskState  # noqa: E402
from midi_ai.server import create_app  # noqa: E402


def _write_two_tone_piano_wav(path: pathlib.Path, sr: int = 22050) -> pathlib.Path:
    """合成 3.0s 音频：
    - 0.2s–0.9s: 清晰 A4 (pitch=69, 440Hz)
    - 1.3s–2.1s: 清晰 C5 (pitch=72, 523.25Hz)（用于故意在 MIDI 漏掉制造漏音红区）
    - 2.4s–2.8s: 完全静音（用于检验此处硬塞的 MIDI 音符被雷达揪出为鬼音）
    """
    n = int(3.0 * sr)
    y = np.zeros(n, dtype=np.float32)
    s1, e1 = int(0.2 * sr), int(0.9 * sr)
    t1 = np.arange(e1 - s1, dtype=np.float32) / sr
    y[s1:e1] = 0.65 * np.sin(2.0 * math.pi * 440.0 * t1)
    s2, e2 = int(1.3 * sr), int(2.1 * sr)
    t2 = np.arange(e2 - s2, dtype=np.float32) / sr
    y[s2:e2] = 0.70 * np.sin(2.0 * math.pi * 523.251 * t2)
    pcm = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _wait_task(runner: TaskRunner, tid: str, timeout: float = 15.0) -> TaskState:
    deadline = time.time() + timeout
    while time.time() < deadline:
        t = runner.get(tid)
        if t is not None and not t.is_active:
            return t.state
        time.sleep(0.04)
    raise AssertionError(f"任务超时：{tid}")


def test_spectrogram_ensemble_votes_and_radar() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_m1_spec_") as td:
        wav = _write_two_tone_piano_wav(pathlib.Path(td) / "tones.wav")
        spec = compute_piano_spectrogram(wav, fps=20, use_cache=False)
        assert spec["n_bins"] == 88 and spec["n_frames"] >= 50
        assert spec["min_pitch"] == 21 and spec["max_pitch"] == 108

        # Ensemble Pro 投票置信度测试
        p_a = MidiProject(tracks=[MidiTrack("p", notes=[MidiNote(0.2, 0.8, 69, 90), MidiNote(1.3, 1.9, 72, 86)])])
        p_b = MidiProject(tracks=[MidiTrack("p", notes=[MidiNote(0.21, 0.82, 69, 88), MidiNote(1.31, 1.92, 72, 84)])])
        p_c = MidiProject(tracks=[MidiTrack("p", notes=[MidiNote(0.2, 0.81, 69, 92), MidiNote(2.5, 2.75, 64, 70)])])
        fused = fuse_piano_projects({"transkun": p_a, "bytedance_hr": p_b, "aria_amt": p_c})
        fused_notes = fused.tracks[0].notes
        n_69 = next(n for n in fused_notes if n.pitch == 69)
        n_72 = next(n for n in fused_notes if n.pitch == 72)
        assert n_69.votes == 3 and n_69.confidence >= 0.99
        assert n_72.votes == 2 and n_72.confidence >= 0.65

        # 构造待雷达扫描工程：保留 69(votes=3)，故意删掉 C5(72) 制造漏音，
        # 并放入一个静音区的鬼音 64(votes=1) 和一个低共识音符 67(votes=1)
        test_proj = MidiProject(
            tracks=[
                MidiTrack(
                    "Piano",
                    notes=[
                        MidiNote(0.2, 0.85, 69, 90, votes=3, confidence=1.0),
                        MidiNote(0.25, 0.75, 67, 70, votes=1, confidence=0.45),
                        MidiNote(2.45, 2.75, 64, 65, votes=1, confidence=0.45),
                    ],
                )
            ]
        )
        radar = analyze_pitch_radar(test_proj, spec)
        suspect_pitches = {s["pitch"]: s for s in radar["suspect_notes"]}
        assert 69 not in suspect_pitches, "三模型共识且有强频谱的 A4 不应误报"
        assert 67 in suspect_pitches and suspect_pitches[67]["kind"] == "low_consensus"
        assert 64 in suspect_pitches and suspect_pitches[64]["kind"] == "ghost_note"

        missed_pitches = [m["pitch"] for m in radar["missed_regions"]]
        assert 72 in missed_pitches, f"雷达应检出 1.3s 处漏掉的 C5(72)，实际检出={missed_pitches}"
        assert radar["summary"]["total_hotspots"] >= 3


def test_editor_api_and_region_retranscribe() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_m1_api_") as td:
        td_p = pathlib.Path(td)
        wav = _write_two_tone_piano_wav(td_p / "song.wav")
        runner = TaskRunner()
        app = create_app(token="tok-m1", task_runner=runner)
        hdr = {"Authorization": "Bearer tok-m1"}
        client = TestClient(app)

        sid = client.post("/api/songs/import", headers=hdr, json={"paths": [str(wav)]}).json()["songs"][0]["id"]
        entry = app.state.omip.songs[sid]
        entry.raw_project = MidiProject(
            tracks=[
                MidiTrack(
                    "Piano",
                    notes=[
                        MidiNote(0.2, 0.8, 69, 90, votes=3, confidence=1.0),
                        MidiNote(1.3, 1.8, 60, 75, votes=1, confidence=0.45),
                        MidiNote(2.3, 2.7, 76, 85, votes=3, confidence=1.0),
                    ],
                )
            ],
            tempo=120.0,
        )
        entry.processed_project = MidiProject(
            tracks=[
                MidiTrack(
                    "Piano",
                    notes=[
                        MidiNote(0.2, 0.8, 69, 90, votes=3, confidence=1.0),
                        MidiNote(1.3, 1.8, 60, 75, votes=1, confidence=0.45),
                        MidiNote(2.3, 2.7, 76, 85, votes=3, confidence=1.0),
                    ],
                )
            ],
            tempo=120.0,
        )
        entry.status = "transcribed"
        entry.transcribe_engine = "ensemble_pro"

        # 1) 频谱 + 雷达 API
        r_spec = client.get(f"/api/songs/{sid}/spectrogram", headers=hdr)
        assert r_spec.status_code == 200 and r_spec.json()["available"] is True
        r_rad = client.get(f"/api/songs/{sid}/radar", headers=hdr)
        assert r_rad.status_code == 200 and r_rad.json()["summary"]["missed_count"] >= 1

        # 2) PUT /midi 非法参数拦截 422
        r_bad = client.put(
            f"/api/songs/{sid}/midi",
            headers=hdr,
            json={"tracks": [{"name": "P", "notes": [{"start": 0.1, "end": 0.5, "pitch": 135, "velocity": 80}]}]},
        )
        assert r_bad.status_code == 422

        # 3) PUT /midi 合法手改 -> has_manual_edits=True
        r_ok = client.put(
            f"/api/songs/{sid}/midi",
            headers=hdr,
            json={
                "tempo": 120.0,
                "tracks": [{
                    "name": "Piano",
                    "notes": [
                        {"start": 0.2, "end": 0.8, "pitch": 69, "velocity": 90},
                        {"start": 1.35, "end": 1.85, "pitch": 72, "velocity": 95},
                        {"start": 2.3, "end": 2.7, "pitch": 76, "velocity": 85},
                    ],
                    "control_changes": [],
                }],
                "render": False,
            },
        )
        assert r_ok.status_code == 200 and r_ok.json()["has_manual_edits"] is True

        # 4) 后处理冲突保护：base="edited" 保留 hand-edited C5(72)；base="raw" 才回滚重算
        r_pp_keep = client.post(
            f"/api/songs/{sid}/postprocess",
            headers=hdr,
            json={"base": "edited", "quantize": False},
        )
        assert r_pp_keep.status_code == 200
        pitches_keep = [n["pitch"] for n in r_pp_keep.json()["project"]["tracks"][0]["notes"]]
        assert 72 in pitches_keep and r_pp_keep.json()["has_manual_edits"] is True

        # 5) 框选局部重扒 [1.2, 2.0]：只替换区间的 C5(72) -> 新音符 G5(79)，保留 0.2s 与 2.3s 音符
        class _FakeRegionTranscriber:
            def transcribe(self, audio_path, out_path, params, progress_cb=None, cancel_cb=None):
                # clip_start = max(0, 1.2 - 0.5) = 0.7 -> 相对时间 0.75 即全局 1.45s（落在 [1.2, 2.0] 内）
                return MidiProject(
                    tracks=[MidiTrack("Piano", notes=[MidiNote(0.75, 1.15, 79, 98, votes=3, confidence=1.0)])]
                )

        with mock.patch("midi_ai.server.routes.get_transcriber", return_value=_FakeRegionTranscriber()):
            r_reg = client.post(
                f"/api/songs/{sid}/transcribe/region",
                headers=hdr,
                json={"start_sec": 1.2, "end_sec": 2.0, "engine": "transkun", "pad_sec": 0.5},
            )
            assert r_reg.status_code == 200, r_reg.text
            tid = r_reg.json()["task"]["id"]
            assert _wait_task(runner, tid, timeout=10.0) == TaskState.DONE

        midi_after_reg = client.get(f"/api/songs/{sid}/midi", headers=hdr).json()
        pitches_after_reg = sorted(n["pitch"] for n in midi_after_reg["project"]["tracks"][0]["notes"])
        assert pitches_after_reg == [69, 76, 79], f"局部重扒结果异常：{pitches_after_reg}"

        # 6) POST /midi/reset 回退手改，且恢复到 processed_project
        r_rst = client.post(f"/api/songs/{sid}/midi/reset", headers=hdr)
        assert r_rst.status_code == 200 and r_rst.json()["has_manual_edits"] is False
        pitches_rst = sorted(n["pitch"] for n in r_rst.json()["project"]["tracks"][0]["notes"])
        assert pitches_rst == [60, 69, 76]

        runner.stop()


def main() -> int:
    test_spectrogram_ensemble_votes_and_radar()
    print("[PASS] M1 88键 CQT 热力图 + Ensemble Pro 投票置信度 + 错/漏音雷达")
    test_editor_api_and_region_retranscribe()
    print("[PASS] M1 频谱/雷达接口 + 修音 CRUD + 后处理手改保护 + 局部选区重扒 + 重置")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
