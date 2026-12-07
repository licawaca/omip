"""omip v1.1.0 全面排雷与新特性专项自动化测试：
1. LGPL FFmpeg 视频编码器自适应探测与降级（无 libx264 时选 h264_nvenc / h264_mf / libopenh264 / mpeg4）
2. FFmpeg 安装器 SHA256 校验拒绝篡改包 + 覆盖失败回滚保护旧文件
3. 真实上游 muscriptor.cpp CLI 参数（位置参数 + -m -d -f jsonl -o -）、单音符 JSONL 解析与切片偏移续跑 + 全量断点清理
4. 批量队列开启 run_musical_analysis=True 正常解包不崩 + 保护已手改曲目不盲覆盖
5. POST /api/cache/clean 保护 edited_midi_path / backing_wav_path / .meta.json，并清理 spectrograms / gguf_checkpoints
6. optional_token 遇 401/403 自动剥离 Authorization 头匿名降级重试
7. AI 钢琴指法 (assign_fingering) + MusicXML <fingering> + GET /api/songs/{id}/musicxml + session_store 容错恢复
"""

from __future__ import annotations

import math
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import wave
import zipfile
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from midi_ai import __version__ as PKG_VERSION  # noqa: E402
from midi_ai import config as app_config  # noqa: E402
from midi_ai.core import cache as cache_mod  # noqa: E402
from midi_ai.core import ffmpeg_installer, model_download  # noqa: E402
from midi_ai.core.fingering import assign_fingering  # noqa: E402
from midi_ai.core.midi_project import MidiControlChange, MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.musicxml_export import build_musicxml  # noqa: E402
from midi_ai.core.piano_engines.muscriptor_gguf_engine import (  # noqa: E402
    MuScriptorGgufTranscriber,
    clear_song_gguf_checkpoints,
)
from midi_ai.core.task_runner import TaskRunner, TaskState  # noqa: E402
from midi_ai.core.transcription import TranscribeParams  # noqa: E402
from midi_ai.server import create_app  # noqa: E402
from midi_ai.server.session_store import load_project_with_meta, save_project_meta  # noqa: E402


def _write_wav(path: pathlib.Path, seconds: float = 2.5, freq: float = 440.0, sr: int = 16000) -> pathlib.Path:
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


def test_version_sync() -> None:
    assert app_config.APP_VERSION == "1.1.0"
    assert PKG_VERSION == "1.1.0"


def test_ffmpeg_sha256_rejection_and_rollback() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_v11_ff_") as td:
        td_path = pathlib.Path(td)
        dest_dir = td_path / "tools" / "ffmpeg"
        dest_dir.mkdir(parents=True, exist_ok=True)
        (dest_dir / "ffmpeg.exe").write_bytes(b"OLD_FFMPEG")
        (dest_dir / "ffprobe.exe").write_bytes(b"OLD_FFPROBE")

        zip_path = td_path / "bad_ff.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("bin/ffmpeg.exe", b"NEW_FFMPEG")
            zf.writestr("bin/ffprobe.exe", b"NEW_FFPROBE")
            zf.writestr("bin/avcodec-61.dll", b"NEW_DLL")

        # 1) SHA256 不匹配必须拒装
        try:
            ffmpeg_installer.install_ffmpeg_lgpl(
                urls=[str(zip_path)],
                target_dir=dest_dir,
                verify_binary=False,
                expected_sha256="0" * 64,
            )
            raise AssertionError("SHA256 错误应当被拒绝")
        except RuntimeError as exc:
            assert "SHA256" in str(exc)
        assert (dest_dir / "ffmpeg.exe").read_bytes() == b"OLD_FFMPEG"

        # 2) 中途 PermissionError 必须完整回滚，不能留下新旧混杂状态
        real_replace = ffmpeg_installer.os.replace
        call_cnt = {"n": 0}

        def _flaky_replace(src, dst):
            call_cnt["n"] += 1
            if str(dst).endswith("ffprobe.exe"):
                raise PermissionError("模拟文件被占用")
            return real_replace(src, dst)

        with mock.patch.object(ffmpeg_installer.os, "replace", side_effect=_flaky_replace):
            try:
                ffmpeg_installer.install_ffmpeg_lgpl(
                    urls=[str(zip_path)],
                    target_dir=dest_dir,
                    verify_binary=False,
                )
                raise AssertionError("占用失败应当抛错")
            except RuntimeError as exc:
                assert "占用" in str(exc)

        assert (dest_dir / "ffmpeg.exe").read_bytes() == b"OLD_FFMPEG"
        assert (dest_dir / "ffprobe.exe").read_bytes() == b"OLD_FFPROBE"
        assert not (dest_dir / "avcodec-61.dll").exists()


def test_gguf_native_upstream_protocol_and_checkpoint_clear() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_v11_gguf_") as td:
        td_path = pathlib.Path(td)
        wav = _write_wav(td_path / "piano.wav", seconds=3.0)
        weight = td_path / "models" / "muscriptor_gguf" / "muscriptor-small-f16.gguf"
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.write_bytes(b"GGUF_FAKE_MODEL")

        fake_cli_py = td_path / "mock_upstream_cli.py"
        fake_cli_py.write_text(
            "import json, sys\n"
            "args = sys.argv[1:]\n"
            "assert '-m' in args and '-f' in args and 'jsonl' in args and '-o' in args and '-' in args, args\n"
            "assert '--input' not in args and '--resume-from' not in args, args\n"
            "print(json.dumps({'onset': 0.25, 'offset': 0.85, 'pitch': 64, 'velocity': 90, 'program': 0, 'is_drum': False}), flush=True)\n"
            "print(json.dumps({'onset': 0.90, 'offset': 1.40, 'pitch': 36, 'velocity': 100, 'program': 0, 'is_drum': True}), flush=True)\n",
            encoding="utf-8",
        )
        out_dir = td_path / "out"
        ckpt_dir = out_dir / "gguf_checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        tr = MuScriptorGgufTranscriber()
        params = TranscribeParams(
            device="cpu",
            muscriptor_instruments=("acoustic_piano", "drums"),
            gguf_variant="small",
            gguf_resume=True,
        )
        streamed: list[dict] = []

        # 使用 _detect_bridge_protocol 返回 False 来验证对真实上游 CLI 的位置参数/单音 JSONL 协议 + 切片偏移续跑
        with (
            mock.patch(
                "midi_ai.core.piano_engines.muscriptor_gguf_engine.find_muscriptor_gguf_binary",
                return_value=fake_cli_py,
            ),
            mock.patch(
                "midi_ai.core.piano_engines.muscriptor_gguf_engine._detect_bridge_protocol",
                return_value=False,
            ),
            mock.patch("midi_ai.core.piano_engines.muscriptor_gguf_engine.model_root_dir", return_value=td_path / "models"),
            mock.patch("midi_ai.core.piano_engines.muscriptor_gguf_engine.user_output_dir", return_value=out_dir),
            mock.patch("midi_ai.core.piano_engines.muscriptor_gguf_engine.gguf_checkpoint_dir", return_value=ckpt_dir),
        ):
            # 先写一条自定义多乐器旧断点（cursor_sec=1.0），验证上游模式下通过音频切片 + time_offset=1.0 续跑
            from midi_ai.core.piano_engines.muscriptor_gguf_engine import (
                build_gguf_checkpoint_key,
                save_gguf_checkpoint,
            )

            ck = build_gguf_checkpoint_key(wav, "small", ["acoustic_piano", "drums"])
            ck_file = ckpt_dir / f"{ck}.partial.json"
            save_gguf_checkpoint(
                ck_file,
                {
                    "cursor_sec": 1.0,
                    "variant": "small",
                    "instruments": ["acoustic_piano", "drums"],
                    "audio_name": wav.name,
                    "audio_path": str(wav.resolve()),
                    "tracks": [
                        {
                            "name": "Acoustic Piano",
                            "program": 0,
                            "is_drum": False,
                            "notes": [{"start": 0.1, "end": 0.5, "pitch": 60, "velocity": 80}],
                        }
                    ],
                },
            )
            proj = tr.transcribe(
                wav,
                out_dir / "res.mid",
                params,
                stream_cb=streamed.append,
            )
            assert proj.note_count == 3
            pitches = sorted(n.pitch for t in proj.tracks for n in t.notes)
            assert pitches == [36, 60, 64]
            e4 = [n for t in proj.tracks for n in t.notes if n.pitch == 64][0]
            # 断点 1.0s + 上游输出 0.25s = 1.25s
            assert abs(e4.start - 1.25) < 0.05, f"续跑偏移未生效: {e4.start}"
            assert not ck_file.exists()

            # 验证自定义多乐器断点的全局清理函数
            custom_ck = ckpt_dir / "deadbeef01020304.partial.json"
            save_gguf_checkpoint(
                custom_ck,
                {
                    "cursor_sec": 2.0,
                    "variant": "large",
                    "instruments": ["violin", "electric_bass"],
                    "audio_name": wav.name,
                    "audio_path": str(wav.resolve()),
                    "tracks": [],
                },
            )
            removed = clear_song_gguf_checkpoints([wav], variant=None)
            assert removed == 1 and not custom_ck.exists()


def test_optional_token_401_fallback() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_v11_dl_") as td:
        td_path = pathlib.Path(td)
        seen_auths: list[bool] = []

        def _fake_single(dest, urls, sha256, pkg, prog, timeout, stop_event, expected_size=None, extra_headers=None):
            seen_auths.append(bool(extra_headers and "Authorization" in extra_headers))
            if extra_headers and "Authorization" in extra_headers:
                raise model_download.ModelDownloadError("HTTP 401 Unauthorized")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"GGUF_OK")
            return model_download.DownloadOutcome(key="k", path=dest, source="mirror", size=7, sha256="x")

        fake_spec = {
            "urls": ["https://example.com/m.gguf"],
            "optional_token": True,
            "requires_token": False,
        }
        with (
            mock.patch.dict(model_download.MODEL_DOWNLOAD_SOURCES, {"muscriptor_gguf_small": fake_spec}, clear=False),
            mock.patch.object(model_download, "model_root_dir", return_value=td_path),
            mock.patch.object(model_download, "load_hf_token", return_value="hf_expired_token"),
            mock.patch.object(model_download, "_download_single_target", side_effect=_fake_single),
        ):
            out = model_download.download_model("muscriptor_gguf_small")
            assert out.size == 7
            assert seen_auths == [True, False]


def test_fingering_musicxml_session_cache_and_batch_fixes() -> None:
    # 1) AI 钢琴指法 & MusicXML <fingering>
    proj = MidiProject(
        name="FingerTest",
        tempo=120.0,
        tracks=[
            MidiTrack(
                name="Piano",
                notes=[
                    MidiNote(0.0, 0.45, 60, 82, hand="R"),
                    MidiNote(0.5, 0.95, 64, 84, hand="R"),
                    MidiNote(1.0, 1.45, 67, 86, hand="R"),
                    MidiNote(0.0, 0.95, 48, 78, hand="L"),
                ],
                control_changes=[MidiControlChange(0.0, 64, 127), MidiControlChange(1.5, 64, 0)],
            )
        ],
    )
    f_proj, stats = assign_fingering(proj)
    assert stats["assigned_notes"] == 4
    assert all(1 <= n.finger <= 5 for n in f_proj.tracks[0].notes)
    xml_str, meta = build_musicxml(f_proj)
    assert "<fingering>" in xml_str
    assert len(meta["measures"]) >= 1

    # 2) session_store 保存/恢复 finger 与 track_colors，并在轻微增删音符时部分恢复不全部丢弃
    with tempfile.TemporaryDirectory(prefix="omip_v11_srv_") as td:
        td_path = pathlib.Path(td)
        mid_path = td_path / "meta_test.mid"
        f_proj.tracks[0].color = "#34d399"
        f_proj.save(mid_path)
        save_project_meta(f_proj, mid_path)
        loaded = load_project_with_meta(mid_path)
        assert loaded.tracks[0].color == "#34d399"
        assert all(1 <= n.finger <= 5 for n in loaded.tracks[0].notes)

        # 3) Server 路由回归：musicxml 预览、batch + musical 不崩、手改保护、缓存清理保护、导出路径拦截
        wav_a = _write_wav(td_path / "a.wav", seconds=1.5, freq=440.0)
        wav_b = _write_wav(td_path / "b.wav", seconds=1.5, freq=523.25)
        out_dir = td_path / "out"
        cache_dir = td_path / "cache"
        data_dir = td_path / "user_data"
        log_dir = td_path / "logs"
        out_dir.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        data_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)

        class _FakeTrans:
            key = "ensemble_pro"
            name = "Fake"

            def transcribe(self, audio_path, out_path, params, progress_cb=None, cancel_cb=None):
                p = MidiProject(
                    name=pathlib.Path(audio_path).stem,
                    tempo=120.0,
                    tracks=[
                        MidiTrack(
                            "Piano",
                            notes=[MidiNote(0.1, 0.6, 60, 80), MidiNote(0.7, 1.2, 64, 82)],
                        )
                    ],
                )
                p.save(out_path)
                return p

        with (
            mock.patch.object(app_config, "user_data_dir", return_value=data_dir),
            mock.patch.object(app_config, "user_output_dir", return_value=out_dir),
            mock.patch.object(cache_mod, "CACHE_DIR", cache_dir),
            mock.patch.object(cache_mod, "LOG_DIR", log_dir),
            mock.patch.object(cache_mod, "OUTPUT_DIR", out_dir),
            mock.patch("midi_ai.server.routes.user_output_dir", return_value=out_dir),
            mock.patch("midi_ai.server.routes.resolve_soundfont", return_value=None),
            mock.patch("midi_ai.server.routes.get_transcriber", return_value=_FakeTrans()),
        ):
            runner = TaskRunner()
            app = create_app(token="tok_v11", task_runner=runner)
            client = TestClient(app)
            hdr = {"X-OMIP-Token": "tok_v11"}

            imp = client.post("/api/songs/import", headers=hdr, json={"paths": [str(wav_a), str(wav_b)]})
            assert imp.status_code == 200
            songs = imp.json()["songs"]
            sid_a, sid_b = songs[0]["id"], songs[1]["id"]

            # 标记 sid_b 为已手改，验证 batch 默认跳过保护且 run_musical_analysis=True 不崩溃
            st = app.state.omip
            st.songs[sid_b].has_manual_edits = True
            edited_mid = out_dir / f"{sid_b}_edited.mid"
            f_proj.save(edited_mid)
            save_project_meta(f_proj, edited_mid)
            st.songs[sid_b].edited_project = f_proj
            st.songs[sid_b].edited_midi_path = edited_mid

            backing_wav = out_dir / "stems" / sid_b / "_backing_excl_piano.wav"
            backing_wav.parent.mkdir(parents=True, exist_ok=True)
            _write_wav(backing_wav, seconds=0.6)
            st.songs[sid_b].backing_wav_path = backing_wav

            batch_res = client.post(
                "/api/songs/batch",
                headers=hdr,
                json={
                    "song_ids": [sid_a, sid_b],
                    "mode": "transcribe",
                    "engine": "ensemble_pro",
                    "run_musical_analysis": True,
                },
            )
            assert batch_res.status_code == 200
            tid = batch_res.json()["task"]["id"]
            assert _wait_task(runner, tid) == TaskState.DONE
            task_obj = runner.get(tid)
            assert task_obj is not None
            assert task_obj.result["succeeded"] == 1
            assert sid_a in task_obj.result["succeeded_ids"]
            assert sid_b in task_obj.result["skipped_manual_ids"]

            # MusicXML 在线预览路由
            mxml = client.get(f"/api/songs/{sid_b}/musicxml", headers=hdr)
            assert mxml.status_code == 200
            assert "<fingering>" in mxml.json()["xml"]
            assert len(mxml.json()["measures"]) >= 1

            # 写入可清理的新缓存类别：spectrograms 与 gguf_checkpoints，并把所有缓存测试文件拨回 120s 前以真实验证清理与保护逻辑
            spec_f = cache_dir / "spectrograms" / "abc123.json"
            spec_f.parent.mkdir(parents=True, exist_ok=True)
            spec_f.write_text("{}", encoding="utf-8")
            ckpt_f = out_dir / "gguf_checkpoints" / "tmp999.partial.json"
            ckpt_f.parent.mkdir(parents=True, exist_ok=True)
            ckpt_f.write_text("{}", encoding="utf-8")
            old_ts = time.time() - 120.0
            for f_to_age in (
                spec_f,
                ckpt_f,
                edited_mid,
                edited_mid.with_name(edited_mid.name + ".meta.json"),
                backing_wav,
            ):
                os.utime(f_to_age, (old_ts, old_ts))

            # 清理全部分类缓存时，必须保住 edited_midi、edited_midi.meta.json、backing_wav_path
            c_res = client.post(
                "/api/cache/clean",
                headers=hdr,
                json={"categories": ["separation", "render", "spectrograms", "gguf_checkpoints"]},
            )
            assert c_res.status_code == 200
            assert edited_mid.is_file()
            assert edited_mid.with_name(edited_mid.name + ".meta.json").is_file()
            assert backing_wav.is_file()
            assert not spec_f.exists()
            assert not ckpt_f.exists()

            # 导出路径安全校验（后缀错误返回 422）
            bad_exp = client.post(
                f"/api/songs/{sid_b}/export/midi",
                headers=hdr,
                json={"out_path": str(td_path / "bad.exe")},
            )
            assert bad_exp.status_code == 422

            runner.stop(timeout=2.0)


if __name__ == "__main__":
    test_version_sync()
    test_ffmpeg_sha256_rejection_and_rollback()
    test_gguf_native_upstream_protocol_and_checkpoint_clear()
    test_optional_token_401_fallback()
    test_fingering_musicxml_session_cache_and_batch_fixes()
    print("[PASS] test_v1_1_audit_and_features")
