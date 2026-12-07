"""M4 自动化集成回归测试（GGUF + Vulkan 原生 Sidecar 流式引擎）：
1. GGUF 3 档模型免 HF Token 注册 & /api/muscriptor-gguf/status 状态校验
2. 真实轻量 Python 子进程模拟 Sidecar：JSON Lines 实时进度 + 增量多轨音符解析
3. 暂停 / 取消清理（含 Win32 Job Object）+ .partial.json 断点自动保存
4. --resume-from 断点续跑：无缝拼接前段断点音符与后段新增音符并在完成后清理断点
5. FastAPI + /ws WebSocket 端到端实测 transcribe_stream_notes 实时流式推流
6. GitHub Actions Vulkan 自动编译工作流 YAML & 本机编译脚本合规校验
"""

from __future__ import annotations

import math
import os
import pathlib
import sys
import tempfile
import threading
import time
import wave
from unittest import mock

import numpy as np
import yaml
from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from midi_ai.config import MODEL_DOWNLOAD_SOURCES, MODEL_MIN_TIER, MODEL_WEIGHT_RELATIVE  # noqa: E402
from midi_ai.core.piano_engines.muscriptor_gguf_engine import (  # noqa: E402
    MuScriptorGgufTranscriber,
    build_gguf_checkpoint_key,
    get_muscriptor_gguf_status,
)
from midi_ai.core.task_runner import TaskRunner, TaskState  # noqa: E402
from midi_ai.core.transcription import TranscribeParams, get_transcriber  # noqa: E402
from midi_ai.exceptions import TaskCancelled  # noqa: E402
from midi_ai.server import create_app  # noqa: E402


_MOCK_SIDECAR_CODE = '''
import argparse, json, sys, time

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--input", required=True)
p.add_argument("--output", required=True)
p.add_argument("--device", default="cpu")
p.add_argument("--format", default="jsonl")
p.add_argument("--instruments", default="")
p.add_argument("--resume-from", type=float, default=0.0)
p.add_argument("--pause-hold", action="store_true")
args, _ = p.parse_known_args()

def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\\n")
    sys.stdout.flush()

emit({"type": "ready", "backend": args.device, "device": "MockVulkanGPU"})

if args.resume_from <= 0.01:
    emit({"type": "progress", "progress": 0.3, "stage": "chunk 1/2", "cursor_sec": 0.6})
    emit({
        "type": "notes",
        "track": "Acoustic Piano",
        "program": 0,
        "is_drum": False,
        "cursor_sec": 0.6,
        "notes": [
            {"start": 0.1, "end": 0.45, "pitch": 60, "velocity": 88},
            {"start": 0.5, "end": 0.6, "pitch": 64, "velocity": 90},
        ],
    })
    if "HOLD_ONCE" in args.model:
        time.sleep(5.0)
        sys.exit(0)

if args.resume_from < 1.2:
    emit({"type": "progress", "progress": 0.85, "stage": "chunk 2/2", "cursor_sec": 1.2})
    emit({
        "type": "notes",
        "track": "Violin",
        "program": 40,
        "is_drum": False,
        "cursor_sec": 1.2,
        "notes": [
            {"start": 0.65, "end": 1.15, "pitch": 72, "velocity": 84},
        ],
    })
    emit({
        "type": "notes",
        "track": "Drums",
        "program": 0,
        "is_drum": True,
        "cursor_sec": 1.2,
        "notes": [
            {"start": 0.7, "end": 0.8, "pitch": 36, "velocity": 100},
        ],
    })

emit({"type": "done", "midi_path": args.output})
'''


def _write_wav(path: pathlib.Path, seconds: float = 1.4, sr: int = 16000) -> pathlib.Path:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    y = 0.25 * np.sin(2.0 * math.pi * 440.0 * t)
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


def test_gguf_specs_and_registry() -> None:
    for key in ("muscriptor_gguf_small", "muscriptor_gguf_medium", "muscriptor_gguf_large"):
        spec = MODEL_DOWNLOAD_SOURCES[key]
        assert spec["requires_token"] is False
        assert key in MODEL_MIN_TIER
        assert key in MODEL_WEIGHT_RELATIVE
        assert any("hf-mirror.com/DamRsn/muscriptor-gguf" in u for u in spec["urls"])
    tr = get_transcriber("muscriptor_gguf")
    assert isinstance(tr, MuScriptorGgufTranscriber)


def test_gguf_stream_cancel_and_resume() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_m4_gguf_") as td:
        td_path = pathlib.Path(td)
        model_root = td_path / "models"
        out_root = td_path / "output"
        sidecar_py = td_path / "mock_sidecar.py"
        sidecar_py.write_text(_MOCK_SIDECAR_CODE, encoding="utf-8")

        wav = _write_wav(td_path / "demo.wav")
        # 先使用含 HOLD_ONCE 的文件名测试：吐出前 2 个音符后阻塞 -> 触发取消并存断点
        hold_dir = td_path / "HOLD_ONCE_root" / "muscriptor_gguf"
        hold_dir.mkdir(parents=True, exist_ok=True)
        hold_gguf = hold_dir / "muscriptor-medium-f16.gguf"
        hold_gguf.write_bytes(b"GGUF\x03\x00\x00\x00TEST_WEIGHT_HOLD")

        out_mid = td_path / "out.mid"
        params = TranscribeParams(
            device="cpu",
            muscriptor_instruments=("acoustic_piano", "violin", "drums"),
            gguf_variant="medium",
            gguf_resume=True,
        )

        streamed: list[dict] = []
        cancel_ev = threading.Event()

        def _on_stream(ev: dict) -> None:
            streamed.append(ev)
            # 收到第一批音符后立刻触发暂停取消
            cancel_ev.set()

        with mock.patch("midi_ai.core.piano_engines.muscriptor_gguf_engine.find_muscriptor_gguf_binary", return_value=sidecar_py), \
             mock.patch("midi_ai.core.piano_engines.muscriptor_gguf_engine.model_root_dir", return_value=td_path / "HOLD_ONCE_root"), \
             mock.patch("midi_ai.core.piano_engines.muscriptor_gguf_engine.user_output_dir", return_value=out_root):
            tr = MuScriptorGgufTranscriber()
            raised_cancel = False
            try:
                tr.transcribe(
                    wav,
                    out_mid,
                    params,
                    cancel_cb=cancel_ev.is_set,
                    stream_cb=_on_stream,
                )
            except TaskCancelled:
                raised_cancel = True
            assert raised_cancel, "取消流式转写应抛出 TaskCancelled"
            assert len(streamed) == 1 and streamed[0]["total_notes"] == 2

            ckpt_key = build_gguf_checkpoint_key(wav, "medium", params.muscriptor_instruments)
            ckpt_file = out_root / "gguf_checkpoints" / f"{ckpt_key}.partial.json"
            assert ckpt_file.is_file(), "暂停取消后必须持久化断点 .partial.json"

            # 用不含 HOLD_ONCE 的模型路径续跑（同一模型根相对文件名一致、音频未变，自动接续同一断点）
            normal_root = td_path / "normal_root"
            normal_gguf = normal_root / "muscriptor_gguf" / "muscriptor-medium-f16.gguf"
            normal_gguf.parent.mkdir(parents=True, exist_ok=True)
            normal_gguf.write_bytes(b"GGUF\x03\x00\x00\x00TEST_WEIGHT_OK")

        # 切换到 normal_root，同一音频 + variant + instruments 键自动接续前面 2 个音符并跑完后 2 个音符
        streamed_resume: list[dict] = []
        with mock.patch("midi_ai.core.piano_engines.muscriptor_gguf_engine.find_muscriptor_gguf_binary", return_value=sidecar_py), \
             mock.patch("midi_ai.core.piano_engines.muscriptor_gguf_engine.model_root_dir", return_value=normal_root), \
             mock.patch("midi_ai.core.piano_engines.muscriptor_gguf_engine.user_output_dir", return_value=out_root):
            st_info = get_muscriptor_gguf_status()
            assert st_info["binary_found"] is True
            assert st_info["any_weight_ready"] is True

            tr2 = MuScriptorGgufTranscriber()
            proj = tr2.transcribe(
                wav,
                out_mid,
                params,
                stream_cb=streamed_resume.append,
            )
            assert proj.note_count == 4, f"断点续跑应拼出全部 4 个音符，实得 {proj.note_count}"
            assert len(proj.tracks) == 3
            assert any(t.is_drum for t in proj.tracks)
            assert out_mid.is_file()
            assert not ckpt_file.is_file(), "正常完成后应自动清除断点文件"
            replayed_and_new = sum(len(e.get("notes") or []) for e in streamed_resume)
            assert replayed_and_new == 4, f"续跑流式事件应包含回放+新增共4个音符，实得 {replayed_and_new}"


def test_gguf_websocket_stream_integration() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_m4_ws_") as td:
        td_path = pathlib.Path(td)
        model_root = td_path / "models"
        out_root = td_path / "output"
        out_root.mkdir(parents=True, exist_ok=True)
        wpath = model_root / MODEL_WEIGHT_RELATIVE["muscriptor_gguf_medium"]
        wpath.parent.mkdir(parents=True, exist_ok=True)
        wpath.write_bytes(b"GGUF\x03\x00\x00\x00WS_TEST")

        sidecar_py = td_path / "mock_ws_sidecar.py"
        sidecar_py.write_text(_MOCK_SIDECAR_CODE, encoding="utf-8")
        wav = _write_wav(td_path / "ws_demo.wav")

        runner = TaskRunner()
        try:
            app = create_app(token="m4-ws-token", task_runner=runner)
            client = TestClient(app)
            headers = {"Authorization": "Bearer m4-ws-token"}

            with mock.patch("midi_ai.server.routes.user_output_dir", return_value=out_root), \
                 mock.patch("midi_ai.server.routes.resolve_soundfont", return_value=None), \
                 mock.patch("midi_ai.core.piano_engines.muscriptor_gguf_engine.find_muscriptor_gguf_binary", return_value=sidecar_py), \
                 mock.patch("midi_ai.core.piano_engines.muscriptor_gguf_engine.model_root_dir", return_value=model_root), \
                 mock.patch("midi_ai.core.piano_engines.muscriptor_gguf_engine.user_output_dir", return_value=out_root):
                imp = client.post("/api/songs/import", json={"paths": [str(wav)]}, headers=headers)
                assert imp.status_code == 200
                sid = imp.json()["songs"][0]["id"]

                status_res = client.get("/api/muscriptor-gguf/status", headers=headers)
                assert status_res.status_code == 200 and status_res.json()["binary_found"] is True

                ws_events: list[dict] = []
                with client.websocket_connect("/ws") as ws:
                    ws.send_json({"type": "auth", "token": "m4-ws-token"})
                    auth_ack = ws.receive_json()
                    assert auth_ack["type"] == "auth_ok"

                    tr_res = client.post(
                        f"/api/songs/{sid}/transcribe",
                        json={
                            "engine": "muscriptor_gguf",
                            "source": "original",
                            "device": "cpu",
                            "muscriptor_instruments": ["acoustic_piano", "violin", "drums"],
                            "gguf_variant": "medium",
                        },
                        headers=headers,
                    )
                    assert tr_res.status_code == 200
                    tid = tr_res.json()["task"]["id"]

                    deadline = time.time() + 15.0
                    while time.time() < deadline:
                        ev = ws.receive_json()
                        ws_events.append(ev)
                        if ev.get("type") == "task_finished" and ev.get("task", {}).get("id") == tid:
                            break

                assert _wait_task(runner, tid) == TaskState.DONE
                stream_evs = [e for e in ws_events if e.get("type") == "transcribe_stream_notes"]
                assert len(stream_evs) >= 1, f"WS 必须收到实时流式音符推送，实际事件：{[e.get('type') for e in ws_events]}"
                stream_note_total = sum(len(e.get("notes") or []) for e in stream_evs)
                assert stream_note_total == 4, f"WS 实时流式推流应无损送达全部 4 个音符，实得 {stream_note_total}"
                midi_res = client.get(f"/api/songs/{sid}/midi", headers=headers)
                assert midi_res.status_code == 200
                assert midi_res.json()["project"]["note_count"] == 4
        finally:
            runner.stop()


def test_vulkan_workflow_and_build_assets() -> None:
    wf_path = ROOT / ".github" / "workflows" / "build-muscriptor-gguf.yml"
    ps1_path = ROOT / "build" / "build_muscriptor_gguf.ps1"
    bridge_path = ROOT / "native" / "muscriptor-gguf-sidecar" / "omip_sidecar_bridge.py"
    assert wf_path.is_file() and ps1_path.is_file() and bridge_path.is_file()

    data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert "jobs" in data and "build-windows-vulkan" in data["jobs"]
    ps1_txt = ps1_path.read_text(encoding="utf-8")
    assert "GGML_VULKAN" in ps1_txt and "omip-muscriptor-gguf.exe" in ps1_txt


def main() -> int:
    tests = [
        test_gguf_specs_and_registry,
        test_gguf_stream_cancel_and_resume,
        test_gguf_websocket_stream_integration,
        test_vulkan_workflow_and_build_assets,
    ]
    for fn in tests:
        print(f"[RUN] {fn.__name__} ...", flush=True)
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
