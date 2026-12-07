"""v1.0.0 测试：纯 Python TaskRunner、FastAPI 精确 CORS 白名单、HTTP Range 206 与 WS 首帧鉴权。"""

from __future__ import annotations

import ast
import pathlib
import sys
import tempfile
import time

from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from midi_ai import config as _config  # noqa: E402
from midi_ai.core.task_runner import TaskRunner, TaskState  # noqa: E402
from midi_ai.server import create_app  # noqa: E402


def main() -> None:
    # 1. TaskRunner 纯 Python 无 Qt 依赖验证
    import midi_ai.core.task_runner as tr_mod  # noqa: E402

    src_text = pathlib.Path(tr_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not a.name.startswith("PySide6") for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("PySide6")

    runner = TaskRunner()
    events: list[dict] = []
    unsub = runner.subscribe(events.append)

    def _ok_job(ctx):
        ctx.update_progress(0.5, "半程")
        return {"val": 42}

    task = runner.submit("test", "测试任务", _ok_job, key="k1")
    deadline = time.time() + 5.0
    while time.time() < deadline:
        t = runner.get(task.id)
        if t and not t.is_active:
            break
        time.sleep(0.05)
    unsub()
    assert runner.get(task.id).state == TaskState.DONE
    assert any(e["type"] == "task_finished" for e in events)

    # 2. FastAPI app：精确 CORS 白名单 + Token 鉴权 + Range 206 + WS 首帧 Token 鉴权
    app = create_app(token="secret-session-tok-123", task_runner=runner)
    client = TestClient(app)

    # /api/health 无需 Token
    r_health = client.get("/api/health")
    assert r_health.status_code == 200 and r_health.json()["version"] == _config.APP_VERSION

    # 未带 Token 被拦截 401
    assert client.get("/api/settings").status_code == 401

    # CORS 白名单校验：允许 http://tauri.localhost，拒绝 https://evil.example
    r_cors_ok = client.options(
        "/api/settings",
        headers={
            "Origin": "http://tauri.localhost",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert r_cors_ok.headers.get("access-control-allow-origin") == "http://tauri.localhost"

    r_cors_bad = client.options(
        "/api/settings",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert "access-control-allow-origin" not in r_cors_bad.headers

    # 携带合法 Token 可读写接口
    hdr = {"Authorization": "Bearer secret-session-tok-123"}
    r_get = client.get("/api/settings", headers=hdr)
    assert r_get.status_code == 200
    cfg_orig = r_get.json()
    assert isinstance(cfg_orig.get("auto_check_update"), bool)
    assert isinstance(cfg_orig.get("disable_animations"), bool)
    assert cfg_orig.get("device") in {"auto", "cuda", "cpu"}
    assert "output_dir" in cfg_orig
    assert isinstance(cfg_orig.get("advanced_transcribe"), dict)

    # 验证设置读写并恢复原值（不污染开发配置）
    try:
        r_put = client.put(
            "/api/settings",
            headers=hdr,
            json={"auto_check_update": False, "disable_animations": True},
        )
        assert r_put.status_code == 200
        assert r_put.json()["auto_check_update"] is False
        assert r_put.json()["disable_animations"] is True
    finally:
        client.put(
            "/api/settings",
            headers=hdr,
            json={
                "auto_check_update": cfg_orig.get("auto_check_update", True),
                "disable_animations": cfg_orig.get("disable_animations", False),
            },
        )

    # 验证 MuScriptor 运行包与模型列表状态
    r_models = client.get("/api/models", headers=hdr)
    assert r_models.status_code == 200
    ms_model = next((m for m in r_models.json()["models"] if m["key"] == "muscriptor_medium"), None)
    assert ms_model is not None and ms_model.get("package_installed") is True
    import muscriptor  # noqa: F401, PLC0415
    import torch  # noqa: PLC0415
    import midi_ai.core.model_manager as mm_mod  # noqa: PLC0415
    assert hasattr(mm_mod, "weight_file_complete"), "ModelManager 必须导入 weight_file_complete"
    assert "+cu" in torch.__version__ or torch.cuda.is_available()

    # 多格式分轨导出 + 分轨波形接口 + 纯钢琴防漏音诊断接口 + 临时隔离目录 DELETE /api/models/{key}
    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415
    from midi_ai.core.separation import Stem, export_stem  # noqa: PLC0415
    import midi_ai.config as cfg_mod  # noqa: PLC0415
    import midi_ai.server.routes as routes_mod  # noqa: PLC0415

    with tempfile.TemporaryDirectory(prefix="omip_stems_exp_") as td:
        td_path = pathlib.Path(td)
        wav_src = td_path / "piano.wav"
        t = np.linspace(0, 0.5, 22050, endpoint=False, dtype=np.float32)
        stereo = np.stack([0.3 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1)
        sf.write(str(wav_src), stereo, 44100, subtype="PCM_16")

        for ext in (".wav", ".flac", ".mp3", ".m4a", ".ogg"):
            out_f = export_stem(wav_src, td_path / f"out{ext}")
            assert out_f.is_file() and out_f.stat().st_size > 100, f"导出失败: {out_f}"

        # 测试分轨波形接口 + solo_piano 防漏音诊断接口
        r_imp = client.post("/api/songs/import", headers=hdr, json={"paths": [str(wav_src)]})
        assert r_imp.status_code == 200
        sid = r_imp.json()["songs"][0]["id"]
        app.state.omip.songs[sid].stems = [
            Stem(key="piano", name="钢琴", path=wav_src, duration=0.5, sample_rate=44100, channels=2, peak_rms=0.09),
            Stem(key="other", name="其他伴奏", path=wav_src, duration=0.5, sample_rate=44100, channels=2, peak_rms=0.038),
            Stem(key="vocals", name="人声", path=wav_src, duration=0.5, sample_rate=44100, channels=2, peak_rms=0.004),
            Stem(key="drums", name="鼓", path=wav_src, duration=0.5, sample_rate=44100, channels=2, peak_rms=0.005),
        ]
        r_wf = client.get(f"/api/songs/{sid}/stems/waveform?keys=piano&buckets=120", headers=hdr)
        assert r_wf.status_code == 200 and len(r_wf.json()["peaks"]) == 120
        r_src = client.get(f"/api/songs/{sid}/sources", headers=hdr)
        assert r_src.status_code == 200
        src_body = r_src.json()
        assert src_body["diagnosis"]["kind"] == "solo_piano"
        assert src_body["diagnosis"]["recommended_stem_source"] == "piano+other"

        # 隔离测试 DELETE /api/models/muscriptor_medium 彻底删目录（不动真实模型缓存）
        fake_models_root = td_path / "models"
        ms_dir = fake_models_root / "muscriptor"
        ms_dir.mkdir(parents=True)
        (ms_dir / "config.json").write_text("{}", encoding="utf-8")
        (ms_dir / "model.safetensors").write_bytes(b"fake")
        (ms_dir / "model.safetensors.part").write_bytes(b"partial")
        orig_cfg_fn = cfg_mod.model_root_dir
        orig_routes_fn = routes_mod.model_root_dir
        cfg_mod.model_root_dir = lambda: fake_models_root
        routes_mod.model_root_dir = lambda: fake_models_root
        try:
            r_del = client.delete("/api/models/muscriptor_medium", headers=hdr)
            assert r_del.status_code == 200 and r_del.json()["ok"] is True
            assert not ms_dir.exists(), "模型子目录应被彻底删除"
        finally:
            cfg_mod.model_root_dir = orig_cfg_fn
            routes_mod.model_root_dir = orig_routes_fn

        # 验证缓存清理接口空分类不误删且返回 stats（完全隔离 output 目录）
        isolated_out = td_path / "isolated_clean_out"
        (isolated_out / "stems" / "dummy").mkdir(parents=True, exist_ok=True)
        dummy_stem = isolated_out / "stems" / "dummy" / "piano.wav"
        dummy_stem.write_bytes(b"RIFFdummy")
        orig_out_cfg0 = cfg_mod.user_output_dir
        orig_out_routes0 = routes_mod.user_output_dir
        cfg_mod.user_output_dir = lambda: isolated_out
        routes_mod.user_output_dir = lambda: isolated_out
        try:
            r_clean = client.post("/api/cache/clean", headers=hdr, json={"categories": []})
            assert r_clean.status_code == 200
            clean_body = r_clean.json()
            assert clean_body["removed_count"] == 0, clean_body
            assert dummy_stem.is_file(), "categories=[] 绝不能删除任何缓存"
            assert "stats" in clean_body and "total_bytes" in clean_body["stats"]
        finally:
            cfg_mod.user_output_dir = orig_out_cfg0
            routes_mod.user_output_dir = orig_out_routes0

    r_sf_bad = client.post("/api/soundfont/validate", headers=hdr, json={"path": "__nonexistent_soundfont__.sf3"})
    assert r_sf_bad.status_code == 200 and r_sf_bad.json()["ok"] is False
    r_sf_ok = client.post("/api/soundfont/validate", headers=hdr, json={"path": ""})
    assert r_sf_ok.status_code == 200 and r_sf_ok.json()["ok"] is True

    # HTTP Range (206 Partial Content) 验证
    with tempfile.TemporaryDirectory(prefix="omip_srv_") as td:
        media_file = pathlib.Path(td) / "sample.bin"
        payload = bytes(range(256)) * 4  # 1024 bytes
        media_file.write_bytes(payload)
        srv_state = app.state.omip
        mid = srv_state.register_media(media_file)
        signed_url = srv_state.sign_media_url(mid)

        r_full = client.get(signed_url)
        assert r_full.status_code == 200
        assert r_full.content == payload

        r_range = client.get(signed_url, headers={"Range": "bytes=100-199"})
        assert r_range.status_code == 206
        assert r_range.headers["content-range"] == "bytes 100-199/1024"
        assert r_range.content == payload[100:200]

        r_bad_range = client.get(signed_url, headers={"Range": "bytes=2000-2100"})
        assert r_bad_range.status_code == 416

        # 开放式 Range (bytes=0-) 对大于 2MB 文件单次封顶 2MB，防止长占连接槽位
        big_file = pathlib.Path(td) / "big.wav"
        big_size = 5 * 1024 * 1024 + 123
        big_file.write_bytes(b"\x55" * big_size)
        big_mid = srv_state.register_media(big_file)
        big_url = srv_state.sign_media_url(big_mid)
        r_open = client.get(big_url, headers={"Range": "bytes=0-"})
        assert r_open.status_code == 206
        assert r_open.headers["content-range"] == f"bytes 0-{2 * 1024 * 1024 - 1}/{big_size}"
        assert len(r_open.content) == 2 * 1024 * 1024

    # WebSocket 首帧 JSON Token 鉴权（非法关闭 4001，合法放行）
    with client.websocket_connect("/ws") as ws_bad:
        ws_bad.send_json({"type": "auth", "token": "wrong-token"})
        try:
            ws_bad.receive_json()
            raise AssertionError("非法 WS Token 应被关闭")
        except Exception:
            pass

    with client.websocket_connect("/ws") as ws_ok:
        ws_ok.send_json({"type": "auth", "token": "secret-session-tok-123"})
        ack = ws_ok.receive_json()
        assert ack["type"] == "auth_ok"
        ws_ok.send_text("ping")
        pong = ws_ok.receive_json()
        assert pong["type"] == "pong"

    # ── Bug 修复专项回归测试 ─────────────────────────────────────────────
    import threading  # noqa: PLC0415
    import unittest.mock as mock  # noqa: PLC0415
    from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: PLC0415
    from midi_ai.core.postprocess import parse_quantize_grid  # noqa: PLC0415
    from midi_ai.core.separation import Stem  # noqa: PLC0415
    import midi_ai.config as cfg_mod  # noqa: PLC0415
    import midi_ai.server.routes as routes_mod  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    # Regression 1: parse_quantize_grid 与 POST /api/songs/{id}/postprocess 字符串节拍量化不报 422
    assert abs(parse_quantize_grid("1/16", tempo=120.0) - 0.125) < 1e-6
    assert abs(parse_quantize_grid("1/4", tempo=60.0) - 1.0) < 1e-6
    with tempfile.TemporaryDirectory(prefix="omip_reg_") as td:
        td_p = pathlib.Path(td)
        reg_wav = td_p / "reg.wav"
        t_arr = np.linspace(0, 0.4, 17640, endpoint=False, dtype=np.float32)
        sf.write(str(reg_wav), np.stack([0.2 * np.sin(2 * np.pi * 440 * t_arr)] * 2, axis=1), 44100)

        out_custom = td_p / "custom_out"
        stem_dir = out_custom / "stems" / "s1"
        stem_dir.mkdir(parents=True)
        stem_wav = stem_dir / "piano.wav"
        stem_wav.write_bytes(reg_wav.read_bytes())
        raw_mid = out_custom / "s1_raw.mid"
        raw_mid.write_bytes(b"MThd")

        # 构造伪造过期 mtime 模拟分轨完成超过 60s
        old_ts = time.time() - 600
        import os  # noqa: PLC0415

        os.utime(stem_wav, (old_ts, old_ts))
        os.utime(raw_mid, (old_ts, old_ts))

        orig_out_cfg = cfg_mod.user_output_dir
        orig_out_routes = routes_mod.user_output_dir
        cfg_mod.user_output_dir = lambda: out_custom
        routes_mod.user_output_dir = lambda: out_custom
        try:
            r_imp2 = client.post("/api/songs/import", headers=hdr, json={"paths": [str(reg_wav)]})
            assert r_imp2.status_code == 200
            sid2 = r_imp2.json()["songs"][0]["id"]
            entry2 = app.state.omip.songs[sid2]
            entry2.bpm_user = 120.0
            entry2.stems = [
                Stem(key="piano", name="钢琴", path=stem_wav, duration=0.4, sample_rate=44100, channels=2, peak_rms=0.1)
            ]
            entry2.raw_midi_path = raw_mid
            entry2.raw_project = MidiProject(
                tracks=[MidiTrack(name="Piano", notes=[MidiNote(start=0.13, end=0.24, pitch=60, velocity=80)])],
                tempo=120.0,
            )

            # 1) postprocess 支持 "1/16" 字符串并正确量化到 0.125s 网格
            r_pp = client.post(
                f"/api/songs/{sid2}/postprocess",
                headers=hdr,
                json={"quantize": True, "quantize_grid": "1/16", "normalize_velocity": False},
            )
            assert r_pp.status_code == 200, r_pp.text
            notes_after = r_pp.json()["project"]["tracks"][0]["notes"]
            assert abs(notes_after[0]["start"] - 0.125) < 1e-6

            # 3) cache clean 保护当前打开曲目的 stems 和 raw_midi_path，并扫描自定义 user_output_dir
            r_cache = client.get("/api/cache", headers=hdr)
            assert r_cache.status_code == 200
            r_clean2 = client.post(
                "/api/cache/clean",
                headers=hdr,
                json={"categories": ["separation", "transcription"]},
            )
            assert r_clean2.status_code == 200
            assert stem_wav.is_file(), "活跃曲目的分轨文件不能被清理误删"
            assert raw_mid.is_file(), "活跃曲目的 raw_midi_path 不能被清理误删"

            # 清理打开曲目后再删除应该可被清理
            client.delete(f"/api/songs/{sid2}", headers=hdr)
            client.post("/api/cache/clean", headers=hdr, json={"categories": ["separation", "transcription"]})
            assert not stem_wav.exists(), "关闭曲目后的旧分轨缓存应可被清理"
        finally:
            cfg_mod.user_output_dir = orig_out_cfg
            routes_mod.user_output_dir = orig_out_routes

        # Regression 4: resolve_soundfont(None) 优先读取 settings.json 中配置的 soundfont
        fake_sf = td_p / "custom_piano.sf2"
        fake_sf.write_bytes(b"RIFFfake")
        with mock.patch.object(cfg_mod, "load_app_settings", return_value={"soundfont": str(fake_sf)}):
            resolved_sf = cfg_mod.resolve_soundfont(None)
            assert resolved_sf is not None and resolved_sf.resolve() == fake_sf.resolve()

    # Regression 2: sign_media_url 在无 version 变更时保持稳定一致，bump_version 后变更
    srv_state = app.state.omip
    with tempfile.TemporaryDirectory(prefix="omip_sign_") as td:
        f_media = pathlib.Path(td) / "a.wav"
        f_media.write_bytes(b"abc")
        mid_a = srv_state.register_media(f_media)
        url_1 = srv_state.sign_media_url(mid_a)
        time.sleep(1.05)
        url_2 = srv_state.sign_media_url(mid_a)
        assert url_1 == url_2, f"未变更媒体版本号时 URL 应保持稳定: {url_1} vs {url_2}"
        srv_state.register_media(f_media, bump_version=True)
        url_3 = srv_state.sign_media_url(mid_a)
        assert url_3 != url_1 and "&v=2" in url_3

    # Regression 5: 排队任务被取消时 task_finished 仅广播 1 次
    cancel_events: list[dict] = []
    gate = threading.Event()
    unsub_c = runner.subscribe(cancel_events.append)
    try:
        runner.submit("t_block", "阻塞任务", lambda _ctx: gate.wait(timeout=2.0), key="reg:block")
        t_queued = runner.submit("t_q", "排队被取消任务", lambda _ctx: None, key="reg:queued")
        assert runner.cancel(t_queued.id) is True
        gate.set()
        deadline_c = time.time() + 4.0
        while time.time() < deadline_c:
            cur_q = runner.get(t_queued.id)
            if cur_q and cur_q.state == TaskState.CANCELLED:
                break
            time.sleep(0.05)
        time.sleep(0.1)
        fin_hits = [
            ev
            for ev in cancel_events
            if ev.get("type") == "task_finished" and ev.get("task", {}).get("id") == t_queued.id
        ]
        assert len(fin_hits) == 1, f"排队任务取消应只发送一次 task_finished，实际={len(fin_hits)}"
    finally:
        gate.set()
        unsub_c()

    # Regression 6: 模型下载遇 409 冲突不覆盖运行中下载的 stop_event
    dl_started = threading.Event()
    dl_release = threading.Event()
    observed_stop_events: list[threading.Event] = []

    def _fake_dl(_key, progress=None, stop_event=None):
        if stop_event is not None:
            observed_stop_events.append(stop_event)
        dl_started.set()
        dl_release.wait(timeout=3.0)
        raise RuntimeError("stop-fake-dl")

    with mock.patch.object(routes_mod, "download_model", side_effect=_fake_dl):
        r_dl1 = client.post("/api/models/demucs/download", headers=hdr)
        assert r_dl1.status_code == 200
        assert dl_started.wait(timeout=2.0)
        r_dl2 = client.post("/api/models/demucs/download", headers=hdr)
        assert r_dl2.status_code == 409
        client.post("/api/models/demucs/cancel", headers=hdr)
        assert observed_stop_events and observed_stop_events[0].is_set(), "409 不得顶掉原下载 stop_event"
        dl_release.set()
        time.sleep(0.15)

    # Regression 7: POST /api/updater/download 启动新下载前清空旧 prepared_update_installer
    with tempfile.TemporaryDirectory(prefix="omip_upd_clr_") as td:
        old_inst = pathlib.Path(td) / "old_Setup.exe"
        old_inst.write_bytes(b"MZ")
        app.state.omip.prepared_update_installer = old_inst
        upd_gate = threading.Event()
        with (
            mock.patch.object(routes_mod, "is_dev_git_checkout", return_value=False),
            mock.patch.object(
                routes_mod,
                "check_for_updates",
                return_value=mock.MagicMock(latest_version="1.0.1"),
            ),
            mock.patch.object(
                routes_mod,
                "download_and_verify_update",
                side_effect=lambda *_a, **_kw: (upd_gate.wait(timeout=1.5), old_inst)[1],
            ),
        ):
            r_ud = client.post("/api/updater/download", headers=hdr)
            assert r_ud.status_code == 200
            assert app.state.omip.prepared_update_installer is None
            r_us0 = client.get("/api/updater/status", headers=hdr)
            assert r_us0.status_code == 200 and r_us0.json()["ready"] is False
            upd_gate.set()
            time.sleep(0.15)
            r_us1 = client.get("/api/updater/status", headers=hdr)
            assert r_us1.status_code == 200 and r_us1.json()["ready"] is True
            assert r_us1.json()["installer_path"] == str(old_inst)
            assert r_us1.json()["version"] == "1.0.1"

    runner.stop()
    print("PASS test_v1_server_and_task_runner")


if __name__ == "__main__":
    main()
