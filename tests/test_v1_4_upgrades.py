"""v1.4 核心升级回归测试（纯 Python 无 Qt）：
1. 双手跟弹 3 槽（both / right / left）零重渲染缓存命中、revision 失效延迟清理、重启恢复与 cache.py 保护
2. Ensemble Pro v2 音区自适应容差 + 力度中位数校准 + 1:1 聚类，以及 Ensemble Ultra 四模型优先级与无踏板/无物理键长严格隔离
3. 61 键游戏适配（roblox_61 展示名「61 键游戏适配」与 game_61 别名向后兼容）
4. core/gpu.py 多厂商后端（CUDA / ROCm / Intel XPU / CPU）探测、FP32 autocast 禁用与 XPU STFT 异常自动回退 CPU
5. 5 语言设置（zh-CN / en / zh-TW / ja / ru）GET/PUT /api/settings 持久化与非法值兜底
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import tempfile
import types
import unittest.mock
import wave

from fastapi.testclient import TestClient
import mido
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from midi_ai import config  # noqa: E402
from midi_ai.core import cache as cache_mod  # noqa: E402
from midi_ai.core import gpu as gpu_mod  # noqa: E402
from midi_ai.core.midi_project import (  # noqa: E402
    MidiControlChange,
    MidiNote,
    MidiProject,
    MidiTrack,
)
from midi_ai.core.piano_engines import ensemble_pro as ens_mod  # noqa: E402
from midi_ai.core.playable_arrange import PLAYABLE_PRESETS, preset_params  # noqa: E402
from midi_ai.core.task_runner import TaskRunner, TaskState  # noqa: E402
from midi_ai.server import create_app  # noqa: E402
from midi_ai.server import routes as routes_mod  # noqa: E402


def _write_test_wav(path: pathlib.Path, seconds: float = 0.8, sr: int = 22050) -> pathlib.Path:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    y = 0.25 * np.sin(2.0 * math.pi * 440.0 * t)
    pcm = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _wait_task_done(runner: TaskRunner, task_id: str, timeout: float = 15.0) -> None:
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        t = runner.get(task_id)
        if t is not None and not t.is_active:
            if t.state != TaskState.DONE:
                raise AssertionError(f"任务失败 {task_id}: state={t.state}, err={t.error}")
            return
        time.sleep(0.03)
    raise AssertionError(f"任务超时未完成：{task_id}")


def test_hand_render_3slot_cache_and_invalidation() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_v14_3slot_") as td:
        td_p = pathlib.Path(td)
        out_dir = td_p / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        user_dir = td_p / "user_data"
        user_dir.mkdir(parents=True, exist_ok=True)
        sess_file = user_dir / "session_state.json"

        # 构造测试音频与带左右手标签的 MidiProject（避免 .mid 导入自动触发的后台渲染竞态）
        wav_path = td_p / "hands_demo.wav"
        _write_test_wav(wav_path, seconds=1.0)
        demo_proj = MidiProject(
            tracks=[
                MidiTrack(
                    name="Piano",
                    notes=[
                        MidiNote(0.1, 0.6, 48, 80, hand="L"),
                        MidiNote(0.2, 0.8, 72, 92, hand="R"),
                    ],
                )
            ],
            tempo=120.0,
        )

        sf_file = td_p / "mock.sf2"
        sf_file.write_bytes(b"RIFFmock-sf2-payload")

        render_calls: list[int] = []

        class _FakeMidiRenderer:
            def __init__(self, soundfont_path=None):
                self.soundfont_path = soundfont_path
                self.last_render_stats = {"notes": 2}

            def render_project(self, proj, out_wav, progress_cb=None, cancel_cb=None, force=True):
                render_calls.append(len(render_calls) + 1)
                _write_test_wav(pathlib.Path(out_wav), seconds=0.4)
                return out_wav

        orig_output_dir = routes_mod.user_output_dir
        orig_user_data_dir = cache_mod.user_data_dir
        orig_resolve_sf = routes_mod.resolve_soundfont
        orig_renderer = routes_mod.MidiRenderer
        try:
            routes_mod.user_output_dir = lambda: out_dir  # type: ignore[assignment]
            cache_mod.user_data_dir = lambda: user_dir  # type: ignore[assignment]
            routes_mod.resolve_soundfont = lambda _=None: sf_file  # type: ignore[assignment]
            routes_mod.MidiRenderer = _FakeMidiRenderer  # type: ignore[assignment,misc]

            runner = TaskRunner()
            app = create_app(
                token="tok-v14-3slot",
                task_runner=runner,
                persist_session=True,
                session_path=sess_file,
            )
            hdr = {"Authorization": "Bearer tok-v14-3slot"}
            client = TestClient(app)

            r_imp = client.post("/api/songs/import", headers=hdr, json={"paths": [str(wav_path)]})
            assert r_imp.status_code == 200, r_imp.text
            song_id = r_imp.json()["songs"][0]["id"]
            proc_mid = out_dir / f"{song_id}_proc.mid"
            demo_proj.save(proc_mid)
            with app.state.omip._lock:
                ent = app.state.omip.songs[song_id]
                ent.raw_project = demo_proj
                ent.processed_project = demo_proj
                ent.processed_midi_path = proc_mid
                ent.status = "transcribed"

            # 首次渲染 both / right / left -> 各触发 1 次（共 3 次）
            for idx, hm in enumerate(("both", "right", "left"), start=1):
                r_ren = client.post(
                    f"/api/songs/{song_id}/render",
                    headers=hdr,
                    json={"hand_mode": hm, "force": False},
                )
                assert r_ren.status_code == 200, r_ren.text
                data = r_ren.json()
                assert data["cached"] is False
                assert data["task"] is not None
                _wait_task_done(runner, data["task"]["id"])
                assert len(render_calls) == idx

            # 再切回 both 与 right -> 直接 cached: True，不调用渲染器
            for hm in ("both", "right", "left", "both"):
                r_hit = client.post(
                    f"/api/songs/{song_id}/render",
                    headers=hdr,
                    json={"hand_mode": hm, "force": False},
                )
                assert r_hit.status_code == 200, r_hit.text
                hit_data = r_hit.json()
                assert hit_data["cached"] is True, f"期望 {hm} 命中缓存：{hit_data}"
                assert hit_data["task"] is None
                assert hit_data["media_url"]
                assert client.get(hit_data["media_url"]).status_code == 200
            assert len(render_calls) == 3

            # 记录当前 right/both 预览 URL，验证 PUT /midi 修改音符后延迟清理保护
            entry = app.state.omip.songs[song_id]
            old_both_url = app.state.omip.sign_media_url(entry.rendered_media_by_mode["both"])
            old_right_wav = entry.rendered_wav_by_mode["right"]
            old_left_wav = entry.rendered_wav_by_mode["left"]

            # cache.py 的 _active_session_protected_paths 应保护全部 3 个槽位 WAV
            protected = {p.resolve() for p in cache_mod._active_session_protected_paths()}
            assert old_right_wav.resolve() in protected
            assert old_left_wav.resolve() in protected

            # 重启恢复验证：新建 app 读取 session_state.json，3 个槽位均可直接命中缓存
            runner_re = TaskRunner()
            app_re = create_app(
                token="tok-v14-re",
                task_runner=runner_re,
                persist_session=True,
                session_path=sess_file,
            )
            client_re = TestClient(app_re)
            hdr_re = {"Authorization": "Bearer tok-v14-re"}
            re_entry = app_re.state.omip.songs[song_id]
            assert set(re_entry.rendered_wav_by_mode.keys()) == {"both", "right", "left"}
            assert re_entry.hand_render_mode == "both"
            # 即使磁盘会话残留 hand_render_mode="right"，重启恢复也应自动复位为 "both" 防丢左手
            sess_raw = json.loads(sess_file.read_text(encoding="utf-8"))
            sess_raw["songs"][0]["hand_render_mode"] = "right"
            sess_file.write_text(json.dumps(sess_raw, ensure_ascii=False), encoding="utf-8")
            runner_re2 = TaskRunner()
            app_re2 = create_app(
                token="tok-v14-re2",
                task_runner=runner_re2,
                persist_session=True,
                session_path=sess_file,
            )
            assert app_re2.state.omip.songs[song_id].hand_render_mode == "both"
            runner_re2.stop()
            r_re_hit = client_re.post(
                f"/api/songs/{song_id}/render",
                headers=hdr_re,
                json={"hand_mode": "right", "force": False},
            )
            assert r_re_hit.status_code == 200
            assert r_re_hit.json()["cached"] is True
            assert len(render_calls) == 3

            # 修改音符（render=False）触发 midi_revision 递增与 defer_unlink
            r_put = client_re.put(
                f"/api/songs/{song_id}/midi",
                headers=hdr_re,
                json={
                    "tempo": 124.0,
                    "tracks": [
                        {
                            "name": "Piano",
                            "notes": [
                                {"start": 0.1, "end": 0.7, "pitch": 60, "velocity": 96, "hand": "R"}
                            ],
                            "control_changes": [],
                        }
                    ],
                    "render": False,
                },
            )
            assert r_put.status_code == 200, r_put.text
            assert re_entry.midi_revision == 1
            assert len(re_entry._pending_stale_wavs) >= 3
            # 延迟删除保护：刚刚修音完（尚未发起新渲染）旧链接仍可读，不会瞬时 404
            assert client.get(old_both_url).status_code == 200

            # 此时再请求 both 渲染，必须 misses (cached: False) 并重新渲染
            r_after = client_re.post(
                f"/api/songs/{song_id}/render",
                headers=hdr_re,
                json={"hand_mode": "both", "force": False},
            )
            assert r_after.status_code == 200
            assert r_after.json()["cached"] is False
            _wait_task_done(runner_re, r_after.json()["task"]["id"])
            assert len(render_calls) == 4
            # 新 render 完成后延迟待删旧 right/left 文件已被清理
            assert not old_right_wav.exists()
            assert not old_left_wav.exists()

            runner.stop()
            runner_re.stop()
        finally:
            routes_mod.user_output_dir = orig_output_dir
            cache_mod.user_data_dir = orig_user_data_dir
            routes_mod.resolve_soundfont = orig_resolve_sf
            routes_mod.MidiRenderer = orig_renderer


def test_ensemble_pro_v2_and_ultra_isolation() -> None:
    # 1) 音区自适应容差：低音 <45 为 60ms，中高音 >=45 为 45ms
    assert abs(ens_mod._onset_tolerance(40) - 0.060) < 1e-6
    assert abs(ens_mod._onset_tolerance(44) - 0.060) < 1e-6
    assert abs(ens_mod._onset_tolerance(45) - 0.045) < 1e-6
    assert abs(ens_mod._onset_tolerance(72) - 0.045) < 1e-6

    # 2) 中位数力度对齐：>=5 音符模型对齐中位数，<5 音符保持原值
    ref_notes = [MidiNote(i * 0.2, i * 0.2 + 0.15, 60, 80) for i in range(6)]
    quiet_notes = [MidiNote(i * 0.2, i * 0.2 + 0.15, 60, 40) for i in range(6)]
    tiny_notes = [MidiNote(0.0, 0.2, 60, 35), MidiNote(0.5, 0.7, 62, 37)]
    cal = ens_mod._calibrate_velocities_by_median(
        {"transkun": ref_notes, "aria_amt": quiet_notes, "tiny": tiny_notes},
        ref_key="transkun",
    )
    assert all(n.velocity > 50 for n in cal["aria_amt"])
    assert [n.velocity for n in cal["tiny"]] == [35, 37]

    # 3) 低音区 52ms 偏移在 Pro v2 中应配对共识，且同音高 70ms 连击 1:1 匹配不合并
    proj_tk = MidiProject(
        tracks=[
            MidiTrack(
                name="Piano",
                notes=[
                    MidiNote(0.500, 0.900, 36, 85),  # 低音 C2
                    MidiNote(1.000, 1.060, 64, 90),  # 密集同音第 1 击
                    MidiNote(1.070, 1.130, 64, 88),  # 密集同音第 2 击 (70ms 后)
                ],
                control_changes=[
                    MidiControlChange(0.45, 64, 127),
                    MidiControlChange(1.40, 64, 0),
                ],
            )
        ],
        tempo=120.0,
    )
    proj_bd = MidiProject(
        tracks=[
            MidiTrack(
                name="Piano",
                notes=[
                    MidiNote(0.552, 0.920, 36, 82),  # 低音偏移 52ms (<60ms 容差 -> 命中)
                    MidiNote(1.005, 1.055, 64, 86),
                    MidiNote(1.075, 1.125, 64, 85),
                ],
                control_changes=[
                    MidiControlChange(0.46, 64, 127),
                    MidiControlChange(1.42, 64, 0),
                ],
            )
        ],
        tempo=120.0,
    )
    fused_pro = ens_mod.fuse_piano_projects(
        {"transkun": proj_tk, "bytedance_hr": proj_bd},
        audio_mono=None,
    )
    fused_notes = fused_pro.tracks[0].notes
    low_c2 = [n for n in fused_notes if n.pitch == 36]
    assert len(low_c2) == 1 and low_c2[0].votes == 2
    rep_e4 = [n for n in fused_notes if n.pitch == 64]
    assert len(rep_e4) == 2 and all(n.votes == 2 for n in rep_e4)

    # 4) Ensemble Ultra：MuScriptor 烤入踏板的超长 end 与空 CC64 绝不能污染物理音长和 CC64 投票分母
    proj_ms_long = MidiProject(
        tracks=[
            MidiTrack(
                name="Piano",
                notes=[
                    MidiNote(0.510, 8.500, 36, 95),  # 烤入踏板的 8 秒假长音
                    MidiNote(1.002, 2.800, 64, 92),
                    MidiNote(1.072, 2.800, 64, 90),
                ],
                control_changes=[],  # MuScriptor 不输出 CC64
            )
        ],
        tempo=120.0,
    )
    fused_ultra = ens_mod.fuse_piano_projects(
        {"transkun": proj_tk, "bytedance_hr": proj_bd, "muscriptor_large": proj_ms_long},
        audio_mono=None,
        source_name="ensemble_ultra",
        project_name="Ensemble Ultra",
    )
    u_notes = fused_ultra.tracks[0].notes
    u_c2 = [n for n in u_notes if n.pitch == 36][0]
    assert u_c2.votes == 3
    # 物理时长必须仍 ~0.41s（仅由 transkun + bytedance_hr 决定，绝不被 8.0s 拉长）
    assert u_c2.duration < 0.6, f"MuScriptor 污染了物理时长：{u_c2.duration}"
    # CC64 必须保留（分母剔除了 muscriptor_large，由 transkun + bytedance_hr 2/2 多数决保留）
    u_cc = [c for c in fused_ultra.tracks[0].control_changes if c.number == 64]
    assert any(c.value >= 64 for c in u_cc), "Ensemble Ultra 的 CC64 踏板分母不应被无 CC64 的 MuScriptor 稀释"

    # 5) select_ultra_muscriptor_member 优先级验证：large > medium > gguf_large > gguf_medium
    orig_find = ens_mod.find_model_weight
    import midi_ai.core.piano_engines.muscriptor_engine as ms_eng
    import midi_ai.core.piano_engines.muscriptor_gguf_engine as gguf_eng

    orig_ms_ok = ms_eng._is_muscriptor_package_installed
    orig_gguf_st = gguf_eng.get_muscriptor_gguf_status
    try:
        ms_eng._is_muscriptor_package_installed = lambda: True
        gguf_eng.get_muscriptor_gguf_status = lambda: {
            "binary_found": True,
            "variants": [
                {"variant": "large", "ready": True},
                {"variant": "medium", "ready": True},
            ],
        }
        ens_mod.find_model_weight = lambda k: pathlib.Path("x") if k in ("muscriptor_large", "muscriptor_medium") else None
        assert ens_mod.select_ultra_muscriptor_member() == "muscriptor_large"

        ens_mod.find_model_weight = lambda k: pathlib.Path("x") if k == "muscriptor_medium" else None
        assert ens_mod.select_ultra_muscriptor_member() == "muscriptor_medium"

        ms_eng._is_muscriptor_package_installed = lambda: False
        assert ens_mod.select_ultra_muscriptor_member() == "muscriptor_gguf_large"

        gguf_eng.get_muscriptor_gguf_status = lambda: {
            "binary_found": True,
            "variants": [{"variant": "medium", "ready": True}],
        }
        assert ens_mod.select_ultra_muscriptor_member() == "muscriptor_gguf_medium"
    finally:
        ens_mod.find_model_weight = orig_find
        ms_eng._is_muscriptor_package_installed = orig_ms_ok
        gguf_eng.get_muscriptor_gguf_status = orig_gguf_st

    # 6) 轨色防灰回归：Ensemble 输出轨色必须为 #5b9dff，且 load_project_with_meta 自动忽略历史 #8e8e98
    assert fused_pro.tracks[0].color == "#5b9dff"
    assert fused_ultra.tracks[0].color == "#5b9dff"
    with tempfile.TemporaryDirectory(prefix="omip_v14_grayfix_") as td:
        from midi_ai.server import session_store as ss_mod

        mid_p = pathlib.Path(td) / "legacy.mid"
        fused_pro.save(mid_p)
        meta_p = ss_mod._meta_sidecar_path(mid_p)
        meta_p.write_text('{"tracks":[[[3,1.0]]],"track_colors":["#8e8e98"]}', encoding="utf-8")
        reloaded = ss_mod.load_project_with_meta(mid_p)
        assert reloaded.tracks[0].color == "#5b9dff", f"历史灰轨色未清除：{reloaded.tracks[0].color}"

    # 7) 四模型 Ensemble Ultra 拦截弱 1/4 单票杂音，保留 4/4 共识真音
    sr_u = 16000
    t_u = np.linspace(0.0, 1.5, int(sr_u * 1.5), endpoint=False, dtype=np.float32)
    wave_u = (np.exp(-4.0 * np.maximum(0.0, t_u - 0.3)) * (t_u >= 0.3) * 0.45 * np.sin(2 * np.pi * 440.0 * t_u)).astype(np.float32)
    true_a4 = MidiNote(0.30, 0.75, 69, 88)
    ghost_ms = MidiNote(1.10, 1.35, 81, 30)  # 静音尾段弱 1/4 单票杂音
    u4 = ens_mod.fuse_piano_projects(
        {
            "transkun": MidiProject(tracks=[MidiTrack(name="P", notes=[true_a4])]),
            "aria_amt": MidiProject(tracks=[MidiTrack(name="P", notes=[true_a4])]),
            "bytedance_hr": MidiProject(tracks=[MidiTrack(name="P", notes=[true_a4])]),
            "muscriptor_large": MidiProject(tracks=[MidiTrack(name="P", notes=[true_a4, ghost_ms])]),
        },
        audio_mono=wave_u,
        sample_rate=sr_u,
        source_name="ensemble_ultra",
        project_name="Ensemble Ultra",
    )
    assert [n.pitch for n in u4.tracks[0].notes] == [69]
    assert u4.tracks[0].color == "#5b9dff"


def test_playable_61_key_rename_and_alias() -> None:
    spec = PLAYABLE_PRESETS["roblox_61"]
    assert spec["label"] == "61 键游戏适配"
    assert "Roblox" not in spec["label"]
    p_old = preset_params("roblox_61")
    p_new = preset_params("game_61")
    assert p_old == p_new
    assert p_new.min_pitch == 36 and p_new.max_pitch == 96
    assert p_new.preserve_pedal is False


def _make_fake_torch(mode: str, *, fail_stft_msg: str | None = None):
    fake = types.ModuleType("torch")

    class _CudaOOM(RuntimeError):
        pass

    class _XpuOOM(RuntimeError):
        pass

    class _Version:
        hip = "7.2.1" if mode == "rocm" else None

    fake.version = _Version()  # type: ignore[attr-defined]

    class _Tensor:
        def __init__(self, shape=(64, 64)):
            self.shape = shape

        def __matmul__(self, other):
            return _Tensor(self.shape)

        def abs(self):
            return self

        def sum(self):
            return self

        def item(self):
            return 1.0

    fake.randn = lambda *shape, **kw: _Tensor(shape)  # type: ignore[attr-defined]
    fake.hann_window = lambda n, **kw: _Tensor((n,))  # type: ignore[attr-defined]

    fft_mod = types.SimpleNamespace(rfft=lambda x: _Tensor((len(x.shape),)))
    fake.fft = fft_mod  # type: ignore[attr-defined]

    def _fake_stft(wav, **kw):
        if fail_stft_msg:
            raise RuntimeError(fail_stft_msg)
        return _Tensor((129, 9))

    fake.stft = _fake_stft  # type: ignore[attr-defined]
    fake.istft = lambda st, **kw: _Tensor((512,))  # type: ignore[attr-defined]

    fake.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        OutOfMemoryError=_CudaOOM,
        is_available=lambda: mode in ("cuda", "rocm"),
        is_bf16_supported=lambda: mode in ("cuda", "rocm"),
        synchronize=lambda: None,
        empty_cache=lambda: None,
        reset_peak_memory_stats=lambda *a, **k: None,
        device_count=lambda: 1 if mode in ("cuda", "rocm") else 0,
        get_device_name=lambda idx=0: "AMD Radeon RX 7900 XTX" if mode == "rocm" else "NVIDIA RTX 5070",
        get_device_properties=lambda idx=0: types.SimpleNamespace(
            total_memory=16 * 1024**3, name="MockGPU"
        ),
        mem_get_info=lambda idx=0: (14 * 1024**3, 16 * 1024**3),
        memory_allocated=lambda idx=0: 0,
        memory_reserved=lambda idx=0: 0,
    )
    fake.xpu = types.SimpleNamespace(  # type: ignore[attr-defined]
        OutOfMemoryError=_XpuOOM,
        is_available=lambda: mode == "xpu",
        is_bf16_supported=lambda: mode == "xpu",
        synchronize=lambda: None,
        empty_cache=lambda: None,
        reset_peak_memory_stats=lambda *a, **k: None,
        device_count=lambda: 1 if mode == "xpu" else 0,
        get_device_name=lambda idx=0: "Intel Arc B580 Graphics",
        get_device_properties=lambda idx=0: types.SimpleNamespace(
            total_memory=12 * 1024**3, name="Intel Arc B580 Graphics"
        ),
        mem_get_info=lambda idx=0: (10 * 1024**3, 12 * 1024**3),
        memory_allocated=lambda idx=0: 0,
        memory_reserved=lambda idx=0: 0,
    )
    autocast_calls: list[tuple[str, bool]] = []

    class _FakeAutocast:
        def __init__(self, device_type="cpu", dtype=None, enabled=True):
            autocast_calls.append((device_type, bool(enabled)))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake.amp = types.SimpleNamespace(autocast=_FakeAutocast)  # type: ignore[attr-defined]
    fake._autocast_calls = autocast_calls  # type: ignore[attr-defined]
    return fake


def test_gpu_multi_backend_and_fallback() -> None:
    try:
        for mode, expected_backend, expected_dev in (
            ("cuda", "cuda", "cuda"),
            ("rocm", "rocm", "cuda"),
            ("xpu", "xpu", "xpu"),
            ("cpu", "cpu", "cpu"),
        ):
            gpu_mod.reset_cuda_probe_cache()
            fake_torch = _make_fake_torch(mode)
            with unittest.mock.patch.object(gpu_mod, "_torch", return_value=fake_torch):
                assert gpu_mod.detect_gpu_backend() == expected_backend
                assert gpu_mod.best_device_str() == expected_dev
                if expected_dev != "cpu":
                    assert gpu_mod.is_gpu_device(expected_dev) is True
                    with gpu_mod.gpu_autocast_disabled(expected_dev):
                        pass
                    assert fake_torch._autocast_calls[-1] == (expected_dev, False)

        # XPU 下 stft 抛出 oneMKL / SYCL 异常时必须捕获并自动回退 cpu
        gpu_mod.reset_cuda_probe_cache()
        broken_xpu = _make_fake_torch("xpu", fail_stft_msg="Native API failed. SYCL oneMKL FFT error")
        with unittest.mock.patch.object(gpu_mod, "_torch", return_value=broken_xpu):
            ok, reason = gpu_mod.probe_gpu_usable(force=True)
            assert ok is False and "Intel XPU" in reason
            dev, note = gpu_mod.resolve_device("auto")
            assert dev == "cpu" and note

        # OOM 错误识别验证（含 HIP / SYCL 关键字区分）
        assert gpu_mod.is_oom_error(RuntimeError("HIP out of memory")) is True
        assert gpu_mod.is_oom_error(RuntimeError("SYCL out of resources: out of memory")) is True
        assert gpu_mod.is_oom_error(RuntimeError("generic SYCL driver version mismatch")) is False
    finally:
        gpu_mod.reset_cuda_probe_cache()


def test_settings_5_language_persistence() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_v14_lang_") as td:
        tmp_settings = pathlib.Path(td) / "settings.json"
        orig_settings_path = config.SETTINGS_PATH
        try:
            config.SETTINGS_PATH = tmp_settings
            with config._CACHE_LOCK:
                config._SETTINGS_CACHE = None

            runner = TaskRunner()
            app = create_app(token="tok-v14-lang", task_runner=runner, persist_session=False)
            hdr = {"Authorization": "Bearer tok-v14-lang"}
            client = TestClient(app)

            for lang in ("zh-CN", "en", "zh-TW", "ja", "ru"):
                r_put = client.put("/api/settings", headers=hdr, json={"language": lang})
                assert r_put.status_code == 200, r_put.text
                assert r_put.json()["language"] == lang
                r_get = client.get("/api/settings", headers=hdr)
                assert r_get.status_code == 200
                assert r_get.json()["language"] == lang

            # 非法语言回退 zh-CN
            r_bad = client.put("/api/settings", headers=hdr, json={"language": "xx-INVALID"})
            assert r_bad.status_code == 200
            assert r_bad.json()["language"] == "zh-CN"

            runner.stop()
        finally:
            config.SETTINGS_PATH = orig_settings_path
            with config._CACHE_LOCK:
                config._SETTINGS_CACHE = None


def main() -> int:
    test_hand_render_3slot_cache_and_invalidation()
    print("[PASS] v1.4 双手跟弹 3 槽缓存 + revision 失效延迟保护 + 重启恢复")
    test_ensemble_pro_v2_and_ultra_isolation()
    print("[PASS] v1.4 Ensemble Pro v2 音区容差/力度对齐 + Ultra 四模型防糊隔离")
    test_playable_61_key_rename_and_alias()
    print("[PASS] v1.4 61 键游戏适配命名与 game_61 别名兼容")
    test_gpu_multi_backend_and_fallback()
    print("[PASS] v1.4 GPU 多后端 (CUDA/ROCm/XPU/CPU) Mock 探测与 STFT 异常自动回退")
    test_settings_5_language_persistence()
    print("[PASS] v1.4 五语言设置持久化与非法值兜底")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
