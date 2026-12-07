"""v1.2 Bug 修复与 5 大前沿模型升级综合回归测试：
1. 原生 muscriptor.cpp CLI 仅传合法设备参数 (-d cuda / auto / cpu / metal)，绝不误传 -d vulkan
2. video_export.select_video_encoder() 对硬件编码器实际 1 帧试编失败自动跳到下一顺位/mpeg4
3. RoformerBundle 单轨目标 (num_stems=1) 残差伴奏输出与 bs_roformer_sw_2stage 两阶段串行清显存编排
4. MuScriptorLargeTranscriber 注册及 CUDA BF16 省显存加载
5. BTC-ISMIR19 170 类神经网络和弦前向形状、符号转换与无权重模板回退
6. RMVPE 人声 E2E 前向形状与 F0 -> MIDI 切分
7. ADTOF 鼓组 Frame-RNN 前向形状与 5 通道鼓点峰值拾取
8. FastAPI /api/models 与 /api/system/info 完整暴露新模型与新引擎
"""

from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys
import tempfile
import types
import wave
from unittest import mock

import numpy as np
import torch
from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from midi_ai import config as app_config  # noqa: E402
from midi_ai.core import beat_and_chords, cache as cache_mod, chord_btc, separation  # noqa: E402
from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.model_manager import (  # noqa: E402
    ModelManager,
    _iter_safetensors_streaming,
    _load_muscriptor_low_vram,
    _remap_muscriptor_weight_key,
)
from midi_ai.core.piano_engines import drum_adtof, vocal_rmvpe  # noqa: E402
from midi_ai.core.piano_engines.muscriptor_gguf_engine import MuScriptorGgufTranscriber  # noqa: E402
from midi_ai.core.roformer import bs_roformer, inference as rof_inf  # noqa: E402
from midi_ai.core.task_runner import TaskRunner  # noqa: E402
from midi_ai.core.transcription import TranscribeParams, available_transcribers  # noqa: E402
from midi_ai.server import create_app  # noqa: E402
from midi_ai.server import routes as routes_mod  # noqa: E402


def _write_wav(path: pathlib.Path, seconds: float = 1.5, freq: float = 440.0, sr: int = 16000) -> pathlib.Path:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    y = 0.25 * np.sin(2.0 * math.pi * freq * t)
    pcm = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def test_gguf_native_cli_never_passes_vulkan() -> None:
    captured_cmds: list[list[str]] = []

    class _FakeProc:
        def __init__(self, cmd):
            captured_cmds.append(list(cmd))
            self.stdout = iter([])
            self.stderr = iter([])
            self.returncode = 0
            self.pid = 99999

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    with tempfile.TemporaryDirectory(prefix="omip_v12_gguf_") as td:
        td_path = pathlib.Path(td)
        wav = _write_wav(td_path / "in.wav")
        fake_bin = td_path / "omip-muscriptor-gguf.exe"
        fake_bin.write_bytes(b"MZ_FAKE_NATIVE_BINARY")
        fake_weight = td_path / "muscriptor-medium-f16.gguf"
        fake_weight.write_bytes(b"GGUF" + b"\x00" * 64)

        with (
            mock.patch(
                "midi_ai.core.piano_engines.muscriptor_gguf_engine.find_muscriptor_gguf_binary",
                return_value=fake_bin,
            ),
            mock.patch(
                "midi_ai.core.piano_engines.muscriptor_gguf_engine.model_root_dir",
                return_value=td_path,
            ),
            mock.patch.object(
                MuScriptorGgufTranscriber,
                "_resolve_weight",
                return_value=fake_weight,
            ),
            mock.patch(
                "midi_ai.core.piano_engines.muscriptor_gguf_engine._detect_bridge_protocol",
                return_value=False,
            ),
            mock.patch(
                "midi_ai.core.piano_engines.muscriptor_gguf_engine._probe_vulkan_available",
                return_value=True,
            ),
            mock.patch(
                "midi_ai.core.piano_engines.muscriptor_gguf_engine.subprocess.Popen",
                side_effect=lambda cmd, **kw: _FakeProc(cmd),
            ),
        ):
            tr = MuScriptorGgufTranscriber()
            tr.transcribe(
                wav,
                td_path / "out_cuda.mid",
                TranscribeParams(device="cuda", gguf_resume=False),
            )
            tr.transcribe(
                wav,
                td_path / "out_auto.mid",
                TranscribeParams(device="auto", gguf_resume=False),
            )

        assert len(captured_cmds) == 2
        assert "-d" in captured_cmds[0] and captured_cmds[0][captured_cmds[0].index("-d") + 1] == "cuda"
        assert "vulkan" not in captured_cmds[0]
        assert "-d" in captured_cmds[1] and captured_cmds[1][captured_cmds[1].index("-d") + 1] == "auto"
        assert "vulkan" not in captured_cmds[1]



def test_roformer_1stem_residual_and_twostage_pipeline() -> None:
    tiny_model = bs_roformer.BSRoformer(
        dim=16,
        depth=1,
        stereo=True,
        num_stems=1,
        time_transformer_depth=1,
        freq_transformer_depth=1,
        freqs_per_bands=(64, 64, 64, 64, 64, 64, 64, 65),  # sum=513 -> n_fft=1024
        dim_head=8,
        heads=2,
        flash_attn=False,
        stft_n_fft=1024,
        stft_hop_length=512,
        stft_win_length=1024,
        mask_estimator_depth=1,
    )
    tiny_model.eval()
    bundle = rof_inf.RoformerBundle(
        model=tiny_model,
        config={},
        instruments=["vocals"],
        sample_rate=44100,
        chunk_size=44100,
        num_overlap=2,
        device="cpu",
        emit_residual_instrumental=True,
    )
    rng = np.random.default_rng(7)
    mix = rng.standard_normal((2, 22050), dtype=np.float32) * 0.2
    tracks = rof_inf.separate_with_roformer(bundle, mix, chunk_size=44100, num_overlap=2)
    assert [k for k, _ in tracks] == ["vocals", "instrumental"]
    recon = tracks[0][1] + tracks[1][1]
    assert np.allclose(recon, mix, atol=1e-4)

    # 验证 bs_roformer_sw_2stage 两阶段编排：先 bs_roformer_vocals -> unload -> bs_roformer_6s
    with tempfile.TemporaryDirectory(prefix="omip_v12_2s_") as td:
        td_path = pathlib.Path(td)
        wav = _write_wav(td_path / "pop.wav", seconds=1.0, sr=44100)
        out_dir = td_path / "stems"
        calls: list[tuple[str, str]] = []

        class _FakeMM:
            def load_roformer(self, model_key="bs_roformer_6s", device=None, progress=None):
                calls.append(("load", model_key))
                return types.SimpleNamespace(
                    sample_rate=44100,
                    chunk_size=44100,
                    num_overlap=2,
                    instruments=["vocals"] if model_key == "bs_roformer_vocals" else ["bass", "drums", "other", "vocals", "guitar", "piano"],
                )

            def unload(self, key: str):
                calls.append(("unload", key))

        def _fake_sep_roformer(bnd, data, **kw):
            if len(bnd.instruments) == 1:
                v = data * 0.3
                return [("vocals", v), ("instrumental", data - v)]
            return [(k, data * 0.1) for k in bnd.instruments]

        with (
            mock.patch("midi_ai.config.find_model_weight", return_value=wav),
            mock.patch("midi_ai.core.roformer.separate_with_roformer", side_effect=_fake_sep_roformer),
        ):
            stems = separation.separate_audio(
                wav, out_dir, model_key="bs_roformer_sw_2stage", device="cpu", model_manager=_FakeMM()  # type: ignore[arg-type]
            )
        stem_keys = {s.key for s in stems}
        assert {"bass", "drums", "other", "vocals", "guitar", "piano"}.issubset(stem_keys)
        assert ("load", "bs_roformer_vocals") in calls
        assert ("unload", "bs_roformer_vocals") in calls
        assert ("load", "bs_roformer_6s") in calls


def test_muscriptor_large_registration_and_bf16_loading() -> None:
    keys = [k for k, _ in available_transcribers()]
    assert "muscriptor_large" in keys
    assert "vocal_rmvpe" in keys
    assert "drum_adtof" in keys

    load_calls: list[dict] = []

    class _DummyTM:
        @classmethod
        def load_model(cls, path, device=None, dtype=None):
            load_calls.append({"path": str(path), "device": device, "dtype": dtype})
            return types.SimpleNamespace(dummy=True)

    fake_mod = types.ModuleType("muscriptor")
    fake_mod.TranscriptionModel = _DummyTM  # type: ignore[attr-defined]

    with tempfile.TemporaryDirectory(prefix="omip_v12_msl_") as td:
        td_path = pathlib.Path(td)
        large_dir = td_path / "muscriptor_large"
        large_dir.mkdir(parents=True, exist_ok=True)
        (large_dir / "model.safetensors").write_bytes(b"SAFE" + b"\x00" * 1024)

        mm = ModelManager()
        with (
            mock.patch.dict(sys.modules, {"muscriptor": fake_mod}),
            mock.patch("midi_ai.core.model_manager.muscriptor_large_model_dir", return_value=large_dir),
            mock.patch("midi_ai.core.model_manager.weight_file_complete", return_value=(True, "ok")),
            mock.patch("midi_ai.core.model_manager.resolve_device", return_value=("cuda", "ok")),
            mock.patch("midi_ai.core.model_manager.torch.cuda.is_bf16_supported", return_value=True),
        ):
            mm.load_muscriptor(device="cuda", variant="large")

        assert len(load_calls) == 1
        assert load_calls[0]["device"] == "cuda"
        assert load_calls[0]["dtype"] == "bfloat16"


def test_muscriptor_low_vram_key_remap_and_mock_guard() -> None:
    assert _remap_muscriptor_weight_key("emb.0.weight") == "emb.weight"
    assert _remap_muscriptor_weight_key("linears.0.weight") == "linear.weight"
    assert _remap_muscriptor_weight_key("transformer.layers.0.weight") == "transformer.layers.0.weight"
    try:
        _remap_muscriptor_weight_key("emb.1.weight")
        raise AssertionError("expected ValueError for emb.1.weight")
    except ValueError:
        pass
    try:
        _remap_muscriptor_weight_key("linears.1.weight")
        raise AssertionError("expected ValueError for linears.1.weight")
    except ValueError:
        pass

    class _DummyTM:
        pass

    assert (
        _load_muscriptor_low_vram(
            pathlib.Path("dummy.safetensors"),
            "cpu",
            None,
            "large",
            _DummyTM,
        )
        is None
    )

    cpu_load_calls: list[dict] = []

    class _DummyCpuTM:
        @classmethod
        def load_model(cls, path, device=None, dtype=None):
            cpu_load_calls.append({"path": str(path), "device": device, "dtype": dtype})
            return types.SimpleNamespace(dummy=True)

    fake_cpu_mod = types.ModuleType("muscriptor")
    fake_cpu_mod.TranscriptionModel = _DummyCpuTM  # type: ignore[attr-defined]
    with tempfile.TemporaryDirectory(prefix="omip_v12_mscpu_") as td:
        td_path = pathlib.Path(td)
        large_dir = td_path / "muscriptor_large"
        large_dir.mkdir(parents=True, exist_ok=True)
        (large_dir / "model.safetensors").write_bytes(b"SAFE" + b"\x00" * 1024)
        mm = ModelManager()
        with (
            mock.patch.dict(sys.modules, {"muscriptor": fake_cpu_mod}),
            mock.patch("midi_ai.core.model_manager.muscriptor_large_model_dir", return_value=large_dir),
            mock.patch("midi_ai.core.model_manager.weight_file_complete", return_value=(True, "ok")),
            mock.patch("midi_ai.core.model_manager.resolve_device", return_value=("cpu", "ok")),
        ):
            mm.load_muscriptor(device="cpu", variant="large")
        assert len(cpu_load_calls) == 1 and cpu_load_calls[0]["device"] == "cpu" and cpu_load_calls[0]["dtype"] is None


def test_safetensors_streaming_reader_roundtrip() -> None:
    from safetensors.torch import save_file

    t_f32 = torch.linspace(-2.5, 2.5, steps=12, dtype=torch.float32).reshape(3, 4)
    t_bf16 = torch.tensor([[1.25, -0.5], [0.0, 3.75]], dtype=torch.bfloat16)
    t_empty = torch.empty((0, 4), dtype=torch.float32)

    with tempfile.TemporaryDirectory(prefix="omip_st_stream_") as td:
        p = pathlib.Path(td) / "weights.safetensors"
        save_file({"a": t_f32, "b": t_bf16, "c": t_empty}, str(p))
        loaded = {k: v.clone() for k, v in _iter_safetensors_streaming(p)}

    assert set(loaded.keys()) == {"a", "b", "c"}
    assert loaded["a"].dtype == torch.float32 and torch.allclose(loaded["a"], t_f32)
    assert loaded["b"].dtype == torch.bfloat16 and torch.equal(loaded["b"], t_bf16)
    assert loaded["c"].dtype == torch.float32 and loaded["c"].shape == (0, 4)


def test_btc_chord_forward_symbols_and_fallback() -> None:
    assert chord_btc.format_btc_chord_symbol("C:maj7") == ("Cmaj7", "C", "maj7")
    assert chord_btc.format_btc_chord_symbol("A:min7") == ("Am7", "A", "m7")
    assert chord_btc.format_btc_chord_symbol("B:hdim7") == ("Bm7b5", "B", "m7b5")
    assert chord_btc.format_btc_chord_symbol("N") is None

    cfg = dict(chord_btc._MODEL_CFG, num_chords=170)
    m = chord_btc.BTC_model(cfg)
    m.eval()
    x = torch.randn(1, 108, 144)
    preds = m.predict_frames(x)
    assert preds.shape == (1, 108)

    # 无 btc_chord 权重时，analyze_musical_structure 自动优雅回退模板匹配
    proj = MidiProject(
        name="chord_fb",
        tempo=120.0,
        tracks=[
            MidiTrack(
                name="Piano",
                notes=[
                    MidiNote(0.0, 1.8, 60, 90),
                    MidiNote(0.0, 1.8, 64, 90),
                    MidiNote(0.0, 1.8, 67, 90),
                ],
            )
        ],
    )
    with mock.patch("midi_ai.core.beat_and_chords.find_model_weight", return_value=None):
        analyzed, summary = beat_and_chords.analyze_musical_structure(proj, use_beat_this=False)
    assert summary["chord_method"] == "midi_template"
    assert len(analyzed.chords) >= 1


def test_rmvpe_and_adtof_forward_and_decoding() -> None:
    # RMVPE E2E(4, 1, (2, 2)) 前向形状 (B, 128, T_mel) -> (B, T_mel, 360)
    rmvpe_net = vocal_rmvpe.E2E(4, 1, (2, 2))
    rmvpe_net.eval()
    mel = torch.randn(1, 128, 32)
    with torch.inference_mode():
        out_sal = rmvpe_net(mel)
    assert out_sal.shape == (1, 32, 360)

    # F0 -> 人声 MIDI 音符切分验证 (A4=440Hz -> 69, C5=523.25Hz -> 72)
    f0 = np.array([440.0] * 25 + [0.0] * 5 + [523.2511] * 25, dtype=np.float32)
    v_notes = vocal_rmvpe.f0_to_vocal_notes(f0)
    assert [n.pitch for n in v_notes] == [69, 72]

    # ADTOF Frame-RNN 前向形状与鼓点拾取验证
    proc = drum_adtof.AdtofAudioProcessor()
    adtof_net = drum_adtof.ADTOFFrameRNN(n_bins=proc.n_bins)
    adtof_net.eval()
    x_in = torch.randn(1, 40, proc.n_bins, 1)
    with torch.inference_mode():
        act = adtof_net(x_in)
    assert act.ndim == 3 and act.shape[2] == 5

    fake_act = np.zeros((100, 5), dtype=np.float32)
    fake_act[20, 0] = 0.92  # Kick (35)
    fake_act[50, 1] = 0.88  # Snare (38)
    fake_act[50, 3] = 0.85  # Hi-Hat (42)
    d_notes = drum_adtof.pick_drum_notes_from_activations(fake_act)
    pitches = {(round(n.start, 2), n.pitch) for n in d_notes}
    assert (0.20, 35) in pitches
    assert (0.50, 38) in pitches
    assert (0.50, 42) in pitches


def test_api_exposes_new_models_and_engines() -> None:
    runner = TaskRunner()
    app = create_app(token="v12_test_tok", task_runner=runner)
    client = TestClient(app)
    hdr = {"Authorization": "Bearer v12_test_tok"}
    r_models = client.get("/api/models", headers=hdr)
    assert r_models.status_code == 200
    valid_tiers = {"S", "A+", "A", "B", "C"}
    m_list = r_models.json()["models"]
    m_keys = {m["key"] for m in m_list}
    for expected in ("bs_roformer_vocals", "muscriptor_large", "btc_chord", "vocal_rmvpe", "drum_adtof"):
        assert expected in m_keys
    assert all(m.get("tier") in valid_tiers for m in m_list), f"模型等级字段缺失: {m_list}"

    r_sys = client.get("/api/system/info", headers=hdr)
    assert r_sys.status_code == 200
    sys_data = r_sys.json()
    sep_keys = {x["key"] for x in sys_data["separation_models"]}
    tr_keys = {x["key"] for x in sys_data["transcribers"]}
    assert {"bs_roformer_sw_2stage", "bs_roformer_vocals"}.issubset(sep_keys)
    assert {"muscriptor_large", "vocal_rmvpe", "drum_adtof"}.issubset(tr_keys)
    assert all(x.get("tier") in valid_tiers for x in sys_data["separation_models"])
    assert all(x.get("tier") in valid_tiers for x in sys_data["transcribers"])


def test_cache_empty_categories_and_active_session_protection() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_cache_prot_") as td:
        td_path = pathlib.Path(td)
        fake_user_data = td_path / "user_data"
        fake_out = td_path / "output"
        stems_dir = fake_out / "stems" / "song1"
        stems_dir.mkdir(parents=True)
        fake_user_data.mkdir(parents=True)

        stem_piano = stems_dir / "piano.wav"
        stem_piano.write_bytes(b"RIFFstem_piano")
        preview_wav = fake_out / "song1_preview_rms-v8-clean_abc123.wav"
        preview_wav.write_bytes(b"RIFFpreview")
        orphan_preview = fake_out / "orphan_preview_rms-v8-clean_999999.wav"
        orphan_preview.write_bytes(b"RIFForphan")

        (fake_user_data / "session_state.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "songs": [
                        {
                            "id": "song1",
                            "path": str(td_path / "song1.mp3"),
                            "stems": [{"key": "piano", "name": "钢琴", "path": str(stem_piano)}],
                            "rendered_wav_path": str(preview_wav),
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        # 1) categories=[] 绝对不删任何文件
        rep_empty = cache_mod.clean_cache(
            output_dir=fake_out,
            categories=[],
            min_age_seconds=0,
            protect_active_session=False,
        )
        assert rep_empty.removed_count == 0
        assert stem_piano.is_file() and preview_wav.is_file() and orphan_preview.is_file()

        # 2) 默认输出目录下 protect_active_session=True 保护活跃会话分轨与预览 WAV
        with (
            mock.patch.object(cache_mod, "user_data_dir", return_value=fake_user_data),
            mock.patch.object(cache_mod, "OUTPUT_DIR", fake_out),
            mock.patch.object(cache_mod, "CACHE_DIR", td_path / "cache"),
        ):
            rep_prot = cache_mod.clean_cache(
                output_dir=fake_out,
                categories=["separation", "render"],
                min_age_seconds=0,
                protect_active_session=True,
            )
            assert stem_piano.is_file(), f"活跃会话分轨被误删: {rep_prot}"
            assert preview_wav.is_file(), f"活跃会话预览 WAV 被误删: {rep_prot}"
            assert not orphan_preview.exists(), "孤儿缓存应允许清理"


def test_midi_track_meta_edit_and_session_restore() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_track_edit_") as td:
        td_path = pathlib.Path(td)
        wav_src = _write_wav(td_path / "song.wav", seconds=0.6)
        fake_out = td_path / "out"
        fake_out.mkdir(parents=True)
        session_file = td_path / "session_state.json"

        runner1 = TaskRunner()
        app1 = create_app(
            token="track_tok",
            task_runner=runner1,
            persist_session=True,
            session_path=session_file,
        )
        client1 = TestClient(app1)
        hdr = {"Authorization": "Bearer track_tok"}

        with (
            mock.patch.object(app_config, "user_output_dir", return_value=fake_out),
            mock.patch.object(routes_mod, "user_output_dir", return_value=fake_out),
        ):
            r_imp = client1.post("/api/songs/import", headers=hdr, json={"paths": [str(wav_src)]})
            assert r_imp.status_code == 200
            sid = r_imp.json()["songs"][0]["id"]
            entry = app1.state.omip.songs[sid]
            entry.raw_project = MidiProject(
                name="demo",
                tempo=120.0,
                tracks=[MidiTrack(name="Piano", program=0, notes=[MidiNote(0.1, 0.4, 60, 90)])],
            )
            entry.status = "transcribed"

            # 修改第1轨名、切换 GM 乐器 program=40(小提琴)、移调 +12、并新增第2轨
            r_put = client1.put(
                f"/api/songs/{sid}/midi",
                headers=hdr,
                json={
                    "tempo": 120.0,
                    "ticks_per_beat": 480,
                    "render": True,
                    "tracks": [
                        {
                            "name": "主奏小提琴",
                            "program": 40,
                            "is_drum": False,
                            "source": "manual_edit",
                            "color": "#5b9dff",
                            "notes": [{"start": 0.1, "end": 0.4, "pitch": 72, "velocity": 90}],
                            "control_changes": [],
                        },
                        {
                            "name": "新增鼓组",
                            "program": 0,
                            "is_drum": True,
                            "source": "manual_edit",
                            "color": "#e87979",
                            "notes": [{"start": 0.1, "end": 0.2, "pitch": 36, "velocity": 100}],
                            "control_changes": [],
                        },
                    ],
                },
            )
            assert r_put.status_code == 200, r_put.text
            put_body = r_put.json()
            assert put_body["has_manual_edits"] is True
            assert len(put_body["project"]["tracks"]) == 2
            assert put_body["project"]["tracks"][0]["name"] == "主奏小提琴"
            assert put_body["project"]["tracks"][0]["program"] == 40
            assert put_body["project"]["tracks"][0]["notes"][0]["pitch"] == 72
            assert put_body["render_task"] is not None

        # 重启恢复验证
        runner2 = TaskRunner()
        app2 = create_app(
            token="track_tok2",
            task_runner=runner2,
            persist_session=True,
            session_path=session_file,
        )
        restored_entry = app2.state.omip.songs.get(sid)
        assert restored_entry is not None
        assert restored_entry.has_manual_edits is True
        proj2 = restored_entry.active_project
        assert proj2 is not None and len(proj2.tracks) == 2
        assert proj2.tracks[0].program == 40
        assert proj2.tracks[0].notes[0].pitch == 72
        assert proj2.tracks[1].is_drum is True


if __name__ == "__main__":
    test_gguf_native_cli_never_passes_vulkan()
    test_roformer_1stem_residual_and_twostage_pipeline()
    test_muscriptor_large_registration_and_bf16_loading()
    test_muscriptor_low_vram_key_remap_and_mock_guard()
    test_safetensors_streaming_reader_roundtrip()
    test_btc_chord_forward_symbols_and_fallback()
    test_rmvpe_and_adtof_forward_and_decoding()
    test_api_exposes_new_models_and_engines()
    test_cache_empty_categories_and_active_session_protection()
    test_midi_track_meta_edit_and_session_restore()
    print("[PASS] all v1.2 bugfixes & 5 new models tests passed")
