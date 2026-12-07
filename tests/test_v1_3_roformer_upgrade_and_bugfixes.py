"""v1.3 分轨三大升级（HyperACE v2 / Resurrection / Mel-Band De-Reverb）与 3 项 Bug 修复回归测试。

严格隔离于 tempfile.TemporaryDirectory，不修改真实 D:\\midi\\output 或 .user_data。
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import tempfile
import time
import types
import wave
from unittest import mock

import numpy as np
import torch
from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from midi_ai import config as app_config  # noqa: E402
from midi_ai.core import cache as cache_mod  # noqa: E402
from midi_ai.core import hand_separation, separation  # noqa: E402
from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.roformer import (  # noqa: E402
    bs_roformer,
    inference as rof_inf,
    mel_band_roformer,
)
from midi_ai.core.task_runner import TaskRunner  # noqa: E402
from midi_ai.server import create_app  # noqa: E402


def _write_stereo_wav(
    path: pathlib.Path,
    seconds: float = 0.6,
    sr: int = 44100,
) -> pathlib.Path:
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float32) / sr
    left = 0.25 * np.sin(2.0 * math.pi * 440.0 * t)
    right = 0.20 * np.sin(2.0 * math.pi * 660.0 * t)
    stereo = np.stack([left, right], axis=1)
    pcm = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _wait_task_done(client: TestClient, hdr: dict[str, str], task_id: str, timeout: float = 8.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = client.get("/api/tasks", headers=hdr)
        assert res.status_code == 200
        for task in res.json().get("tasks", []):
            if task.get("id") == task_id and task.get("state") in ("done", "failed", "cancelled"):
                return task
        time.sleep(0.05)
    raise AssertionError(f"任务超时未完成：{task_id}")


def test_hyperace_v2_forward_auto_detect_and_v2_inst_residual() -> None:
    freqs_band = (64, 64, 64, 64, 64, 64, 64, 65)  # 8 bands, sum=513 -> n_fft=1024
    model = bs_roformer.BSRoformer(
        dim=16,
        depth=1,
        stereo=True,
        num_stems=1,
        time_transformer_depth=1,
        freq_transformer_depth=1,
        freqs_per_bands=freqs_band,
        dim_head=8,
        heads=2,
        flash_attn=False,
        stft_n_fft=1024,
        stft_hop_length=256,
        stft_win_length=1024,
        mask_estimator_depth=2,
        use_hyperace=True,
    )
    model.eval()
    x = torch.randn(1, 2, 22050)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 1, 2, 22050), f"HyperACE forward 形状异常: {y.shape}"

    if torch.cuda.is_available():
        cuda_m = bs_roformer.BSRoformer(
            dim=16,
            depth=1,
            stereo=True,
            num_stems=1,
            time_transformer_depth=1,
            freq_transformer_depth=1,
            freqs_per_bands=freqs_band,
            dim_head=8,
            heads=2,
            flash_attn=True,
            stft_n_fft=1024,
            stft_hop_length=256,
            stft_win_length=1024,
            mask_estimator_depth=2,
            use_hyperace=True,
        ).to("cuda").eval()
        amp_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dt):
            y_cu = cuda_m(torch.randn(1, 2, 22050, device="cuda"))
        assert y_cu.shape == (1, 1, 2, 22050)
        assert torch.isfinite(y_cu).all()
        del cuda_m, y_cu
        torch.cuda.empty_cache()

    sd = model.state_dict()
    assert any(".segm." in k for k in sd)

    with tempfile.TemporaryDirectory(prefix="omip_v13_hyper_") as td:
        td_path = pathlib.Path(td)
        ckpt_p = td_path / "hyperace.ckpt"
        yaml_p = td_path / "config.yaml"
        torch.save({"state_dict": sd}, ckpt_p)
        yaml_p.write_text(
            "\n".join([
                "audio:",
                "  chunk_size: 960000",
                "  n_fft: 1024",
                "  hop_length: 256",
                "  sample_rate: 44100",
                "model:",
                "  dim: 16",
                "  depth: 1",
                "  stereo: true",
                "  num_stems: 1",
                "  time_transformer_depth: 1",
                "  freq_transformer_depth: 1",
                "  freqs_per_bands: !!python/tuple [64, 64, 64, 64, 64, 64, 64, 65]",
                "  dim_head: 8",
                "  heads: 2",
                "  flash_attn: false",
                "  stft_n_fft: 1024",
                "  stft_hop_length: 256",
                "  stft_win_length: 1024",
                "  mask_estimator_depth: 2",
                "training:",
                "  instruments: ['vocals', 'instrument']",
                "  target_instrument: instrument",
                "inference:",
                "  num_overlap: 2",
            ]),
            encoding="utf-8",
        )
        bundle = rof_inf.load_roformer_bundle(ckpt_p, yaml_p, device="cpu", arch="auto")
        assert bundle.arch == "bs_roformer_hyperace"
        assert bundle.instruments == ["instrumental"]
        assert bundle.emit_residual_instrumental is True
        assert bundle.residual_instrument == "vocals"

        mix = np.random.default_rng(11).standard_normal((2, 22050), dtype=np.float32) * 0.2
        tracks = rof_inf.separate_with_roformer(bundle, mix, chunk_size=22050, num_overlap=2)
        assert [k for k, _ in tracks] == ["instrumental", "vocals"]
        assert np.allclose(tracks[0][1] + tracks[1][1], mix, atol=1e-4)


def test_resurrection_inst_1stem_normalization() -> None:
    freqs_band = (64, 64, 64, 64, 64, 64, 64, 65)
    model = bs_roformer.BSRoformer(
        dim=16,
        depth=1,
        stereo=True,
        num_stems=1,
        time_transformer_depth=1,
        freq_transformer_depth=1,
        freqs_per_bands=freqs_band,
        dim_head=8,
        heads=2,
        flash_attn=False,
        stft_n_fft=1024,
        stft_hop_length=256,
        stft_win_length=1024,
        mask_estimator_depth=2,
        use_hyperace=False,
    )
    with tempfile.TemporaryDirectory(prefix="omip_v13_resur_") as td:
        td_path = pathlib.Path(td)
        ckpt_p = td_path / "resurrection.ckpt"
        yaml_p = td_path / "resurrection.yaml"
        torch.save(model.state_dict(), ckpt_p)
        yaml_p.write_text(
            "\n".join([
                "audio:",
                "  chunk_size: 44100",
                "  sample_rate: 44100",
                "model:",
                "  dim: 16",
                "  depth: 1",
                "  stereo: true",
                "  num_stems: 1",
                "  time_transformer_depth: 1",
                "  freq_transformer_depth: 1",
                "  freqs_per_bands: !!python/tuple [64, 64, 64, 64, 64, 64, 64, 65]",
                "  dim_head: 8",
                "  heads: 2",
                "  flash_attn: false",
                "  stft_n_fft: 1024",
                "  stft_hop_length: 256",
                "  stft_win_length: 1024",
                "  mask_estimator_depth: 2",
                "training:",
                "  instruments: ['vocals', 'other']",
                "  target_instrument: other",
            ]),
            encoding="utf-8",
        )
        bundle = rof_inf.load_roformer_bundle(ckpt_p, yaml_p, device="cpu", arch="auto")
        assert bundle.arch == "bs_roformer"
        assert bundle.instruments == ["instrumental"]
        assert bundle.residual_instrument == "vocals"

        mix = np.random.default_rng(13).standard_normal((2, 22050), dtype=np.float32) * 0.2
        tracks = rof_inf.separate_with_roformer(bundle, mix, chunk_size=22050, num_overlap=2)
        assert [k for k, _ in tracks] == ["instrumental", "vocals"]
        assert np.allclose(tracks[0][1] + tracks[1][1], mix, atol=1e-4)


def test_mel_band_roformer_depth_alignment_and_dereverb_bundle() -> None:
    model = mel_band_roformer.MelBandRoformer(
        dim=16,
        depth=1,
        stereo=True,
        num_stems=1,
        time_transformer_depth=1,
        freq_transformer_depth=1,
        num_bands=12,
        dim_head=8,
        heads=2,
        flash_attn=False,
        sample_rate=44100,
        stft_n_fft=1024,
        stft_hop_length=256,
        stft_win_length=1024,
        mask_estimator_depth=2,
    )
    assert not hasattr(model, "final_norm")
    mlp_linears = [m for m in model.mask_estimators[0].to_freqs[0][0] if isinstance(m, torch.nn.Linear)]
    assert len(mlp_linears) == 3, f"MelBandRoformer depth=2 应含 3 层 Linear，实际={len(mlp_linears)}"

    x = torch.randn(1, 2, 22050)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 1, 2, 22050), f"MelBandRoformer 输出形状异常: {y.shape}"

    with tempfile.TemporaryDirectory(prefix="omip_v13_mel_") as td:
        td_path = pathlib.Path(td)
        ckpt_p = td_path / "dereverb.ckpt"
        yaml_p = td_path / "dereverb.yaml"
        torch.save({"state_dict": model.state_dict()}, ckpt_p)
        yaml_p.write_text(
            "\n".join([
                "audio:",
                "  chunk_size: 44100",
                "  sample_rate: 44100",
                "model:",
                "  dim: 16",
                "  depth: 1",
                "  stereo: true",
                "  num_stems: 1",
                "  time_transformer_depth: 1",
                "  freq_transformer_depth: 1",
                "  num_bands: 12",
                "  dim_head: 8",
                "  heads: 2",
                "  flash_attn: false",
                "  sample_rate: 44100",
                "  stft_n_fft: 1024",
                "  stft_hop_length: 256",
                "  stft_win_length: 1024",
                "  mask_estimator_depth: 2",
                "training:",
                "  instruments: ['noreverb', 'reverb']",
                "  target_instrument: noreverb",
            ]),
            encoding="utf-8",
        )
        bundle = rof_inf.load_roformer_bundle(ckpt_p, yaml_p, device="cpu", arch="auto")
        assert bundle.arch == "mel_band_roformer"
        assert bundle.instruments == ["noreverb"]
        assert bundle.residual_instrument == "reverb"

        mix = np.random.default_rng(17).standard_normal((2, 22050), dtype=np.float32) * 0.2
        tracks = rof_inf.separate_with_roformer(bundle, mix, chunk_size=22050, num_overlap=2)
        assert [k for k, _ in tracks] == ["noreverb", "reverb"]
        assert np.allclose(tracks[0][1] + tracks[1][1], mix, atol=1e-4)


def test_twostage_hyperace_resurrection_and_dereverb_serial_orchestration() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_v13_pipe_") as td:
        td_path = pathlib.Path(td)
        wav = _write_stereo_wav(td_path / "pop_reverb.wav", seconds=0.5, sr=44100)
        out_dir = td_path / "stems"
        dereverb_dir = td_path / "dereverb"
        calls: list[tuple[str, str]] = []

        class _FakeMM:
            def load_roformer(self, model_key="bs_roformer_6s", device=None, progress=None):
                calls.append(("load", model_key))
                if model_key == "dereverb_mel_band_roformer":
                    insts = ["noreverb"]
                elif model_key in ("bs_roformer_hyperace", "bs_roformer_resurrection"):
                    insts = ["instrumental"]
                elif model_key == "bs_roformer_vocals":
                    insts = ["vocals"]
                else:
                    insts = ["bass", "drums", "other", "vocals", "guitar", "piano"]
                return types.SimpleNamespace(
                    sample_rate=44100,
                    chunk_size=44100,
                    num_overlap=2,
                    instruments=insts,
                )

            def unload(self, key: str):
                calls.append(("unload", key))

        def _fake_sep_roformer(bnd, data, **kw):
            if bnd.instruments == ["noreverb"]:
                dry = data * 0.85
                return [("noreverb", dry), ("reverb", data - dry)]
            if bnd.instruments == ["instrumental"]:
                inst = data * 0.65
                return [("instrumental", inst), ("vocals", data - inst)]
            if bnd.instruments == ["vocals"]:
                v = data * 0.35
                return [("vocals", v), ("instrumental", data - v)]
            return [(k, data * 0.1) for k in bnd.instruments]

        fake_mm = _FakeMM()
        with (
            mock.patch("midi_ai.config.find_model_weight", return_value=wav),
            mock.patch("midi_ai.core.roformer.separate_with_roformer", side_effect=_fake_sep_roformer),
        ):
            stems = separation.separate_audio(
                wav,
                out_dir,
                model_key="bs_roformer_hyperace_2stage",
                device="cpu",
                model_manager=fake_mm,  # type: ignore[arg-type]
                dereverb=True,
                dereverb_dir=dereverb_dir,
            )
            assert {"bass", "drums", "other", "vocals", "guitar", "piano"}.issubset({s.key for s in stems})
            assert calls == [
                ("load", "dereverb_mel_band_roformer"),
                ("unload", "dereverb_mel_band_roformer"),
                ("load", "bs_roformer_hyperace"),
                ("unload", "bs_roformer_hyperace"),
                ("load", "bs_roformer_6s"),
                ("unload", "bs_roformer_6s"),
            ]

            # 第二次针对同源音频启用去混响应直接命中干声缓存，不再加载去混响模型
            calls.clear()
            separation.separate_audio(
                wav,
                out_dir / "run2",
                model_key="bs_roformer_resurrection_2stage",
                device="cpu",
                model_manager=fake_mm,  # type: ignore[arg-type]
                dereverb=True,
                dereverb_dir=dereverb_dir,
            )
            assert calls == [
                ("load", "bs_roformer_resurrection"),
                ("unload", "bs_roformer_resurrection"),
                ("load", "bs_roformer_6s"),
                ("unload", "bs_roformer_6s"),
            ]


def test_api_models_and_dereverb_endpoints() -> None:
    runner = TaskRunner()
    app = create_app(token="v13_test_tok", task_runner=runner)
    client = TestClient(app)
    hdr = {"Authorization": "Bearer v13_test_tok"}

    r_models = client.get("/api/models", headers=hdr)
    assert r_models.status_code == 200
    valid_tiers = {"S", "A+", "A", "B", "C"}
    m_list = r_models.json()["models"]
    m_keys = {m["key"] for m in m_list}
    for k in (
        "bs_roformer_hyperace",
        "bs_roformer_resurrection",
        "bs_roformer_revive2",
        "dereverb_mel_band_roformer",
    ):
        assert k in m_keys, f"/api/models 缺少 {k}"
    assert all(m.get("tier") in valid_tiers for m in m_list)

    r_sys = client.get("/api/system/info", headers=hdr)
    assert r_sys.status_code == 200
    sep_items = r_sys.json()["separation_models"]
    sep_keys = {x["key"] for x in sep_items}
    for k in (
        "bs_roformer_hyperace_2stage",
        "bs_roformer_resurrection_2stage",
        "bs_roformer_hyperace",
        "bs_roformer_resurrection",
        "bs_roformer_revive2",
    ):
        assert k in sep_keys, f"/api/system/info separation_models 缺少 {k}"
    assert all(x.get("tier") in valid_tiers for x in sep_items)

    with tempfile.TemporaryDirectory(prefix="omip_v13_api_") as td:
        td_path = pathlib.Path(td)
        wav = _write_stereo_wav(td_path / "demo.wav", seconds=0.4, sr=44100)
        dry_wav = _write_stereo_wav(td_path / "demo_dry.wav", seconds=0.4, sr=44100)
        out_root = td_path / "output"
        out_root.mkdir(parents=True, exist_ok=True)

        r_imp = client.post("/api/songs/import", headers=hdr, json={"paths": [str(wav)]})
        assert r_imp.status_code == 200
        song_id = r_imp.json()["songs"][0]["id"]

        seen_sep_dereverb: list[bool] = []
        seen_tr_audio: list[pathlib.Path] = []

        def _fake_sep(audio_p, out_d, model_key="bs_roformer_hyperace_2stage", dereverb=False, **kw):
            seen_sep_dereverb.append(bool(dereverb))
            pathlib.Path(out_d).mkdir(parents=True, exist_ok=True)
            sp = pathlib.Path(out_d) / "piano.wav"
            _write_stereo_wav(sp, seconds=0.2)
            return [separation.Stem("piano", "钢琴", sp, 0.2, 44100, 2, 0.1)]

        def _fake_dereverb(audio_p, out_d, **kw):
            return dry_wav

        class _DummyTranscriber:
            def transcribe(self, audio_path, out_mid, params, **kw):
                seen_tr_audio.append(pathlib.Path(audio_path))
                proj = MidiProject(
                    name="demo",
                    tempo=120.0,
                    tracks=[MidiTrack(name="Piano", notes=[MidiNote(0.1, 0.4, 60, 80)])],
                )
                proj.save(out_mid)
                return proj

        with (
            mock.patch("midi_ai.server.routes.user_output_dir", return_value=out_root),
            mock.patch("midi_ai.server.routes.separate_audio", side_effect=_fake_sep),
            mock.patch("midi_ai.server.routes.dereverb_audio", side_effect=_fake_dereverb),
            mock.patch("midi_ai.server.routes.get_transcriber", return_value=_DummyTranscriber()),
            mock.patch("midi_ai.server.routes.resolve_soundfont", return_value=None),
        ):
            r_sep = client.post(
                f"/api/songs/{song_id}/separate",
                headers=hdr,
                json={"model_key": "bs_roformer_hyperace_2stage", "dereverb": True},
            )
            assert r_sep.status_code == 200
            t_sep = _wait_task_done(client, hdr, r_sep.json()["task"]["id"])
            assert t_sep["state"] == "done", t_sep
            assert seen_sep_dereverb == [True]
            songs_list = client.get("/api/songs", headers=hdr).json()["songs"]
            song_info = next(s for s in songs_list if s["id"] == song_id)
            assert song_info["sep_dereverb"] is True

            # 原曲直转启用 dereverb=True 时，转写应直接吃去混响干声
            r_tr = client.post(
                f"/api/songs/{song_id}/transcribe",
                headers=hdr,
                json={"engine": "transkun", "source": "original", "dereverb": True},
            )
            assert r_tr.status_code == 200
            t_tr = _wait_task_done(client, hdr, r_tr.json()["task"]["id"])
            assert t_tr["state"] == "done", t_tr
            assert seen_tr_audio == [dry_wav]

            # 关闭 dereverb 时直接吃原始音频
            r_tr2 = client.post(
                f"/api/songs/{song_id}/transcribe",
                headers=hdr,
                json={"engine": "transkun", "source": "original", "dereverb": False},
            )
            assert r_tr2.status_code == 200
            t_tr2 = _wait_task_done(client, hdr, r_tr2.json()["task"]["id"])
            assert t_tr2["state"] == "done", t_tr2
            assert seen_tr_audio[-1] == wav


def test_bug1_unlabeled_hand_filter_matches_waterfall_middle_c() -> None:
    unlabeled = MidiProject(
        name="unlabeled",
        tracks=[
            MidiTrack(
                name="Acoustic Piano",
                notes=[
                    MidiNote(0.0, 0.5, 48, 80),  # C3 < 60 -> L
                    MidiNote(0.5, 1.0, 60, 80),  # C4 >= 60 -> R
                    MidiNote(1.0, 1.5, 72, 85),  # C5 >= 60 -> R
                ],
            )
        ],
    )
    right_only = hand_separation.filter_project_by_hand(unlabeled, "right")
    left_only = hand_separation.filter_project_by_hand(unlabeled, "left")
    both_proj = hand_separation.filter_project_by_hand(unlabeled, "both")
    assert [n.pitch for n in right_only.tracks[0].notes] == [60, 72]
    assert [n.pitch for n in left_only.tracks[0].notes] == [48]
    assert [n.pitch for n in both_proj.tracks[0].notes] == [48, 60, 72]

    # 已标记手别时仍严格以手别为准
    labeled = MidiProject(
        name="labeled",
        tracks=[
            MidiTrack(
                name="Acoustic Piano",
                notes=[
                    MidiNote(0.0, 0.5, 65, 80, hand="L"),
                    MidiNote(0.5, 1.0, 55, 80, hand="R"),
                ],
            )
        ],
    )
    assert [n.pitch for n in hand_separation.filter_project_by_hand(labeled, "left").tracks[0].notes] == [65]
    assert [n.pitch for n in hand_separation.filter_project_by_hand(labeled, "right").tracks[0].notes] == [55]


def test_cache_scans_and_protects_dereverb_wav() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_v13_cache_") as td:
        td_path = pathlib.Path(td)
        fake_user_data = td_path / "user_data"
        fake_out = td_path / "output"
        dr_dir = fake_out / "dereverb" / "songA"
        dr_dir.mkdir(parents=True)
        fake_user_data.mkdir(parents=True)

        kept_dry = dr_dir / "songA_keep_dry.wav"
        orphan_dry = dr_dir / "songA_orphan_dry.wav"
        kept_dry.write_bytes(b"RIFFkeep")
        orphan_dry.write_bytes(b"RIFFdrop")

        (fake_user_data / "session_state.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "songs": [
                        {
                            "id": "songA",
                            "path": str(td_path / "songA.mp3"),
                            "dereverb_wav_path": str(kept_dry),
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        scan = cache_mod.scan_cache(output_dir=fake_out)
        assert scan.category("dereverb").count == 2

        with (
            mock.patch.object(cache_mod, "user_data_dir", return_value=fake_user_data),
            mock.patch.object(cache_mod, "OUTPUT_DIR", fake_out),
        ):
            rep = cache_mod.clean_cache(
                output_dir=fake_out,
                categories=["dereverb"],
                min_age_seconds=0,
                protect_active_session=True,
            )
        assert kept_dry.exists(), "活跃会话引用的去混响 WAV 不应被清理"
        assert not orphan_dry.exists(), "孤儿去混响缓存 WAV 应被正常清理"
        assert rep.removed_count == 1


def test_default_separation_model_is_hyperace_2stage() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_v13_cfg_") as td:
        td_path = pathlib.Path(td)
        fake_settings = td_path / "settings.json"
        fake_settings.write_text("{}", encoding="utf-8")
        with mock.patch.object(app_config, "SETTINGS_PATH", fake_settings, create=True):
            with mock.patch.object(app_config, "load_app_settings", return_value={}):
                assert app_config.default_separation_model() == "bs_roformer_hyperace_2stage"
            with mock.patch.object(app_config, "load_app_settings", return_value={"separation_model": "demucs_6s"}):
                assert app_config.default_separation_model() == "bs_roformer_6s"


def test_musicxml_title_uses_song_name_and_system_info_short_label() -> None:
    from midi_ai.core.musicxml_export import build_musicxml

    proj = MidiProject(
        name="ce9aca4531_muscriptor_medium",
        tempo=120.0,
        tracks=[MidiTrack(name="Piano", notes=[MidiNote(0.1, 0.6, 60, 88)])],
    )
    xml_default, _ = build_musicxml(proj)
    assert "<work-title>ce9aca4531_muscriptor_medium</work-title>" in xml_default

    xml_named, _ = build_musicxml(proj, title="诀别书 - 邓垚")
    assert "<work-title>诀别书 - 邓垚</work-title>" in xml_named

    app = create_app(token="tok-v13-ux", persist_session=False)
    client = TestClient(app)
    hdr = {"Authorization": "Bearer tok-v13-ux"}

    r_sys = client.get("/api/system/info", headers=hdr)
    assert r_sys.status_code == 200
    sep_models = r_sys.json()["separation_models"]
    assert len(sep_models) >= 9
    for m in sep_models:
        assert isinstance(m.get("short_label"), str) and len(m["short_label"].strip()) > 0, m

    with tempfile.TemporaryDirectory(prefix="omip_v13_xml_") as td:
        td_path = pathlib.Path(td)
        mid_path = td_path / "ce9aca4531_muscriptor_medium.mid"
        proj.save(mid_path)

        r_imp = client.post("/api/songs/import", headers=hdr, json={"paths": [str(mid_path)]})
        assert r_imp.status_code == 200
        song_id = r_imp.json()["songs"][0]["id"]
        app.state.omip.songs[song_id].name = "诀别书 - 邓垚"

        r_xml = client.get(f"/api/songs/{song_id}/musicxml", headers=hdr)
        assert r_xml.status_code == 200
        assert "<work-title>诀别书 - 邓垚</work-title>" in r_xml.json()["xml"]


def main() -> None:
    tests = [
        test_hyperace_v2_forward_auto_detect_and_v2_inst_residual,
        test_resurrection_inst_1stem_normalization,
        test_mel_band_roformer_depth_alignment_and_dereverb_bundle,
        test_twostage_hyperace_resurrection_and_dereverb_serial_orchestration,
        test_api_models_and_dereverb_endpoints,
        test_bug1_unlabeled_hand_filter_matches_waterfall_middle_c,
        test_cache_scans_and_protects_dereverb_wav,
        test_default_separation_model_is_hyperace_2stage,
        test_musicxml_title_uses_song_name_and_system_info_short_label,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    print("PASS test_v1_3_roformer_upgrade_and_bugfixes", flush=True)


if __name__ == "__main__":
    main()
