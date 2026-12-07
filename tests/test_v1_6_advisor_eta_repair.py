#!/usr/bin/env python
"""v1.6 AI 智能推荐、耗时预估自动校准、低显存安全保护与雷达降噪聚团专项测试。"""

from __future__ import annotations

import base64
import inspect
import pathlib
import re
import sys
import tempfile
import wave

import numpy as np
from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from midi_ai.core import audio_advisor, eta_estimator, pitch_radar, separation  # noqa: E402
from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.task_runner import TaskRunner  # noqa: E402
from midi_ai.server import create_app  # noqa: E402


def _write_pcm_wav(path: pathlib.Path, samples: np.ndarray, sr: int = 22050) -> None:
    arr = np.clip(samples, -1.0, 1.0)
    pcm = (arr * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_audio_advisor_scenes_cache_and_hardware_plans() -> None:
    sr = 22050
    t = np.linspace(0.0, 6.0, sr * 6, endpoint=False, dtype=np.float32)

    with tempfile.TemporaryDirectory(prefix="omip_v16_adv_") as td:
        td_p = pathlib.Path(td)

        # 1) 纯钢琴独奏样音：纯净中频基频+二次泛音包络衰减，无鼓无大厅底噪
        solo = np.zeros_like(t)
        for beat in np.arange(0.0, 5.6, 0.7):
            env = np.exp(-3.5 * np.maximum(0.0, t - beat)) * (t >= beat)
            solo += env * (0.45 * np.sin(2 * np.pi * 440.0 * t) + 0.18 * np.sin(2 * np.pi * 880.0 * t))
        solo_wav = td_p / "solo_piano.wav"
        _write_pcm_wav(solo_wav, solo, sr)

        d1 = audio_advisor.diagnose_audio_for_recommendation(solo_wav, use_cache=True)
        assert audio_advisor.ADVISOR_SCHEMA_VERSION >= 5
        assert d1["scene"] == "solo_piano", f"纯钢琴样音被误判为 {d1}"
        d1_cached = audio_advisor.diagnose_audio_for_recommendation(solo_wav, use_cache=True)
        assert d1_cached == d1

        # 1b) 含持续低音贝斯 + 铺底弦乐的钢琴混音（模拟《诀别书》类带伴奏曲目）：必须走分轨，不得判 solo_piano
        rng_adv = np.random.default_rng(7)
        bg_mix = solo + 0.28 * np.sin(2 * np.pi * 62.0 * t) + 0.16 * np.sin(2 * np.pi * 220.0 * t)
        bg_mix += rng_adv.normal(0.0, 0.025, size=t.size).astype(np.float32)
        bg_wav = td_p / "accompaniment_mix.wav"
        _write_pcm_wav(bg_wav, bg_mix, sr)
        d_bg = audio_advisor.diagnose_audio_for_recommendation(bg_wav, use_cache=False)
        assert d_bg["scene"] != "solo_piano", f"带伴奏样音不应跳过分轨直转：{d_bg}"

        # 2) 大混响现场样音：高连续电平底噪拖尾 + 低瞬态脉冲
        reverb = (
            0.38 * np.sin(2 * np.pi * 392.0 * t)
            + 0.34 * np.sin(2 * np.pi * 523.25 * t)
            + 0.25 * np.sin(2 * np.pi * 784.0 * t)
        ).astype(np.float32)
        reverb_wav = td_p / "live_reverb.wav"
        _write_pcm_wav(reverb_wav, reverb, sr)
        d_rev = audio_advisor.diagnose_audio_for_recommendation(reverb_wav, use_cache=False)
        assert d_rev["scene"] == "live_reverb", f"大混响样音预期 live_reverb，实际 {d_rev}"

        # 3) 打击乐混音样音：周期性强脉冲鼓点 + 超低频贝斯 + 主旋律
        mix = 0.22 * np.sin(2 * np.pi * 72.0 * t) + 0.25 * np.sin(2 * np.pi * 523.25 * t)
        rng = np.random.default_rng(42)
        for beat in np.arange(0.0, 5.9, 0.25):
            idx0 = int(beat * sr)
            ln = int(0.045 * sr)
            if idx0 + ln < mix.size:
                burst = rng.normal(0.0, 0.85, size=ln).astype(np.float32) * np.linspace(1.0, 0.05, ln, dtype=np.float32)
                mix[idx0 : idx0 + ln] += burst
        mix_wav = td_p / "pop_mix.wav"
        _write_pcm_wav(mix_wav, mix, sr)
        d_mix = audio_advisor.diagnose_audio_for_recommendation(mix_wav, use_cache=False)
        assert d_mix["scene"] in ("pop_mix", "dense_vocal_mix"), f"混音样音判别异常：{d_mix}"

        # 4) 验证硬件档位差异化的双方案生成（cpu + vulkan vs 4g vs 8g cuda）
        plan_cpu_vk = audio_advisor.build_song_recommendation(
            d1,
            hardware_tier="cpu",
            gpu_backend="cpu",
            vulkan_available=True,
            ram_free_gib=12.0,
            ready_models={"transkun", "demucs", "muscriptor_gguf_medium"},
            gguf_ready_variants={"medium"},
            muscriptor_native_ready=False,
        )
        assert plan_cpu_vk["hardware_match"]["workflow_mode"] == "direct_orig"
        assert plan_cpu_vk["hardware_match"]["transcribe_engine"] == "muscriptor_gguf"
        assert plan_cpu_vk["best_quality"]["is_overloaded"] is True

        plan_4g = audio_advisor.build_song_recommendation(
            d_mix,
            hardware_tier="4g",
            gpu_backend="cuda",
            vulkan_available=False,
            ram_free_gib=10.0,
            ready_models={"demucs", "transkun"},
        )
        assert plan_4g["hardware_match"]["workflow_mode"] == "stem_first"
        assert plan_4g["hardware_match"]["sep_model"] == "demucs"
        assert plan_4g["best_quality"]["sep_model"].endswith("2stage")

        plan_8g = audio_advisor.build_song_recommendation(
            d_mix,
            hardware_tier="8g",
            gpu_backend="cuda",
            vulkan_available=True,
            ram_free_gib=16.0,
            ready_models={
                "bs_roformer_hyperace",
                "bs_roformer_6s",
                "transkun",
                "aria_amt",
                "bytedance_hr",
            },
        )
        assert plan_8g["hardware_match"]["sep_model"] == "bs_roformer_hyperace_2stage"
        assert plan_8g["hardware_match"]["is_overloaded"] is False


def test_eta_estimator_and_atomic_calibration() -> None:
    with tempfile.TemporaryDirectory(prefix="omip_v16_eta_") as td:
        cal_path = pathlib.Path(td) / "eta_cal.json"
        uncal = eta_estimator.estimate_duration_range(
            "transkun", 180.0, "cuda_8g", calibration={}
        )
        assert uncal["calibrated"] is False
        assert uncal["max_sec"] > uncal["min_sec"] >= 2

        r1 = eta_estimator.record_eta_sample("transkun", "cuda_8g", 18.0, 180.0, path=cal_path)
        assert r1 is not None and r1["count"] == 1
        assert abs(r1["rtf"] - 0.10) < 1e-4

        short_skip = eta_estimator.record_eta_sample("transkun", "cuda_8g", 4.0, 5.0, path=cal_path)
        assert short_skip is None, "短于 15 秒的局部重扒片段不得写入整曲校准样本"

        r2 = eta_estimator.record_eta_sample("transkun", "cuda_8g", 36.0, 180.0, path=cal_path)
        assert r2 is not None and r2["count"] == 2
        expected_ema = 0.10 * 0.65 + 0.20 * 0.35
        assert abs(r2["rtf"] - expected_ema) < 1e-3

        loaded = eta_estimator.load_eta_calibration(cal_path)
        cal = eta_estimator.estimate_duration_range(
            "transkun", 180.0, "cuda_8g", calibration=loaded
        )
        assert cal["calibrated"] is True
        assert eta_estimator.effective_bucket_for_model("transkun", "vulkan") == "cpu"
        assert eta_estimator.effective_bucket_for_model("muscriptor_gguf_medium", "vulkan") == "vulkan"


def test_pitch_radar_bass_suppression_and_hotspot_clusters() -> None:
    n_bins = 88
    n_frames = 200
    mat = np.zeros((n_bins, n_frames), dtype=np.uint8)
    covered_pitch = 36
    row_cov = covered_pitch - pitch_radar.SPEC_MIN_PITCH
    mat[row_cov + 1, 20:32] = 180

    c4_row = 60 - pitch_radar.SPEC_MIN_PITCH
    mat[c4_row, 80:95] = 230
    mat[c4_row + 19, 80:95] = 190

    d4_row = 62 - pitch_radar.SPEC_MIN_PITCH
    mat[d4_row, 130:142] = 225

    spec = {
        "version": 1,
        "min_pitch": pitch_radar.SPEC_MIN_PITCH,
        "max_pitch": pitch_radar.SPEC_MAX_PITCH,
        "n_bins": n_bins,
        "n_frames": n_frames,
        "time_step": 0.05,
        "duration": 10.0,
        "data_b64": base64.b64encode(mat.tobytes()).decode("ascii"),
    }
    proj = MidiProject(
        name="radar_test",
        tempo=120.0,
        tracks=[
            MidiTrack(
                name="Piano",
                notes=[MidiNote(start=1.0, end=1.6, pitch=36, velocity=90, votes=3, confidence=1.0)],
            )
        ],
    )
    rep = pitch_radar.analyze_pitch_radar(proj, spec)
    missed_pitches = {m["pitch"] for m in rep["missed_regions"]}
    assert 37 not in missed_pitches, "相邻低音共鸣误报未被过滤"
    assert 60 in missed_pitches, "真实中音强基频漏音应检出"
    assert 62 in missed_pitches, "第二处漏音应检出"

    clusters = rep["hotspot_clusters"]
    assert len(clusters) >= 2
    for cl in clusters:
        assert cl["end"] - cl["start"] >= 2.5 - 1e-3
        assert cl["end"] - cl["start"] <= 7.0 + 1e-3
    assert rep["summary"]["cluster_count"] == len(clusters)


def test_separation_low_vram_safe_and_server_endpoints() -> None:
    sig_sep = inspect.signature(separation.separate_audio)
    assert "low_vram_safe" in sig_sep.parameters
    sig_roformer = inspect.signature(separation.RoformerSeparator.separate)
    assert "low_vram_safe" in sig_roformer.parameters

    with tempfile.TemporaryDirectory(prefix="omip_v16_srv_") as td:
        td_p = pathlib.Path(td)
        sr = 22050
        t = np.linspace(0.0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
        wav_p = td_p / "sample.wav"
        _write_pcm_wav(wav_p, 0.4 * np.sin(2 * np.pi * 440.0 * t), sr)

        runner = TaskRunner()
        app = create_app(
            token="v16_tok",
            task_runner=runner,
            persist_session=False,
            session_path=td_p / "sess.json",
        )
        client = TestClient(app)
        headers = {"Authorization": "Bearer v16_tok"}

        r_sys = client.get("/api/system/info", headers=headers)
        assert r_sys.status_code == 200
        js = r_sys.json()
        assert "ram" in js and "free_gib" in js["ram"]
        assert "device_bucket" in js
        assert "eta_calibration" in js

        r_imp = client.post("/api/songs/import", headers=headers, json={"paths": [str(wav_p)]})
        assert r_imp.status_code == 200
        sid = r_imp.json()["songs"][0]["id"]

        r_rec = client.get(f"/api/songs/{sid}/recommend", headers=headers)
        assert r_rec.status_code == 200
        rec = r_rec.json()
        assert rec["is_midi_only"] is False
        assert rec["scene"] in ("solo_piano", "pop_mix", "dense_vocal_mix", "live_reverb")
        assert "hardware_match" in rec and "best_quality" in rec
        assert "eta" in rec["hardware_match"]
        runner.stop()


def test_frontend_v16_hygiene_and_replaced_card() -> None:
    drawer = (ROOT / "frontend" / "src" / "components" / "PostprocessDrawer.tsx").read_text(encoding="utf-8")
    assert "drawer.handsTitle" not in drawer
    assert "advisor.cardTitle" in drawer
    assert "advisor.btnHardwareMatch" in drawer
    assert "advisor.btnBestQuality" in drawer

    wf = (ROOT / "frontend" / "src" / "components" / "WaterfallCanvas.tsx").read_text(encoding="utf-8")
    assert "aiSplitFinger" not in wf
    sc = (ROOT / "frontend" / "src" / "components" / "SheetScoreView.tsx").read_text(encoding="utf-8")
    assert "score.refresh" not in sc

    roll = (ROOT / "frontend" / "src" / "components" / "PianoRollCanvas.tsx").read_text(encoding="utf-8")
    assert "autoPickRedZone" in roll
    assert "fixCurrent4s" in roll
    assert "repairMarks" in roll
    assert "repairMarkRollbackBtn" in roll

    for tsx in (ROOT / "frontend" / "src").rglob("*.tsx"):
        text = tsx.read_text(encoding="utf-8")
        assert "backdrop-blur" not in text, f"发现禁止的 backdrop-blur: {tsx}"
        assert not re.search(r"\bSkull\b", text), f"发现禁止的 Skull 图标: {tsx}"
        code_only = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("//"))
        assert not re.search(r"<select[\s>]", code_only), f"发现原生 <select>: {tsx}"


if __name__ == "__main__":
    test_audio_advisor_scenes_cache_and_hardware_plans()
    test_eta_estimator_and_atomic_calibration()
    test_pitch_radar_bass_suppression_and_hotspot_clusters()
    test_separation_low_vram_safe_and_server_endpoints()
    test_frontend_v16_hygiene_and_replaced_card()
    print("[PASS] test_v1_6_advisor_eta_repair")
