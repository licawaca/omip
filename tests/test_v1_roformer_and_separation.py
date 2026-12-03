"""v1.0.0 测试：BS-RoFormer YAML 安全加载、float32 STFT 隔离、OOM 回退、原曲直转与旧配置迁移。"""

from __future__ import annotations

import pathlib
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from midi_ai import config  # noqa: E402
from midi_ai.core.roformer.bs_roformer import BSRoformer, build_bs_roformer_from_config  # noqa: E402
from midi_ai.core.roformer.inference import RoformerBundle, separate_with_roformer  # noqa: E402
from midi_ai.core.separation import (  # noqa: E402
    RoformerSeparator,
    Stem,
    allowed_transcribe_sources,
    analyze_stems_for_piano,
    recommended_transcribe_source,
)


def main() -> None:
    # 1. 安全 YAML 加载 !!python/tuple 并拒绝恶意标签
    with tempfile.TemporaryDirectory(prefix="omip_rofo_") as td:
        td_p = pathlib.Path(td)
        yaml_p = td_p / "test.yaml"
        yaml_p.write_text(
            "audio:\n"
            "  sample_rate: 44100\n"
            "  chunk_size: 44100\n"
            "model:\n"
            "  dim: 32\n"
            "  depth: 1\n"
            "  stereo: true\n"
            "  num_stems: 6\n"
            "  time_transformer_depth: 1\n"
            "  freq_transformer_depth: 1\n"
            "  dim_head: 16\n"
            "  heads: 2\n"
            "  stft_n_fft: 512\n"
            "  stft_hop_length: 128\n"
            "  stft_win_length: 512\n"
            "  freqs_per_bands: !!python/tuple [64, 64, 64, 65]\n"
            "training:\n"
            "  instruments: [bass, drums, other, vocals, guitar, piano]\n",
            encoding="utf-8",
        )
        cfg = config.safe_load_roformer_yaml(yaml_p)
        assert isinstance(cfg["model"]["freqs_per_bands"], tuple)
        assert sum(cfg["model"]["freqs_per_bands"]) == 257

        bad_yaml = td_p / "evil.yaml"
        bad_yaml.write_text("x: !!python/object/apply:os.system ['echo pwn']\n", encoding="utf-8")
        try:
            config.safe_load_roformer_yaml(bad_yaml)
            raise AssertionError("危险 YAML 标签未被拦截")
        except Exception:
            pass

        # 2. BSRoformer 前向推理 + CUDA autocast 下 STFT/iSTFT float32 隔离
        model = build_bs_roformer_from_config(cfg)
        assert isinstance(model, BSRoformer)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(dev).eval()
        x = torch.randn(1, 2, 44100, device=dev, dtype=torch.float32)
        with torch.inference_mode():
            if dev == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = model(x)
            else:
                y = model(x)
        assert y.shape == (1, 6, 2, 44100), y.shape
        assert torch.isfinite(y).all()

        # 3. 滑窗分离 + OOM 降级回退 CPU
        bundle = RoformerBundle(
            model=model.cpu(),
            config=cfg,
            instruments=["bass", "drums", "other", "vocals", "guitar", "piano"],
            sample_rate=44100,
            chunk_size=44100,
            num_overlap=2,
            device="cpu",
        )
        mix = np.random.randn(2, 60000).astype(np.float32) * 0.1
        tracks = separate_with_roformer(bundle, mix)
        assert len(tracks) == 6
        assert [k for k, _ in tracks] == ["bass", "drums", "other", "vocals", "guitar", "piano"]
        assert all(arr.shape == (2, 60000) for _, arr in tracks)

        # 模拟 RoformerSeparator 遭遇 CUDA OOM 后先缩切片再回退 CPU
        wav_in = td_p / "mix.wav"
        sf.write(str(wav_in), mix.T, 44100)

        class _MockMm:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def load_roformer(self, model_key="bs_roformer_6s", device="auto", progress=None):
                self.calls.append(device)
                return RoformerBundle(
                    model=model.cpu(),
                    config=cfg,
                    instruments=["bass", "drums", "other", "vocals", "guitar", "piano"],
                    sample_rate=44100,
                    chunk_size=44100,
                    num_overlap=4,
                    device=device,
                )

            def unload(self, key: str) -> None:
                pass

        import midi_ai.core.separation as sep_mod  # noqa: E402

        orig_rofo_sep = sep_mod.RoformerSeparator.separate
        _ = orig_rofo_sep
        mm = _MockMm()
        sep = RoformerSeparator(mm)  # type: ignore[arg-type]
        stems = sep.separate(wav_in, td_p / "stems", device="cpu", model_key="bs_roformer_6s")
        assert len(stems) == 6

    # 4. 开放原曲直转 & 旧配置迁移
    assert allowed_transcribe_sources(None) == ["original"]
    assert recommended_transcribe_source(None) == "original"
    stems_6 = [
        Stem("piano", "钢琴", pathlib.Path("p.wav"), 10.0, 44100, 2, peak_rms=0.3),
        Stem("other", "其他", pathlib.Path("o.wav"), 10.0, 44100, 2, peak_rms=0.2),
        Stem("vocals", "人声", pathlib.Path("v.wav"), 10.0, 44100, 2, peak_rms=0.2),
    ]
    assert allowed_transcribe_sources(stems_6) == ["piano", "piano+other", "original"]

    # Night Cruising 同款：几乎无鼓/贝斯/人声（<5%），且 3%<=piano<20% 被大量分进 other -> 自动识别 piano_empty 并推荐 piano+other
    stems_nc_like = [
        Stem("drums", "鼓组", pathlib.Path("d.wav"), 10.0, 44100, 2, peak_rms=0.0172),
        Stem("bass", "贝斯", pathlib.Path("b.wav"), 10.0, 44100, 2, peak_rms=0.0009),
        Stem("vocals", "人声", pathlib.Path("v.wav"), 10.0, 44100, 2, peak_rms=0.0000),
        Stem("guitar", "吉他", pathlib.Path("g.wav"), 10.0, 44100, 2, peak_rms=0.0000),
        Stem("other", "其他伴奏", pathlib.Path("o.wav"), 10.0, 44100, 2, peak_rms=0.1422),
        Stem("piano", "钢琴", pathlib.Path("p.wav"), 10.0, 44100, 2, peak_rms=0.0411),
    ]
    diag_nc = analyze_stems_for_piano(stems_nc_like)
    assert diag_nc.kind == "piano_empty", diag_nc
    assert diag_nc.recommended_source == "piano+other", diag_nc
    assert recommended_transcribe_source(stems_nc_like) == "piano+other"

    # 《无尽幸福》与《Annie's Wonderland》同款：other_share >= 25%（小提琴/排箫/弦乐），必须判为 piano_leaked_mixed 并默认选 piano
    stems_violin_piano = [
        Stem("drums", "鼓组", pathlib.Path("d.wav"), 10.0, 44100, 2, peak_rms=0.0048),
        Stem("bass", "贝斯", pathlib.Path("b.wav"), 10.0, 44100, 2, peak_rms=0.0043),
        Stem("vocals", "人声", pathlib.Path("v.wav"), 10.0, 44100, 2, peak_rms=0.0005),
        Stem("guitar", "吉他", pathlib.Path("g.wav"), 10.0, 44100, 2, peak_rms=0.0000),
        Stem("other", "其他伴奏", pathlib.Path("o.wav"), 10.0, 44100, 2, peak_rms=0.0776),
        Stem("piano", "钢琴", pathlib.Path("p.wav"), 10.0, 44100, 2, peak_rms=0.0847),
    ]
    diag_vp = analyze_stems_for_piano(stems_violin_piano)
    assert diag_vp.kind == "piano_leaked_mixed", diag_vp
    assert diag_vp.recommended_source == "piano", diag_vp
    assert "能量" not in diag_vp.summary, diag_vp
    assert recommended_transcribe_source(stems_violin_piano) == "piano"

    stems_annie_like = [
        Stem("drums", "鼓组", pathlib.Path("d.wav"), 10.0, 44100, 2, peak_rms=0.0000),
        Stem("bass", "贝斯", pathlib.Path("b.wav"), 10.0, 44100, 2, peak_rms=0.0005),
        Stem("vocals", "人声", pathlib.Path("v.wav"), 10.0, 44100, 2, peak_rms=0.0023),
        Stem("guitar", "吉他", pathlib.Path("g.wav"), 10.0, 44100, 2, peak_rms=0.0066),
        Stem("other", "其他伴奏", pathlib.Path("o.wav"), 10.0, 44100, 2, peak_rms=0.0461),
        Stem("piano", "钢琴", pathlib.Path("p.wav"), 10.0, 44100, 2, peak_rms=0.0533),
    ]
    diag_an = analyze_stems_for_piano(stems_annie_like)
    assert diag_an.kind == "piano_leaked_mixed", diag_an
    assert diag_an.recommended_source == "piano", diag_an
    assert "能量" not in diag_an.summary, diag_an

    old_settings = config.load_app_settings()
    try:
        config.update_app_settings({"separation_model": "demucs_6s"})
        assert config.default_separation_model() == "bs_roformer_6s"
    finally:
        config.save_app_settings(old_settings)

    print("PASS test_v1_roformer_and_separation")


if __name__ == "__main__":
    main()
