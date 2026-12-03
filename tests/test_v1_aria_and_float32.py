"""v1.0.0 测试：Aria-AMT 双重静音阈值、4096 动态游标保护与 Transkun float32 直喂。"""

from __future__ import annotations

import pathlib
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from midi_ai.core.aria_amt.audio import SAMPLE_RATE as ARIA_SR  # noqa: E402
from midi_ai.core.aria_amt.tokenizer import AmtTokenizer  # noqa: E402
from midi_ai.core.aria_amt.transcribe import (  # noqa: E402
    _filter_tokens_before_ms,
    _find_safe_cutoff_ms,
    _get_silent_intervals,
    transcribe_waveform,
)
from midi_ai.core.transcription import read_audio_for_transkun  # noqa: E402


def main() -> None:
    # 1. 双重静音判定：fff 强音与 ppp 弱音同窗时，ppp 不得被误删，真正极低数字底噪才删除
    n_samples = 30 * ARIA_SR
    wav = np.zeros(n_samples, dtype=np.float32)
    # 0..3s: 极强 fff 正弦波（幅值 0.85）
    t_fff = np.arange(3 * ARIA_SR, dtype=np.float32) / ARIA_SR
    wav[: 3 * ARIA_SR] = 0.85 * np.sin(2.0 * np.pi * 440.0 * t_fff)
    # 3..20s: ppp 弱音（幅值 0.002 -> ~-57 dBFS RMS，高于 -62 dBFS 绝对底噪门限）
    t_ppp = np.arange(17 * ARIA_SR, dtype=np.float32) / ARIA_SR
    wav[3 * ARIA_SR : 20 * ARIA_SR] = 0.002 * np.sin(2.0 * np.pi * 523.25 * t_ppp)
    # 20..29s: 真正数字静音（~-90 dBFS）
    intervals = _get_silent_intervals(torch.from_numpy(wav))
    # 确保 3s..20s 弱音区没有落入静音区间内
    for s_ms, e_ms in intervals:
        overlap = min(e_ms, 19000) - max(s_ms, 4000)
        assert overlap <= 0, f"ppp 弱音被误判为静音：{intervals}"
    # 确保 20..29s 的长静音确实被识别出来
    assert any(s_ms >= 19500 and (e_ms - s_ms) >= 5000 for s_ms, e_ms in intervals), intervals

    # 2. 动态游标截断与安全时间点工具验证
    tok = AmtTokenizer()
    sample_seq = [
        tok.bos_tok,
        ("on", 60), ("onset", 1000), ("vel", 80),
        ("off", 60), ("onset", 4200),
        ("on", 64), ("onset", 8500), ("vel", 75),
        ("off", 64), ("onset", 12000),
        ("on", 67), ("onset", 16000), ("vel", 90),
    ]
    safe = _find_safe_cutoff_ms(sample_seq, min_ms=2000, max_ms=15000)
    assert safe == 12000, f"预期安全闭合点 12000，实际 {safe}"
    kept = _filter_tokens_before_ms(sample_seq, 12000, tok)
    assert all(not (isinstance(x, tuple) and x[0] == "onset" and x[1] > 12000) for x in kept)
    assert ("on", 67) not in kept and ("off", 64) in kept

    # 3. 模拟密集段落撞上限时动态游标推进（不丢后续段落）
    class _FakeDecoder:
        def clear_cache(self) -> None:
            pass

    class _FakeModel:
        device = torch.device("cpu")
        decoder = _FakeDecoder()

    import midi_ai.core.aria_amt.transcribe as aria_tr  # noqa: E402

    orig_decode = aria_tr._decode_single_segment_with_status
    calls: list[int] = []

    def _stub_decode(audio_seg, prefix, model, audio_transform, tokenizer, **kwargs):
        calls.append(len(calls))
        if len(calls) == 1:
            # 模拟第一段触及 4096 上限
            return list(prefix) + [
                ("on", 60), ("onset", 1000), ("vel", 80),
                ("off", 60), ("onset", 6000),
                ("on", 62), ("onset", 17000), ("vel", 80),
            ], True
        return list(prefix) + [
            ("on", 64), ("onset", 1000), ("vel", 85),
            ("off", 64), ("onset", 3000),
            tokenizer.eos_tok,
        ], False

    try:
        aria_tr._decode_single_segment_with_status = _stub_decode
        # 25 秒非静音音频：第 1 段在 6000ms 截断推进，第 2 段从 6000ms 起覆盖 25000ms 结束
        t_sig = np.arange(25 * ARIA_SR, dtype=np.float32) / ARIA_SR
        sig_25s = 0.2 * np.sin(2.0 * np.pi * 440.0 * t_sig)
        mid = transcribe_waveform(sig_25s, _FakeModel())
        notes_on = [m for m in mid.tracks[0] if m.type == "note_on" and m.velocity > 0]
        pitches = {m.note for m in notes_on}
        assert 60 in pitches and 64 in pitches, f"动态游标推进后后续音符丢失：{pitches}"
    finally:
        aria_tr._decode_single_segment_with_status = orig_decode

    # 4. read_audio_for_transkun 直接输出 float32 双声道且保留高动态（超过 16-bit 动态或极微弱信号）
    with tempfile.TemporaryDirectory(prefix="omip_f32_") as td:
        f32_wav = pathlib.Path(td) / "float32_test.wav"
        t = np.arange(44100, dtype=np.float32) / 44100.0
        sig = 0.0001 * np.sin(2.0 * np.pi * 440.0 * t)
        stereo = np.stack([sig, sig * 0.5], axis=1).astype(np.float32)
        sf.write(str(f32_wav), stereo, 44100, subtype="FLOAT")

        sr, arr = read_audio_for_transkun(f32_wav)
        assert sr == 44100
        assert arr.dtype == np.float32
        assert arr.shape == (44100, 2)
        assert abs(float(arr[:, 0].max()) - 0.0001) < 1e-5

    # 5. 残缺/重复 note-on 与错位 off/prev 容错（不得抛出 ValueError 中断转写）
    malformed_seq = [
        tok.bos_tok,
        ("prev", 0),
        ("on", 60), ("onset", 500), ("vel", 82),
        ("on", 60), ("onset", 1000), ("vel", 88),   # 未先 off 即重复触发同音高 -> 应闭合前音
        ("off", 60), ("onset", 1400),
        ("on", 76), ("onset", 2000),                # 实测缺 vel 直接接下一 token -> 降级 vel=64 不报错
        ("on", 76), ("onset", 2200), ("vel", 70),
        ("off", 76), ("vel", 50),                   # 缺 onset 的 off -> 跳过不报错
        ("on", 64), ("vel", 80),                    # 缺 onset 的 on -> 跳过不报错
    ]
    md = tok.detokenize(malformed_seq, len_ms=3000)
    assert len(md.note_msgs) >= 3, f"容错解码应保留合法及可恢复音符：{md.note_msgs}"

    print("PASS test_v1_aria_and_float32")


if __name__ == "__main__":
    main()
