"""v1.0.0 测试：ByteDance High-Res 内嵌网络、Ensemble Pro 共识融合与 MuScriptor 密钥安全。"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from midi_ai import config  # noqa: E402
from midi_ai.core.midi_project import MidiControlChange, MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.piano_engines.bytedance_hr import (  # noqa: E402
    SAMPLE_RATE,
    NotePedalModel,
    _regression_note_decode,
)
from midi_ai.core.piano_engines.ensemble_pro import fuse_piano_projects  # noqa: E402
from midi_ai.core.piano_engines.muscriptor_engine import (  # noqa: E402
    get_muscriptor_status,
    test_muscriptor_connectivity,
)


def main() -> None:
    # 1. ByteDance High-Res 纯 PyTorch 前向 + 亚帧回归解码
    model = NotePedalModel()
    model.eval()
    wav_t = torch.randn(1, 16000 * 2, dtype=torch.float32) * 0.05
    with torch.inference_mode():
        out = model(wav_t)
    assert set(out.keys()) >= {
        "reg_onset_output",
        "reg_offset_output",
        "frame_output",
        "velocity_output",
        "reg_pedal_onset_output",
        "reg_pedal_offset_output",
        "pedal_frame_output",
    }

    # 人工构造明确回归张量，校验物理键长与 CC64 解码
    T = 200
    reg_on = np.zeros((T, 88), dtype=np.float32)
    reg_off = np.zeros((T, 88), dtype=np.float32)
    frm = np.zeros((T, 88), dtype=np.float32)
    vel = np.zeros((T, 88), dtype=np.float32)
    p_frm = np.zeros((T, 1), dtype=np.float32)
    # 音符 pitch=60 (index 39): 0.2s..0.7s
    reg_on[20, 39] = 0.9
    frm[20:70, 39] = 0.9
    vel[19:22, 39] = 0.7
    reg_off[70, 39] = 0.85
    p_frm[15:100, 0] = 0.85
    notes, ccs = _regression_note_decode(
        {
            "reg_onset_output": reg_on,
            "reg_offset_output": reg_off,
            "frame_output": frm,
            "velocity_output": vel,
            "pedal_frame_output": p_frm,
        }
    )
    assert len(notes) == 1 and notes[0].pitch == 60
    assert abs(notes[0].start - 0.20) < 0.03 and abs(notes[0].end - 0.70) < 0.05
    assert len(ccs) == 2 and ccs[0].value == 127 and ccs[1].value == 0

    # 2. Ensemble Pro：±30ms 一对一匹配不误并快速同音高重复音 + 八度鬼影抑制 + 声学弱音保护 + CC64 多数决
    sr = SAMPLE_RATE
    dur_s = 2.0
    t = np.arange(int(dur_s * sr), dtype=np.float32) / sr
    # 音频中包含 0.2s 处 C4(60) 261.63Hz 强音、0.5s 处快速重复音 C4(60)、以及 1.2s 处 D4(62) 293.66Hz 真实弱音
    audio = np.zeros_like(t)
    audio[(t >= 0.20) & (t < 0.35)] += 0.5 * np.sin(2 * np.pi * 261.626 * t[(t >= 0.20) & (t < 0.35)])
    audio[(t >= 0.28) & (t < 0.42)] += 0.5 * np.sin(2 * np.pi * 261.626 * t[(t >= 0.28) & (t < 0.42)])
    audio[(t >= 1.20) & (t < 1.45)] += 0.03 * np.sin(2 * np.pi * 293.665 * t[(t >= 1.20) & (t < 1.45)])

    p_tk = MidiProject(tracks=[MidiTrack(
        name="tk",
        notes=[
            MidiNote(0.20, 0.27, 60, 88),
            MidiNote(0.28, 0.36, 60, 82),  # 相距 80ms 的同音高快速重复音
            MidiNote(1.20, 1.40, 62, 32),  # 真实 ppp 弱音（仅 Transkun 检出）
        ],
        control_changes=[MidiControlChange(0.18, 64, 127), MidiControlChange(1.00, 64, 0)],
    )])
    p_bd = MidiProject(tracks=[MidiTrack(
        name="bd",
        notes=[
            MidiNote(0.21, 0.27, 60, 84),
            MidiNote(0.29, 0.36, 60, 80),
            MidiNote(0.205, 0.32, 72, 35),  # +12 半音弱泛音鬼影（仅 1 模型且误差<20ms）
        ],
        control_changes=[MidiControlChange(0.19, 64, 127), MidiControlChange(1.02, 64, 0)],
    )])
    p_ar = MidiProject(tracks=[MidiTrack(
        name="ar",
        notes=[
            MidiNote(0.205, 0.27, 60, 86),
            MidiNote(0.285, 0.36, 60, 81),
        ],
        control_changes=[MidiControlChange(1.50, 64, 127), MidiControlChange(1.80, 64, 0)],  # 仅1模型误踩踏板，应被多数决否决
    )])

    fused = fuse_piano_projects(
        {"transkun": p_tk, "bytedance_hr": p_bd, "aria_amt": p_ar},
        audio_mono=audio,
        sample_rate=sr,
    )
    f_notes = fused.tracks[0].notes
    c4_notes = [n for n in f_notes if n.pitch == 60]
    assert len(c4_notes) == 2, f"快速重复音被误合并：{c4_notes}"
    assert any(n.pitch == 62 for n in f_notes), f"声学保护下的真实弱音被误删：{f_notes}"
    assert not any(n.pitch == 72 for n in f_notes), f"八度泛音鬼影未被抑制：{f_notes}"

    f_ccs = fused.tracks[0].control_changes
    assert len(f_ccs) == 2, f"CC64 多数决未剔除孤立误踩：{f_ccs}"

    # 3. DPAPI 加密存储与日志脱敏 + MuScriptor 状态/连通性（模拟镜像 403 回落官方源）
    old_settings = config.load_app_settings()
    try:
        secret = "hf_TestSecretToken123456789"
        config.save_hf_token(secret)
        raw_json = config.SETTINGS_PATH.read_text(encoding="utf-8")
        assert secret not in raw_json, "HF Token 不得以明文保存在 settings.json 中"
        assert config.load_hf_token() == secret
        assert config.mask_secret(f"Bearer {secret}") == "Bearer hf_***"

        st = get_muscriptor_status()
        assert st["has_token"] is True
        assert st["license"] == "CC BY-NC 4.0"

        import urllib.error  # noqa: PLC0415
        import midi_ai.core.piano_engines.muscriptor_engine as me  # noqa: E402

        orig_urlopen = me.urllib.request.urlopen

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"id": "MuScriptor/muscriptor-medium", "gated": "manual"}'

        seen_urls: list[str] = []

        def _mock_urlopen(req, timeout=10):
            url = req.full_url
            seen_urls.append(url)
            if "hf-mirror.com" in url:
                raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)  # type: ignore[arg-type]
            return _FakeResp()

        try:
            me.urllib.request.urlopen = _mock_urlopen  # type: ignore[assignment]
            res = test_muscriptor_connectivity(token=secret)
            assert res["ok"] is True
            assert len(seen_urls) == 2 and "huggingface.co" in seen_urls[1]
        finally:
            me.urllib.request.urlopen = orig_urlopen  # type: ignore[assignment]

        # 5) Broken-pipe / Errno 22 stdio resilience in MuScriptorTranscriber._invoke_model
        class _BrokenPipeStream:
            def write(self, _s: str) -> int:
                raise OSError(22, "Invalid argument")

            def flush(self) -> None:
                raise OSError(22, "Invalid argument")

        class _NoisyEvent:
            def __init__(self, completed: int, total: int) -> None:
                self.completed = completed
                self.total = total

        class _NoisyMockMuscriptor:
            def transcribe(self, src: str, instruments=None):
                print("[muscriptor] mel-spec (1 × 80000 samples): 0.01s", flush=True)
                print("[muscriptor] audio: 8.0s → 2 chunk(s) of 5.0s", file=sys.stderr, flush=True)
                yield _NoisyEvent(0, 2)
                yield _NoisyEvent(2, 2)

            def events_to_midi_bytes(self, events_iter):
                list(events_iter)
                print("[muscriptor] encode midi complete", file=sys.stderr, flush=True)
                return b"MThd\x00\x00\x00\x06\x00\x01\x00\x01\x01\xe0MTrk\x00\x00\x00\x04\x00\xff/\x00"

        orig_out, orig_err = sys.stdout, sys.stderr
        try:
            sys.stdout = _BrokenPipeStream()  # type: ignore[assignment]
            sys.stderr = _BrokenPipeStream()  # type: ignore[assignment]
            midi_bytes = me.MuScriptorTranscriber._invoke_model(
                _NoisyMockMuscriptor(),
                pathlib.Path("dummy.wav"),
                instruments=["acoustic_piano"],
            )
            assert isinstance(midi_bytes, bytes) and midi_bytes.startswith(b"MThd")
        finally:
            sys.stdout = orig_out
            sys.stderr = orig_err

        # 6) 2000-token truncation recovery: 5.0s chunk emitting RuntimeWarning splits into 2.5s subwindows
        import io  # noqa: PLC0415
        import warnings as _warn  # noqa: PLC0415
        import mido  # noqa: PLC0415

        def _make_midi_bytes(note_specs: list[tuple[float, float, int]]) -> bytes:
            mf = mido.MidiFile(ticks_per_beat=480)
            tr = mido.MidiTrack()
            mf.tracks.append(tr)
            events: list[tuple[int, int, int, int]] = []
            for st_s, en_s, p in note_specs:
                t0 = int(round(st_s * 960))
                t1 = int(round(en_s * 960))
                events.append((t0, 1, p, 90))
                events.append((t1, 0, p, 0))
            events.sort(key=lambda item: (item[0], item[1]))
            prev = 0
            for t_tick, is_on, p, vel in events:
                dt = max(0, t_tick - prev)
                prev = t_tick
                tr.append(mido.Message("note_on" if is_on else "note_off", note=p, velocity=vel, time=dt))
            buf = io.BytesIO()
            mf.save(file=buf)
            return buf.getvalue()

        class _TruncatingMockMuscriptor:
            def __init__(self) -> None:
                self.sub_calls = 0

            def _load_wav(self, _src, _sr):
                return torch.zeros((1, 5 * 16000), dtype=torch.float32)

            def transcribe(self, src, instruments=None):
                if isinstance(src, tuple):
                    self.sub_calls += 1
                    idx = self.sub_calls
                    yield ("sub", idx)
                else:
                    _warn.warn(
                        "chunk 0 (seek=0.0s) did not emit EOS within 2000 tokens",
                        RuntimeWarning,
                    )
                    yield ("main", 0)

            def events_to_midi_bytes(self, events_iter):
                items = list(events_iter)
                if items and items[0][0] == "main":
                    return _make_midi_bytes([(0.2, 0.4, 60)])
                sub_idx = items[0][1] if items else 1
                if sub_idx == 1:
                    return _make_midi_bytes([(0.2, 0.4, 60), (1.4, 1.6, 62)])
                return _make_midi_bytes([(0.5, 0.8, 67), (1.8, 2.1, 72)])

        trunc_mock = _TruncatingMockMuscriptor()
        recovered = me.MuScriptorTranscriber._invoke_model(
            trunc_mock,
            pathlib.Path("nonexistent_for_mock.wav"),
            instruments=["acoustic_piano"],
        )
        assert isinstance(recovered, me.MidiProject), type(recovered)
        rec_pitches = sorted(n.pitch for n in recovered.tracks[0].notes)
        assert rec_pitches == [60, 62, 67, 72], f"截断补全应合并子窗口后半段音符: {rec_pitches}"
        assert trunc_mock.sub_calls == 2

        # 7) 一级纯净重跑修复卡死音墙 + 全空段（无需触发二级帧级补洞）
        t_axis = torch.arange(10 * 16000, dtype=torch.float32) / 16000.0
        loud_wav = (0.25 * torch.sin(2.0 * 3.1415926 * 440.0 * t_axis)).unsqueeze(0)

        class _Level1RepairMockMuscriptor:
            def __init__(self) -> None:
                self.sub_lengths: list[int] = []
                self.fallback_called = False

            def _load_wav(self, _src, _sr):
                return loud_wav

            def transcribe(self, src, instruments=None):
                if isinstance(src, tuple):
                    sub_tensor, _ = src
                    n_samp = int(sub_tensor.shape[-1])
                    self.sub_lengths.append(n_samp)
                    yield ("sub", len(self.sub_lengths))
                else:
                    yield ("main", 0)

            def events_to_midi_bytes(self, events_iter):
                items = list(events_iter)
                if items and items[0][0] == "main":
                    # [0-5s] 卡死 15 音墙到 5.0s；[5-10s] 0 音符（被前段毒害全空）
                    stuck = [(0.05, 5.00, 50 + i) for i in range(15)]
                    return _make_midi_bytes(stuck)
                call_idx = items[0][1] if items else 1
                # 两次 5s 独立切片重跑分别返回健康短音符（覆盖全程，无 1.5s 空洞）
                base_pitch = 60 if call_idx == 1 else 72
                healthy = [(t, t + 0.15, base_pitch) for t in (0.2, 1.2, 2.2, 3.2, 4.2)]
                return _make_midi_bytes(healthy)

        l1_mock = _Level1RepairMockMuscriptor()

        def _should_not_run_fb(_wins, _src):
            l1_mock.fallback_called = True
            return []

        l1_proj = me.MuScriptorTranscriber._invoke_model(
            l1_mock,
            pathlib.Path("nonexistent_for_mock.wav"),
            instruments=["acoustic_piano"],
            frame_fallback_cb=_should_not_run_fb,
        )
        assert isinstance(l1_proj, me.MidiProject), type(l1_proj)
        assert not l1_mock.fallback_called, "一级独立重跑已健康时不得误触发二级帧级补洞"
        l1_pitches = sorted(n.pitch for n in l1_proj.tracks[0].notes)
        assert l1_pitches == [60] * 5 + [72] * 5, f"应精准替换为两段健康重跑音符: {l1_pitches}"

        # 8) 二级帧级补洞：一级重跑 5s 及 2.5s 子窗仍全空时触发帧级补洞并无缝拼合
        class _Level2FallbackMockMuscriptor:
            def _load_wav(self, _src, _sr):
                return loud_wav

            def transcribe(self, src, instruments=None):
                if isinstance(src, tuple):
                    yield ("sub", int(src[0].shape[-1]))
                else:
                    yield ("main", 0)

            def events_to_midi_bytes(self, events_iter):
                items = list(events_iter)
                if items and items[0][0] == "main":
                    # [0-5s] 健康；[5-10s] 全空
                    ok_first_half = [(t, t + 0.15, 64) for t in (0.2, 1.2, 2.2, 3.2, 4.2)]
                    return _make_midi_bytes(ok_first_half)
                # 一级重跑（无论 5s 还是 2.5s）依旧 0 音符早停崩溃
                return _make_midi_bytes([])

        fb_requests: list[tuple[float, float]] = []

        def _mock_fb(wins, _src):
            fb_requests.extend(wins)
            return [
                me.MidiNote(start=5.30, end=5.50, pitch=76, velocity=90),
                me.MidiNote(start=8.10, end=8.35, pitch=79, velocity=92),
            ]

        l2_mock = _Level2FallbackMockMuscriptor()
        l2_proj = me.MuScriptorTranscriber._invoke_model(
            l2_mock,
            pathlib.Path("nonexistent_for_mock.wav"),
            instruments=["acoustic_piano"],
            frame_fallback_cb=_mock_fb,
        )
        assert isinstance(l2_proj, me.MidiProject), type(l2_proj)
        assert fb_requests == [(5.0, 7.5), (7.5, 10.0)], f"二级帧级补洞应精确请求失败的 2.5s 子窗: {fb_requests}"
        l2_pitches = sorted(n.pitch for n in l2_proj.tracks[0].notes)
        assert l2_pitches == [64] * 5 + [76, 79], f"应保留前半段 MuScriptor 音符并无缝拼入二级补洞音符: {l2_pitches}"

        # 9) 提前截断卡死簇 + 跨边界拖尾拦截
        # 构造带多脉冲冲击的 10s 音频以稳定触发声学起音峰
        pulse_wav = torch.zeros((1, 10 * 16000), dtype=torch.float32)
        for p_idx in range(40):
            s_p = int(round((0.15 + p_idx * 0.24) * 16000))
            if s_p + 1200 <= pulse_wav.shape[1]:
                tt = torch.arange(1200, dtype=torch.float32) / 16000.0
                env = torch.exp(-tt * 14.0)
                pulse_wav[0, s_p : s_p + 1200] += 0.35 * env * torch.sin(2.0 * 3.1415926 * 523.25 * tt)

        ac_onsets = me.MuScriptorTranscriber._detect_acoustic_onsets(pulse_wav.numpy().reshape(-1), sr=16000)
        assert len(ac_onsets) >= 25, f"多脉冲音频应检出足够声学起音峰: {len(ac_onsets)}"

        class _EarlyTruncStuckMock:
            def _load_wav(self, _src, _sr):
                return pulse_wav

            def transcribe(self, src, instruments=None):
                if isinstance(src, tuple):
                    yield ("sub", int(src[0].shape[-1]))
                else:
                    yield ("main", 0)

            def events_to_midi_bytes(self, events_iter):
                items = list(events_iter)
                if items and items[0][0] == "main":
                    # [0-5s] 在 0.05s->3.85s 出现 40 个未贴 5s 边界的卡死音符；4.75s->9.50s 为跨界拖尾
                    stuck_early = [(0.05, 3.85, 36 + i) for i in range(40)]
                    cross_tail = [(4.75, 9.50, 84)]
                    healthy_next = [(t, t + 0.15, 65) for t in (5.2, 6.2, 7.2, 8.2, 9.2)]
                    return _make_midi_bytes(stuck_early + cross_tail + healthy_next)
                return _make_midi_bytes([])

        unhealthy_early = me.MuScriptorTranscriber._detect_unhealthy_chunks(
            pulse_wav,
            [
                *[me.MidiNote(start=0.05, end=3.85, pitch=36 + i, velocity=90) for i in range(40)],
                me.MidiNote(start=4.75, end=9.50, pitch=84, velocity=90),
                *[me.MidiNote(start=t, end=t + 0.15, pitch=65, velocity=90) for t in (5.2, 6.2, 7.2, 8.2, 9.2)],
            ],
            [],
            sr=16000,
            acoustic_onsets=ac_onsets,
        )
        issues_map = dict(unhealthy_early)
        assert issues_map.get(0.0) == "stuck_wall", f"未贴 5s 边界的 40 音卡死簇必须判为 stuck_wall: {unhealthy_early}"

        # 验证截断跨界拖尾逻辑（模拟替换 [5.0, 10.0) 窗口时截断 4.75->9.50 拖尾）
        tail_note = me.MidiNote(start=4.75, end=9.50, pitch=84, velocity=90)
        me.MuScriptorTranscriber._truncate_cross_boundary_tails([tail_note], 5.0)
        assert abs(tail_note.end - 5.25) < 1e-6, f"跨界长拖尾应被截断到 5.25s: {tail_note}"

        # 10) 高密高潮差量补漏 + 弱泛音过滤 + 同音高重击防吞并
        from midi_ai.core.postprocess import PostprocessParams, process_project  # noqa: PLC0415

        dense_wav = (0.30 * torch.sin(2.0 * 3.1415926 * 440.0 * torch.arange(5 * 16000, dtype=torch.float32) / 16000.0)).unsqueeze(0)

        class _DenseClimaxDiffMock:
            def _load_wav(self, _src, _sr):
                return dense_wav

            def transcribe(self, src, instruments=None):
                yield ("main", 0)

            def events_to_midi_bytes(self, _events_iter):
                # 140 个紧密均匀短音符（不触发异常崩溃，但命中 >=130 高密差量条件）
                notes = []
                for idx in range(140):
                    t0 = 0.05 + (idx // 4) * 0.14
                    pitch = 48 + (idx % 4) * 4
                    notes.append((t0, t0 + 0.12, pitch))
                # 单独在 pitch=50 安排一个较长基音 2.00->2.80s，用于测试强力同音高连击补入与防吞并
                notes.append((2.00, 2.80, 50))
                return _make_midi_bytes(notes)

        supp_req_wins: list[tuple[float, float]] = []

        def _mock_supp_fb(wins, _src):
            supp_req_wins.extend(wins)
            return [
                # ① 强力新漏音（不同音高 76）-> 应补入
                me.MidiNote(start=2.00, end=2.25, pitch=76, velocity=88),
                # ② 与 t=0.05 pitch=48 相差 30ms 的重复音 -> 应去重跳过
                me.MidiNote(start=0.08, end=0.22, pitch=48, velocity=95),
                # ③ 弱泛音（vel=42 < 58）-> 应过滤跳过
                me.MidiNote(start=2.01, end=2.20, pitch=88, velocity=42),
                # ④ 强力同音高连击重音（vel=90 >= 72，落在 pitch=50 2.00->2.80 音符中间 2.30s）-> 应补入且修剪前音尾部
                me.MidiNote(start=2.30, end=2.55, pitch=50, velocity=90),
            ]

        supp_proj = me.MuScriptorTranscriber._invoke_model(
            _DenseClimaxDiffMock(),
            pathlib.Path("nonexistent_for_mock.wav"),
            instruments=["acoustic_piano"],
            frame_fallback_cb=_mock_supp_fb,
        )
        assert isinstance(supp_proj, me.MidiProject), type(supp_proj)
        assert supp_req_wins == [(0.0, 5.0)], f"高密高潮窗应触发差量补漏请求: {supp_req_wins}"
        supp_notes = supp_proj.tracks[0].notes
        assert any(n.pitch == 76 and abs(n.start - 2.00) < 1e-3 for n in supp_notes), "强力漏音 76 应补入"
        assert not any(n.pitch == 88 for n in supp_notes), "弱泛音 vel=42 应被过滤"
        dup_near_005 = [n for n in supp_notes if n.pitch == 48 and abs(n.start - 0.08) < 1e-3]
        assert len(dup_near_005) == 0, "与现有同音高相差 30ms 的重复音应去重跳过"
        p50_around_2s = sorted([n for n in supp_notes if n.pitch == 50 and 1.95 <= n.start <= 2.40], key=lambda x: x.start)
        assert len(p50_around_2s) == 2, f"强力同音高重击应补入为 2 个音符: {p50_around_2s}"
        assert p50_around_2s[0].end < p50_around_2s[1].start, f"前音尾部应被修剪避免重叠吞并: {p50_around_2s}"

        # 确认经 PostprocessParams() 后处理后 2 个独立音符仍然保留（不被 merge_overlaps 吞并）
        post_supp = process_project(supp_proj, PostprocessParams())
        post_p50 = sorted([n for n in post_supp.tracks[0].notes if n.pitch == 50 and 1.95 <= n.start <= 2.40], key=lambda x: x.start)
        assert len(post_p50) == 2, f"后处理后仍应保留 2 个独立重击音符: {post_p50}"

        # 11) MuScriptor 逐窗时序漂移校准 + 声学双校（低音补回 + 错音幻觉剪除 + 独有有效音保留）
        sr_cv = 16000
        dur_cv = 5.0
        tt_cv = np.arange(int(dur_cv * sr_cv), dtype=np.float32) / float(sr_cv)
        wav_cv = np.zeros_like(tt_cv)
        # 在 t=0.50..3.50 间隔 0.50s 放置 7 个清晰钢琴脉冲：低音 E2(40=82.41Hz)、中音 E4(64=329.63Hz) 及仅 MuScriptor 检出的 G4(67=392.00Hz)
        for atk in (0.50, 1.00, 1.50, 2.00, 2.50, 3.00, 3.50):
            s0 = int(round(atk * sr_cv))
            s1 = min(wav_cv.size, s0 + 3200)
            seg_t = np.arange(s1 - s0, dtype=np.float32) / float(sr_cv)
            env = np.exp(-seg_t * 10.0)
            wav_cv[s0:s1] += 0.30 * env * np.sin(2.0 * np.pi * 82.41 * seg_t)   # E2(40)
            wav_cv[s0:s1] += 0.28 * env * np.sin(2.0 * np.pi * 329.63 * seg_t)  # E4(64)
            if abs(atk - 1.50) < 0.01:
                wav_cv[s0:s1] += 0.25 * env * np.sin(2.0 * np.pi * 392.00 * seg_t)  # G4(67)

        # MuScriptor 整体偏晚 +70ms（命中时序漂移），丢掉了全部 E2(40) 低音，多出一个无声学依据的幻觉 F#4(66)，且保留有效 G4(67)
        mus_cv_raw = [
            *[me.MidiNote(start=atk + 0.07, end=atk + 0.27, pitch=64, velocity=90) for atk in (0.50, 1.00, 1.50, 2.00, 2.50, 3.00, 3.50)],
            me.MidiNote(start=1.50 + 0.07, end=1.70 + 0.07, pitch=67, velocity=88),  # 有声学依据的独有音
            me.MidiNote(start=2.00 + 0.07, end=2.20 + 0.07, pitch=66, velocity=90),  # 幻觉错音（音频中无 370Hz）
        ]
        # Transkun 参考：起音精准且包含全部 E2(40) 与 E4(64)
        ref_cv = [
            *[me.MidiNote(start=atk, end=atk + 0.22, pitch=40, velocity=82) for atk in (0.50, 1.00, 1.50, 2.00, 2.50, 3.00, 3.50)],
            *[me.MidiNote(start=atk, end=atk + 0.22, pitch=64, velocity=85) for atk in (0.50, 1.00, 1.50, 2.00, 2.50, 3.00, 3.50)],
        ]
        cv_notes, cv_stats = me.MuScriptorTranscriber._cross_verify_with_reference(mus_cv_raw, ref_cv, wav_cv, sr=sr_cv)
        assert cv_stats["aligned_windows"] >= 1, f"70ms 漂移窗应触发定时对齐: {cv_stats}"
        assert sum(1 for n in cv_notes if n.pitch == 40) == 7, f"缺失的 7 个 E2 低音应全数补回: {cv_notes}"
        assert not any(n.pitch == 66 for n in cv_notes), f"无声学支撑的幻觉 F#4 应被剪除: {cv_notes}"
        g4_kept = [n for n in cv_notes if n.pitch == 67]
        assert len(g4_kept) == 1 and abs(g4_kept[0].start - 1.50) <= 0.03, f"对齐后的有效独有音 G4 应保留并归位到 1.50s: {g4_kept}"

        # 12) Ensemble Pro 极高频泛音鬼影（如 C7=96）与失常引擎单模型噪声抑制，同时保留真实弱音
        sr_ep = 16000
        t_ep = np.arange(2 * sr_ep, dtype=np.float32) / float(sr_ep)
        wav_ep = np.zeros_like(t_ep)
        # 在 t=0.25..1.25 有清晰中低音 E3(52=164.81Hz)，在 t=1.50 有真实 ppp D4(62=293.66Hz)
        wav_ep[int(0.25 * sr_ep) : int(0.45 * sr_ep)] += 0.35 * np.sin(2.0 * np.pi * 164.81 * t_ep[: int(0.20 * sr_ep)])
        wav_ep[int(1.50 * sr_ep) : int(1.75 * sr_ep)] += 0.08 * np.sin(2.0 * np.pi * 293.66 * t_ep[: int(0.25 * sr_ep)])

        # 构造三模型（其中 bd 在超过 65% 音符上发出与其它模型无关的高频 C7=96 幻觉噪声）
        ep_tk = me.MidiProject(tracks=[me.MidiTrack(name="tk", notes=[
            me.MidiNote(0.25, 0.45, 52, 85),
            me.MidiNote(1.50, 1.72, 62, 34),  # 真实弱音 D4
        ])])
        ep_ar = me.MidiProject(tracks=[me.MidiTrack(name="ar", notes=[
            me.MidiNote(0.25, 0.45, 52, 84),
        ])])
        bd_noise = [me.MidiNote(0.25, 0.45, 52, 80), me.MidiNote(0.25, 0.40, 96, 65)]
        for k in range(55):
            tt0 = 0.02 + k * 0.03
            bd_noise.append(me.MidiNote(tt0, tt0 + 0.08, 96, 62))
        ep_bd = me.MidiProject(tracks=[me.MidiTrack(name="bd", notes=bd_noise)])

        fused_ep = fuse_piano_projects(
            {"transkun": ep_tk, "aria_amt": ep_ar, "bytedance_hr": ep_bd},
            audio_mono=wav_ep,
            sample_rate=sr_ep,
        )
        ep_out = fused_ep.tracks[0].notes
        assert not any(n.pitch == 96 for n in ep_out), f"极高频无基频支撑的 C7 幻觉应全被拦截: {ep_out}"
        assert any(n.pitch == 62 for n in ep_out), f"真实 ppp D4 弱音应继续保留: {ep_out}"

        # 13) 验证同一音高前后尾音重叠在内存工程中会被安全截断，后续 PostprocessParams() 不吞并重击音
        ep_tk_rep = me.MidiProject(tracks=[me.MidiTrack(name="tk", notes=[
            me.MidiNote(0.20, 0.80, 60, 85),
            me.MidiNote(0.45, 0.70, 60, 88),  # 在前音尾音期内重新敲击同音高
        ])])
        ep_ar_rep = me.MidiProject(tracks=[me.MidiTrack(name="ar", notes=[
            me.MidiNote(0.20, 0.80, 60, 84),
        ])])
        fused_rep = fuse_piano_projects({"transkun": ep_tk_rep, "aria_amt": ep_ar_rep}, audio_mono=None)
        post_rep = process_project(fused_rep, PostprocessParams())
        c4_rep = [n for n in post_rep.tracks[0].notes if n.pitch == 60]
        assert len(c4_rep) == 2, f"内存态重击尾音未截断导致后处理误合并吞音: {c4_rep}"

        test_bytedance_hr_no_cumulative_drift_and_boundary_notes()
        test_bytedance_hr_no_stuck_long_notes()
        test_transkun_default_hop_and_clamp()
        test_muscriptor_cross_verify_keeps_soft_inner_and_rescues_pedal_reattack_and_high_pitch()
        test_ensemble_pro_preserves_short_staccato_and_high_melody()
        test_ensemble_pro_rejects_decay_ghosts_suboctave_bleed_and_stuck_end()
        test_postprocess_drops_ultra_weak_ghost_keeps_vel18()
        test_muscriptor_large_repair_keeps_large_source_tag()
    finally:
        config.save_app_settings(old_settings)

    print("PASS test_v1_piano_engines")


def test_bytedance_hr_no_cumulative_drift_and_boundary_notes() -> None:
    """校验 ByteDance HR 50% 重叠中心有效区拼接：1001 帧不导致累计漂移且 10s/20s 切边不丢音。"""
    import tempfile  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415
    from midi_ai.core.piano_engines.bytedance_hr import ByteDanceHrTranscriber  # noqa: PLC0415
    from midi_ai.core.transcription import TranscribeParams  # noqa: PLC0415

    sr = SAMPLE_RATE  # 16000
    dur_sec = 35.0
    n_samples = int(dur_sec * sr)
    wav = np.zeros(n_samples, dtype=np.float32)
    target_times = [10.0, 20.0, 30.0, 33.5]
    for t_atk in target_times:
        s0 = int(round(t_atk * sr))
        wav[s0 : min(n_samples, s0 + 160)] = 0.85

    class _Mock1001Model:
        def __call__(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            # 模拟真实 _STFT reflect pad 后每个 10s 切片输出 1001 帧
            arr = x[0].detach().cpu().numpy()
            n_frames_out = 1001
            reg_on = np.zeros((1, n_frames_out, 88), dtype=np.float32)
            reg_off = np.zeros((1, n_frames_out, 88), dtype=np.float32)
            frm = np.zeros((1, n_frames_out, 88), dtype=np.float32)
            vel = np.zeros((1, n_frames_out, 88), dtype=np.float32)
            for f in range(1, 999):
                s0 = f * 160
                if s0 + 160 <= arr.size and float(np.max(arr[s0 : s0 + 160])) > 0.5:
                    # 避免连续多帧触发多个重复 peak，仅在脉冲起点帧打峰
                    if float(np.max(arr[max(0, s0 - 160) : s0])) <= 0.5:
                        p_idx = 39  # C4 (60)
                        reg_on[0, f, p_idx] = 0.95
                        frm[0, f : min(n_frames_out, f + 12), p_idx] = 0.90
                        vel[0, max(0, f - 1) : min(n_frames_out, f + 2), p_idx] = 0.72
                        reg_off[0, min(n_frames_out - 1, f + 12), p_idx] = 0.85
            return {
                "reg_onset_output": torch.from_numpy(reg_on),
                "reg_offset_output": torch.from_numpy(reg_off),
                "frame_output": torch.from_numpy(frm),
                "velocity_output": torch.from_numpy(vel),
            }

    class _FakeMm:
        def load_bytedance_hr(self, device: str = "cpu", progress=None):
            return _Mock1001Model()

        def unload(self, _key: str) -> None:
            pass

    with tempfile.TemporaryDirectory() as td:
        td_path = pathlib.Path(td)
        wav_path = td_path / "drift35.wav"
        mid_path = td_path / "drift35.mid"
        sf.write(str(wav_path), wav, sr, subtype="FLOAT")
        engine = ByteDanceHrTranscriber(model_manager=_FakeMm())
        proj = engine.transcribe(wav_path, mid_path, TranscribeParams(device="cpu"))

    notes = sorted(proj.tracks[0].notes, key=lambda n: n.start)
    for t_exp in target_times:
        matched = [n for n in notes if abs(n.start - t_exp) <= 0.015]
        assert matched, f"t={t_exp:.2f}s 处音符丢失或漂移超 15ms：{[(round(n.start, 4), n.pitch) for n in notes]}"


def test_muscriptor_cross_verify_keeps_soft_inner_and_rescues_pedal_reattack_and_high_pitch() -> None:
    """校验 MuScriptor 双校：跨 5s 边界配对、保留柔和内声部、救回踏板重击/弱音/高音且拦截泛音鬼影。"""
    import midi_ai.core.piano_engines.muscriptor_engine as me  # noqa: PLC0415

    sr = 16000
    dur = 8.0
    t = np.arange(int(dur * sr), dtype=np.float32) / float(sr)
    wav = np.zeros_like(t)

    def _add_note(atk: float, dur_s: float, pitch: int, amp: float, with_harm: bool = True) -> None:
        s0 = int(round(atk * sr))
        s1 = min(wav.size, int(round((atk + dur_s) * sr)))
        if s1 <= s0:
            return
        seg_t = np.arange(s1 - s0, dtype=np.float32) / float(sr)
        env = np.exp(-seg_t * 4.5)
        f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        wav[s0:s1] += amp * env * np.sin(2.0 * np.pi * f0 * seg_t)
        if with_harm and f0 * 2.0 < sr * 0.45:
            wav[s0:s1] += 0.35 * amp * env * np.sin(2.0 * np.pi * (2.0 * f0) * seg_t)

    # 1) t=1.20 强低音 C3(48) + 柔和内声部 G4(67)（仅 MuScriptor 检出，不应被全频 frame_max 误杀）
    _add_note(1.20, 0.80, 48, 0.45)
    _add_note(1.20, 0.60, 67, 0.14)
    # 2) t=2.20 延续中的 C4(60) 在 t=2.45 强力踏板重击（已带延音能量，测试无明显 long jump 通道救援）
    _add_note(2.00, 0.80, 60, 0.25)
    _add_note(2.45, 0.45, 60, 0.32)
    # 3) t=3.20 真实弱音 D4(62) vel=28（仅 Transkun 检出）
    _add_note(3.20, 0.50, 62, 0.08)
    # 4) t=3.90 高音 B6(95) + 伴随强低音 C3(48)（仅 Transkun 检出）
    _add_note(3.90, 0.50, 48, 0.40)
    _add_note(3.90, 0.40, 95, 0.18, with_harm=False)
    # 5) t=4.99 跨 5.0s 边界真实音 E4(64)（MuScriptor 在 4.99s，Transkun 在 5.015s）
    _add_note(4.99, 0.50, 64, 0.30)

    mus_notes = [
        me.MidiNote(1.20, 1.90, 48, 92),
        me.MidiNote(1.20, 1.75, 67, 56),  # 柔和内声部
        me.MidiNote(2.00, 2.75, 60, 82),
        me.MidiNote(3.90, 4.35, 48, 90),
        me.MidiNote(4.99, 5.45, 64, 85),  # 跨 5.0s 边界
        me.MidiNote(6.00, 6.20, 66, 85),  # 无声学依据假错音（音频 6.0s 无声）
    ]
    ref_notes = [
        me.MidiNote(1.20, 1.90, 48, 90),
        me.MidiNote(2.00, 2.40, 60, 80),
        me.MidiNote(2.45, 2.85, 60, 82),  # 踏板重击（MuScriptor 漏）
        me.MidiNote(3.20, 3.65, 62, 28),  # 真实弱音 vel=28（MuScriptor 漏）
        me.MidiNote(3.90, 4.35, 48, 88),
        me.MidiNote(3.90, 4.25, 95, 56),  # 高音 B6（MuScriptor 漏）
        me.MidiNote(3.90, 4.20, 84, 52),  # 高音区泛音鬼影：基音 C3(48)+36 无独立能量，应拦截
        me.MidiNote(5.015, 5.45, 64, 84),  # 跨 5.0s 边界配对
    ]

    cv_notes, _stats = me.MuScriptorTranscriber._cross_verify_with_reference(mus_notes, ref_notes, wav, sr=sr)
    assert any(n.pitch == 67 and abs(n.start - 1.20) < 0.05 for n in cv_notes), f"柔和内声部 G4 不应被误杀: {cv_notes}"
    c4_reattack = [n for n in cv_notes if n.pitch == 60 and abs(n.start - 2.45) < 0.05]
    assert c4_reattack, f"踏板重击 C4(2.45s) 应被救回: {cv_notes}"
    assert any(n.pitch == 62 and abs(n.start - 3.20) < 0.05 for n in cv_notes), f"真实弱音 D4(vel=28) 应被救回: {cv_notes}"
    assert any(n.pitch == 95 and abs(n.start - 3.90) < 0.05 for n in cv_notes), f"真实高音 B6(95) 应被救回: {cv_notes}"
    assert not any(n.pitch == 66 for n in cv_notes), f"无声学支撑的错音 F#4 应被清除: {cv_notes}"
    e4_boundary = [n for n in cv_notes if n.pitch == 64 and 4.95 <= n.start <= 5.05]
    assert len(e4_boundary) == 1, f"跨 5.0s 边界的 E4 应完美配对为 1 个音符而非分裂或删重: {e4_boundary}"


def test_ensemble_pro_preserves_short_staccato_and_high_melody() -> None:
    """校验 Ensemble Pro 保留 25ms 短断奏与强低音伴奏下的真实高音旋律，并继续拦截泛音鬼影。"""
    sr = SAMPLE_RATE
    t = np.arange(2 * sr, dtype=np.float32) / float(sr)
    wav = np.zeros_like(t)

    # 0.30s: 强低音 C3(48) + 清晰高音旋律 B6(95)（仅单模型检出），无 +12 泛音(60)
    s0 = int(0.30 * sr)
    s1 = int(0.65 * sr)
    seg_t = np.arange(s1 - s0, dtype=np.float32) / float(sr)
    wav[s0:s1] += 0.45 * np.sin(2.0 * np.pi * 130.81 * seg_t)
    wav[s0:s1] += 0.16 * np.sin(2.0 * np.pi * 1975.53 * seg_t)  # B6=95

    # 1.10s: 25ms 短断奏 E4(64)
    st0 = int(1.10 * sr)
    st1 = int(1.15 * sr)
    wav[st0:st1] += 0.25 * np.sin(2.0 * np.pi * 329.63 * np.arange(st1 - st0, dtype=np.float32) / float(sr))

    p_tk = MidiProject(tracks=[MidiTrack(name="tk", notes=[
        MidiNote(0.30, 0.62, 48, 92),
        MidiNote(0.30, 0.55, 95, 40),   # 强低音伴奏下高音 B6 (vel=40)
        MidiNote(1.10, 1.125, 64, 72),  # 25ms 短断奏
    ])])
    p_bd = MidiProject(tracks=[MidiTrack(name="bd", notes=[
        MidiNote(0.30, 0.62, 48, 90),
        MidiNote(0.305, 0.50, 60, 42),  # 低音 C3 的八度泛音鬼影
    ])])
    p_ar = MidiProject(tracks=[MidiTrack(name="ar", notes=[
        MidiNote(0.302, 0.62, 48, 91),
    ])])

    fused = fuse_piano_projects(
        {"transkun": p_tk, "bytedance_hr": p_bd, "aria_amt": p_ar},
        audio_mono=wav,
        sample_rate=sr,
    )
    notes = fused.tracks[0].notes
    assert any(n.pitch == 95 for n in notes), f"强低音下的真实高音 B6 应通过分频带能量与 SNR 保留: {notes}"
    assert any(n.pitch == 64 for n in notes), f"25ms 短断奏 E4 应被保留: {notes}"
    assert not any(n.pitch == 60 for n in notes), f"八度泛音鬼影 C4 仍应被抑制: {notes}"


def test_bytedance_hr_no_stuck_long_notes() -> None:
    """校验 ByteDance HR 释键解码：frame_col 全程<0.3且无offset峰值时绝不造出跨曲卡死长音。"""
    from midi_ai.core.piano_engines.bytedance_hr import _regression_note_decode  # noqa: PLC0415

    T = 6000  # 60 秒
    reg_on = np.zeros((T, 88), dtype=np.float32)
    reg_off = np.zeros((T, 88), dtype=np.float32)
    frm = np.zeros((T, 88), dtype=np.float32)
    vel = np.zeros((T, 88), dtype=np.float32)

    # 1) 真实短瞬态（0.50s 处 C6 p=63，peak_frame=0.22 < 0.30）：必须短时值结束，绝不拉到曲尾 60s
    reg_on[50, 63] = 0.72
    frm[50:54, 63] = 0.22
    vel[49:52, 63] = 0.65

    # 2) 极低置信噪声毛刺（10.0s 处 peak_frame=0.05 < 0.12 且 onset=0.32 < 0.45）：应直接过滤
    reg_on[1000, 65] = 0.32
    frm[1000:1003, 65] = 0.05
    vel[999:1002, 65] = 0.30

    # 3) 超长未闭合帧激活（20.0s 处 frm 持续=0.80 直至 60s）：必须被 max_hold_seconds=8.0 截顶
    reg_on[2000, 40] = 0.88
    frm[2000:, 40] = 0.80
    vel[1999:2002, 40] = 0.75

    notes, _ccs = _regression_note_decode(
        {
            "reg_onset_output": reg_on,
            "reg_offset_output": reg_off,
            "frame_output": frm,
            "velocity_output": vel,
        }
    )
    assert any(n.pitch == 84 and n.duration <= 0.60 for n in notes), f"弱瞬态未在短窗正常释放: {notes}"
    assert not any(n.pitch == 86 for n in notes), f"极低置信毛刺不应输出: {notes}"
    p40 = [n for n in notes if n.pitch == 61]
    assert len(p40) == 1 and 7.5 <= p40[0].duration <= 8.2, f"超长未闭合音符应被 8s 上限截断: {p40}"
    assert all(n.duration <= 8.5 for n in notes), f"存在超长卡死音符: {notes}"


def test_transkun_default_hop_and_clamp() -> None:
    """校验 Transkun 默认步长恢复为原生 8.0s，且旧 settings 4.0s 自动迁移为 8.0s。"""
    import midi_ai.config as cfg  # noqa: PLC0415
    from midi_ai.core.transcription import TranscribeParams  # noqa: PLC0415

    assert TranscribeParams().segment_hop == 8.0
    assert cfg.DEFAULT_ADVANCED_TRANSCRIBE["segment_hop"] == 8.0
    old_settings = cfg.load_app_settings()
    try:
        cfg.update_app_settings({
            "advanced_transcribe": {
                "segment_size": 16.0,
                "segment_hop": 4.0,
                "discard_second_half": False,
            }
        })
        adv = cfg.default_advanced_transcribe_params()
        assert adv["segment_hop"] == 8.0, f"旧默认 segment_hop=4.0 应自动迁移为 8.0: {adv}"
    finally:
        cfg.save_app_settings(old_settings)


def test_ensemble_pro_rejects_decay_ghosts_suboctave_bleed_and_stuck_end() -> None:
    """校验 Ensemble Pro：拦延音衰减尾与 vel=5 鬼音、拦 f0=0 泛音倒灌、±45ms 对齐不双触发、抗单模型死键长尾。"""
    sr = SAMPLE_RATE
    t = np.arange(3 * sr, dtype=np.float32) / float(sr)
    wav = np.zeros_like(t)

    # 0.30s..1.40s：强 C5(72, 523.25Hz) 自然指数衰减（含 1046Hz 二次谐波）
    s0, s1 = int(0.30 * sr), int(1.40 * sr)
    seg_t = np.arange(s1 - s0, dtype=np.float32) / float(sr)
    env = np.exp(-seg_t * 2.5)
    wav[s0:s1] += 0.45 * env * np.sin(2.0 * np.pi * 523.251 * seg_t)
    wav[s0:s1] += 0.25 * env * np.sin(2.0 * np.pi * 1046.502 * seg_t)

    # 2.00s..2.50s：E4(64) 伴随 D4(62)
    u0, u1 = int(2.00 * sr), int(2.50 * sr)
    u_t = np.arange(u1 - u0, dtype=np.float32) / float(sr)
    wav[u0:u1] += 0.35 * np.sin(2.0 * np.pi * 329.628 * u_t)

    p_tk = MidiProject(tracks=[MidiTrack(name="tk", notes=[
        MidiNote(0.30, 1.35, 72, 86),   # 真 C5
        MidiNote(2.00, 2.45, 64, 82),   # 真 E4（跨模型 38ms 偏移共识）
    ])])
    p_bd = MidiProject(tracks=[MidiTrack(name="bd", notes=[
        MidiNote(0.305, 50.0, 72, 84),  # ByteDance 卡死长尾 50s（2 模型若另一方正常时不应被拖长）
        MidiNote(0.302, 0.90, 60, 58),  # 下八度 C4(60) 错音（f0=0 仅靠 523Hz 二次谐波）
        MidiNote(2.038, 2.46, 64, 80),  # 38ms 偏移同音，应与 Transkun 归为共识而非双触发
    ])])
    p_ar = MidiProject(tracks=[MidiTrack(name="ar", notes=[
        MidiNote(0.303, 1.32, 72, 85),  # 真 C5
        MidiNote(0.85, 1.15, 72, 5),    # Aria vel=5 弱幽灵
        MidiNote(0.95, 1.30, 72, 42),   # Aria 在 C5 衰减尾中段（能量持续下跌）的误触发重击
    ])])

    fused = fuse_piano_projects(
        {"transkun": p_tk, "bytedance_hr": p_bd, "aria_amt": p_ar},
        audio_mono=wav,
        sample_rate=sr,
    )
    notes = fused.tracks[0].notes
    c5_list = [n for n in notes if n.pitch == 72]
    assert len(c5_list) == 1, f"C5 衰减尾重击与 vel=5 鬼音应全部拦截，只留 0.30s 主音: {c5_list}"
    assert c5_list[0].duration < 2.0, f"ByteDance 50s 卡死尾音不得拖垮 C5 共识时值: {c5_list[0]}"
    assert not any(n.pitch == 60 for n in notes), f"基频 f0=0 的下八度泛音倒灌错音 C4 应被拦截: {notes}"
    e4_list = [n for n in notes if n.pitch == 64]
    assert len(e4_list) == 1, f"38ms 偏移的双模型真音 E4 应聚为 1 音而非分裂或丢失: {e4_list}"


def test_postprocess_drops_ultra_weak_ghost_keeps_vel18() -> None:
    """校验后处理清除 vel<=8 短鬼音毛刺，同时完整保留 vel=18 真实弱音。"""
    from midi_ai.core.postprocess import DEFAULT_PARAMS, process_project  # noqa: PLC0415

    proj = MidiProject(tracks=[MidiTrack(name="pno", notes=[
        MidiNote(0.20, 0.70, 60, 96),
        MidiNote(0.50, 0.75, 64, 5),   # Aria vel=5 幽灵噪点
        MidiNote(1.00, 1.40, 67, 18),  # 真实弱音 vel=18
    ])])
    out = process_project(proj, DEFAULT_PARAMS)
    pitches = [n.pitch for n in out.tracks[0].notes]
    assert 64 not in pitches, f"vel=5 短鬼音应被滤除: {out.tracks[0].notes}"
    assert 67 in pitches, f"vel=18 真实弱音应保留: {out.tracks[0].notes}"


def test_muscriptor_large_repair_keeps_large_source_tag() -> None:
    """校验 MuScriptorLargeTranscriber 健康修复空轨回退时保留 muscriptor_large 来源标签。"""
    import tempfile  # noqa: PLC0415
    import midi_ai.core.piano_engines.muscriptor_engine as me  # noqa: PLC0415
    import torch  # noqa: PLC0415

    t_axis = torch.arange(5 * 16000, dtype=torch.float32) / 16000.0
    loud_wav = (0.25 * torch.sin(2.0 * 3.1415926 * 440.0 * t_axis)).unsqueeze(0)

    def _empty_mid() -> bytes:
        p = me.MidiProject(tracks=[])
        with tempfile.TemporaryDirectory() as td:
            mp = pathlib.Path(td) / "e.mid"
            p.save(mp)
            return mp.read_bytes()

    def _healthy_mid() -> bytes:
        notes = [me.MidiNote(start=t, end=t + 0.15, pitch=60, velocity=85) for t in (0.2, 1.2, 2.2, 3.2, 4.2)]
        p = me.MidiProject(tracks=[me.MidiTrack(name="Piano", notes=notes)])
        with tempfile.TemporaryDirectory() as td:
            mp = pathlib.Path(td) / "h.mid"
            p.save(mp)
            return mp.read_bytes()

    class _MockLarge:
        def _load_wav(self, _src, _sr):
            return loud_wav

        def transcribe(self, _src, instruments=None):
            yield ("sub", 1)

        def events_to_midi_bytes(self, _ev):
            return _healthy_mid()

    repaired = me.MuScriptorLargeTranscriber._repair_unhealthy_chunks(
        _MockLarge(),
        pathlib.Path("nonexistent_large.wav"),
        _empty_mid(),
        [0.0],
        instruments=["acoustic_piano"],
    )
    assert repaired is not None and repaired.tracks
    assert repaired.tracks[0].source == "muscriptor_large", f"source 应为 muscriptor_large: {repaired.tracks[0].source}"


if __name__ == "__main__":
    main()
