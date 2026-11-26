# -*- coding: utf-8 -*-
"""P12 回归测试：纯钢琴双旗舰（Transkun 2.0 + Aria-AMT）、先分轨再转写规则、去重复黄色提示与去黑话文案。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p12_quality_and_guards.py
"""

from __future__ import annotations

import math
import os
import pathlib
import shutil
import sys
import tempfile
from types import SimpleNamespace

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from midi_ai.app import build_application  # noqa: E402
from midi_ai.config import (  # noqa: E402
    MODEL_DOWNLOAD_SOURCES,
    default_separation_model,
    ensure_dirs,
    patch_runtime_env,
)
from midi_ai.core.aria_amt import (  # noqa: E402
    AmtEncoderDecoder,
    AmtTokenizer,
    AriaAudioTransform,
    DEFAULT_MEDIUM_DOUBLE_CONFIG,
    slice_audio_segments,
    strip_compiled_prefix,
    transcribe_waveform,
)
from midi_ai.core.audio import AudioInfo  # noqa: E402
from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.postprocess import DEFAULT_PARAMS, process_project  # noqa: E402
from midi_ai.core.separation import (  # noqa: E402
    Stem,
    allowed_transcribe_sources,
    analyze_stems_for_piano,
    mix_stems_to_wav,
    recommended_transcribe_source,
    stem_model_note,
)
from midi_ai.core.tasks import TaskManager, TaskState  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.player import AudioSource, _MIDI_GAIN_BOOST  # noqa: E402
from midi_ai.gui.state import AppState  # noqa: E402
from midi_ai.gui.widgets.transport_bar import _POPUP_LABEL_ROLE  # noqa: E402

import _models_fixture  # noqa: E402

SAMPLE = ROOT / "_research" / "test_so_sick_like.wav"
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def _make_notes(n: int, pitch: int = 60, vel: int = 80) -> list[MidiNote]:
    return [MidiNote(start=i * 0.2, end=i * 0.2 + 0.15, pitch=pitch, velocity=vel) for i in range(n)]


def test_aria_amt_core(tmp: pathlib.Path) -> None:
    # 1) 词表精确对齐官方 piano-medium-double-1.0.safetensors（3419 项）
    tok = AmtTokenizer()
    check(
        "P12-01 Aria-AMT 词表大小与关键 ID 与上游严格一致",
        tok.vocab_size == 3419
        and tok.bos_id == 0
        and tok.eos_id == 1
        and tok.pad_id == 2
        and tok.pedal_off_id == 389
        and tok.interval_start_id == 392
        and tok.interval_end_id == 3418
        and tok.onset_20s_id == 2418,
        f"vocab={tok.vocab_size}, eos={tok.eos_id}, pedal_off={tok.pedal_off_id}, 20s={tok.onset_20s_id}",
    )

    # 2) Tokenizer 往返（音符 + 延音踏板）
    sample_seq = [
        tok.bos_tok,
        ("pedal", 1), ("onset", 100),
        ("on", 60), ("onset", 100), ("vel", 70),
        ("off", 60), ("onset", 500),
        ("pedal", 0), ("onset", 900),
        tok.eos_tok,
    ]
    md = tok.detokenize(sample_seq, len_ms=1000)
    md.remove_redundant_pedals()
    mid = md.to_midi()
    check(
        "P12-02 Aria-AMT 词表反解与 CC64 延音踏板 MIDI 导出正确",
        len(md.note_msgs) == 1
        and len(md.pedal_msgs) == 2
        and any(m.type == "control_change" and m.control == 64 for m in mid.tracks[0]),
        f"notes={len(md.note_msgs)}, pedals={len(md.pedal_msgs)}",
    )

    # 3) 双分辨率 512 维 Log-Mel 特征 + 30s/10s 切片（无 ffmpeg）
    wav_31s = np.zeros(16000 * 31, dtype=np.float32)
    segs = slice_audio_segments(wav_31s)
    tr = AriaAudioTransform().eval()
    mel = tr.log_mel(segs[0].unsqueeze(0))
    check(
        "P12-03 Aria-AMT 切片与 512x3000 双分辨率 Log-Mel 形状正确",
        len(segs) == 3 and tuple(segs[0].shape) == (480000,) and tuple(mel.shape) == (1, 512, 3000),
        f"segs={len(segs)}, mel={tuple(mel.shape)}",
    )

    # 4) _orig_mod. + query/key/value -> combined_qkv 严格加载（safetensors 往返）
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    model = AmtEncoderDecoder(DEFAULT_MEDIUM_DOUBLE_CONFIG)
    raw_sd: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if k.endswith(".attn.combined_qkv.weight"):
            prefix = k[: -len("combined_qkv.weight")]
            wq, wk, wv = v.chunk(3, dim=0)
            raw_sd["_orig_mod." + prefix + "query.weight"] = wq.contiguous()
            raw_sd["_orig_mod." + prefix + "key.weight"] = wk.contiguous()
            raw_sd["_orig_mod." + prefix + "value.weight"] = wv.contiguous()
        else:
            raw_sd["_orig_mod." + k] = v.contiguous()
    st_path = tmp / "mini_aria.safetensors"
    save_file(raw_sd, str(st_path))
    loaded = strip_compiled_prefix(load_file(str(st_path), device="cpu"))
    model2 = AmtEncoderDecoder(DEFAULT_MEDIUM_DOUBLE_CONFIG)
    incompat = model2.load_state_dict(loaded, strict=True)
    check(
        "P12-04 Aria-AMT safetensors 含 _orig_mod. 与分离 QKV 严格加载无误（168 张量）",
        len(raw_sd) == 168 and not incompat.missing_keys and not incompat.unexpected_keys,
        f"keys={len(raw_sd)}",
    )

    # 5) 进程内 CPU 短解码闭环
    out_mid = transcribe_waveform(np.zeros(16000 * 2, dtype=np.float32), model2.eval(), max_tokens_per_chunk=12)
    check(
        "P12-05 Aria-AMT 进程内 CPU 推理闭环输出合法 mido.MidiFile",
        len(out_mid.tracks) == 1,
        f"tracks={len(out_mid.tracks)}",
    )

    # 6) 下载源优先国内 hf-mirror 双镜像
    urls = MODEL_DOWNLOAD_SOURCES["aria_amt"]["urls"]
    check(
        "P12-06 Aria-AMT 下载源配置了 hf-mirror 双国内镜像优先",
        len(urls) >= 2 and all("hf-mirror.com" in u for u in urls[:2]),
        str(urls[:2]),
    )


def test_postprocess_and_piano_stems(tmp: pathlib.Path) -> None:
    # 1) 钢琴弱音不被后处理误删
    soft_notes = [MidiNote(start=i * 0.5, end=i * 0.5 + 0.35, pitch=60 + (i % 12), velocity=18) for i in range(40)]
    soft_proj = MidiProject(tracks=[MidiTrack(name="Piano", notes=soft_notes, program=0)])
    soft_out = process_project(soft_proj, DEFAULT_PARAMS)
    check("P12-07 钢琴弱音（vel=18）后处理零误删", soft_out.note_count == 40, f"{soft_out.note_count}/40")

    def _fake_stems(rms_dict: dict[str, float]) -> list[Stem]:
        out = []
        for k, rms in rms_dict.items():
            p = tmp / f"{k}.wav"
            if not p.exists():
                sf.write(str(p), np.zeros((4410, 2), dtype=np.float32), 44100, subtype="PCM_16")
            out.append(Stem(key=k, name=k, path=p, duration=0.1, sample_rate=44100, channels=2, peak_rms=rms))
        return out

    # 2) 纯钢琴 & 几乎无声钢琴轨 → 自动推荐 piano+other，且文案绝不含「能量」黑话
    stems_solo = _fake_stems({
        "drums": 0.00007, "bass": 0.00117, "vocals": 0.00036,
        "guitar": 0.00011, "piano": 0.09049, "other": 0.03668,
    })
    d_solo = analyze_stems_for_piano(stems_solo)
    check(
        "P12-08 纯钢琴 6 轨识别为 solo_piano 并自动推荐 piano+other（无「能量」黑话）",
        d_solo.kind == "solo_piano"
        and d_solo.recommended_source == "piano+other"
        and "能量" not in d_solo.summary,
        d_solo.summary,
    )

    stems_empty = _fake_stems({
        "drums": 0.1456, "bass": 0.0499, "vocals": 0.0586,
        "guitar": 0.0280, "piano": 0.0215, "other": 0.0095,
    })
    d_empty = analyze_stems_for_piano(stems_empty)
    check(
        "P12-09 几乎无声的钢琴轨识别为 piano_empty 并自动推荐 piano+other（无「能量」黑话）",
        d_empty.kind == "piano_empty"
        and d_empty.recommended_source == "piano+other"
        and "能量" not in d_empty.summary,
        d_empty.summary,
    )

    stems_mix = _fake_stems({
        "drums": 0.06, "bass": 0.05, "vocals": 0.08,
        "guitar": 0.02, "piano": 0.07, "other": 0.04,
    })
    d_mix = analyze_stems_for_piano(stems_mix)
    check(
        "P12-10 带人声/乐队的钢琴曲默认选 piano 且提示可切换 piano+other（无「能量」）",
        d_mix.kind == "piano_leaked_mixed"
        and d_mix.recommended_source == "piano"
        and "能量" not in d_mix.summary,
        d_mix.summary,
    )

    # 3) 转写来源权限规则：未分轨禁止、6 轨仅 piano/piano+other、4 轨仅 other
    stems_4s = _fake_stems({"drums": 0.1, "bass": 0.1, "other": 0.1, "vocals": 0.1})
    check(
        "P12-11 转写允许来源规则严格生效（空 / 6 轨 / 4 轨）",
        allowed_transcribe_sources([]) == []
        and allowed_transcribe_sources(stems_mix) == ["piano", "piano+other"]
        and allowed_transcribe_sources(stems_4s) == ["other"]
        and recommended_transcribe_source(stems_solo) == "piano+other"
        and recommended_transcribe_source(stems_mix) == "piano"
        and recommended_transcribe_source(stems_4s) == "other",
        f"6s={allowed_transcribe_sources(stems_mix)}, 4s={allowed_transcribe_sources(stems_4s)}",
    )

    # 4) 所有 stem_model_note 场景文案均不含「能量」
    all_notes = [
        stem_model_note("demucs_6s", None),
        stem_model_note("demucs", None),
        stem_model_note("demucs_ft", None),
        stem_model_note("demucs_6s", stems_solo),
        stem_model_note("demucs_6s", stems_empty),
        stem_model_note("demucs_6s", stems_mix),
        stem_model_note("demucs", stems_4s),
    ]
    check(
        "P12-12 全部分离提示文案均为大白话（绝无「能量」字样）",
        all("能量" not in t for t in all_notes),
        str(all_notes),
    )

    # 5) mix_stems_to_wav 无 ffmpeg 正确叠加且防削波
    t = np.linspace(0, 0.2, 8820, dtype=np.float32)
    a = np.stack([0.6 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1)
    b = np.stack([0.6 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1)
    pa, pb, pmix = tmp / "mix_a.wav", tmp / "mix_b.wav", tmp / "mix_out.wav"
    sf.write(str(pa), a, 44100, subtype="PCM_16")
    sf.write(str(pb), b, 44100, subtype="PCM_16")
    mix_stems_to_wav([pa, pb], pmix)
    out_arr, out_sr = sf.read(str(pmix), dtype="float32")
    check(
        "P12-13 mix_stems_to_wav 无 ffmpeg 正确叠加且防削波",
        out_sr == 44100 and out_arr.shape == a.shape and 0.95 <= float(np.max(np.abs(out_arr))) <= 1.0,
        f"sr={out_sr}, peak={float(np.max(np.abs(out_arr))):.4f}",
    )


def test_gui_and_workflow(tmp: pathlib.Path) -> None:
    ensure_dirs()
    patch_runtime_env()
    app = build_application([sys.argv[0]])
    model_tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p12_models_"))
    backup = _models_fixture.install(model_tmp)
    win = None
    try:
        state = AppState()
        tm = TaskManager(model_manager=default_model_manager())
        win = MainWindow(state, tm, default_model_manager())
        ws = win._workspace
        tb = ws._transport
        win.show()
        app.processEvents()

        # 1) 顶部下拉框：仅双钢琴旗舰、无 123 编号、展开含显存/CPU 内存、窗口最小宽 <= 1024
        keys = [tb._engine_box.itemData(i) for i in range(tb._engine_box.count())]
        labels = [tb._engine_box.itemText(i) for i in range(tb._engine_box.count())]
        popups = [tb._engine_box.itemData(i, _POPUP_LABEL_ROLE) for i in range(tb._engine_box.count())]
        check(
            "P12-14 顶部模型下拉仅保留双钢琴旗舰且展开项标注显存与 CPU 内存（无 123 编号）",
            keys == ["transkun", "aria_amt"]
            and all("显存" in str(p) and "CPU 内存" in str(p) for p in popups)
            and all(not s.startswith(("1.", "2.", "3.")) for s in labels),
            f"keys={keys}, labels={labels}, popups={popups}",
        )
        min_w = win.minimumSizeHint().width()
        check("P12-15 主窗口最小宽度 <= 1024px 且保留方案 A 矢量字标",
              min_w <= 1024
              and getattr(win, "_brand_wordmark", None) is not None
              and win._brand_wordmark.accessibleName() == "omip",
              f"min_w={min_w}")

        # 2) 多轨 MIDI 播放增益按 1/sqrt(N) 缩放防爆音
        player = win._player
        wav = tmp / "tone.wav"
        shutil.copy2(SAMPLE, wav)
        single = [AudioSource(str(wav), "midi", key="t0")]
        player.set_sources(single)
        g1 = player._gain_for(single[0])
        nine = [AudioSource(str(wav), "midi", key=f"t{i}") for i in range(9)]
        player.set_sources(nine)
        g9 = player._gain_for(nine[0])
        want_g9 = min(1.0, _MIDI_GAIN_BOOST / math.sqrt(9.0))
        check("P12-16 播放增益等功率余量正常", g1 > g9 and abs(g9 - want_g9) < 1e-4)
        player.clear()

        # 3) 默认分离模型 = demucs_6s；导入新曲未分轨前来源框显示「请先分离音轨」（无原曲选项）
        song = tmp / "inochi.wav"
        shutil.copy2(SAMPLE, song)
        item = state.add_file(AudioInfo(path=str(song), duration=20.0, sample_rate=44100, channels=2))
        app.processEvents()
        init_src_texts = [ws._panel._source_box.itemText(i) for i in range(ws._panel._source_box.count())]
        init_src_keys = [ws._panel._source_box.itemData(i) for i in range(ws._panel._source_box.count())]
        check(
            "P12-17 未分轨时来源框为「请先分离音轨」，禁止原曲直转",
            default_separation_model() == "demucs_6s"
            and init_src_texts == ["请先分离音轨"]
            and "original" not in init_src_keys,
            f"texts={init_src_texts}, keys={init_src_keys}",
        )

        # 4) 未分轨点「开始转写」→ 弹窗提示「请先分离音轨」且点「立即分离音轨」自动拉起分离
        prompts: list[tuple[str, str, str]] = []
        sep_triggered: list[int] = []
        orig_sep = ws._start_separate
        ws._start_separate = lambda idx: sep_triggered.append(idx)  # type: ignore[method-assign]
        try:
            ws.set_confirm_hook(lambda t, msg, ok: prompts.append((t, msg, ok)) or False)
            ws._start_transcribe(0)
            check(
                "P12-18a 未分轨点转写弹窗取消时不启动分离也不提交转写",
                len(prompts) == 1 and prompts[0][0] == "请先分离音轨" and prompts[0][2] == "立即分离音轨" and sep_triggered == [],
                str(prompts),
            )
            prompts.clear()
            ws.set_confirm_hook(lambda t, msg, ok: prompts.append((t, msg, ok)) or True)
            ws._start_transcribe(0)
            check(
                "P12-18b 未分轨点转写点「立即分离音轨」自动发起分离",
                len(prompts) == 1 and sep_triggered == [0],
                f"sep_triggered={sep_triggered}",
            )
        finally:
            ws._start_separate = orig_sep  # type: ignore[method-assign]
            ws.set_confirm_hook(None)

        # 5) 6 轨分离（纯钢琴）：自动选 piano+other、来源框仅 2 项、无截断黄色重复提示、下方 6 条轨完整保留
        stems_solo = []
        rms_solo = {
            "drums": 0.0001, "bass": 0.001, "other": 0.036,
            "vocals": 0.0003, "guitar": 0.0001, "piano": 0.090,
        }
        for k, rms in rms_solo.items():
            p = tmp / f"solo_{k}.wav"
            shutil.copy2(SAMPLE, p)
            stems_solo.append(Stem(key=k, name=k, path=p, duration=20.0, sample_rate=44100, channels=2, peak_rms=rms))
        item.stems = stems_solo

        fake_task_6s = SimpleNamespace(
            id="t_solo_sep",
            kind="separate",
            state=TaskState.DONE,
            progress=1.0,
            stage="分离完成",
            meta={"song_id": item.song_id, "sep_model": "demucs_6s"},
            result={"stems": stems_solo, "sep_model": "demucs_6s"},
            error="",
        )
        ws._task_index[fake_task_6s.id] = 0
        ws._task_items[fake_task_6s.id] = item
        orig_get = tm.get
        tm.get = lambda tid: fake_task_6s if tid == fake_task_6s.id else orig_get(tid)  # type: ignore[method-assign]
        try:
            ws._on_task_finished(fake_task_6s.id)
            app.processEvents()
        finally:
            tm.get = orig_get  # type: ignore[method-assign]

        src_keys_6s = [ws._panel._source_box.itemData(i) for i in range(ws._panel._source_box.count())]
        status_text = ws._panel._status.text()
        status_obj = ws._panel._status.objectName()
        note_text = ws._panel._stem_note.text()
        check(
            "P12-19 6 轨纯钢琴分离后自动选 piano+other，来源框仅含 piano/piano+other，下方保留 6 轨",
            item.selected_source == "piano+other"
            and src_keys_6s == ["piano", "piano+other"]
            and len(ws._panel.stem_rows()) == 6,
            f"selected={item.selected_source}, box={src_keys_6s}, rows={len(ws._panel.stem_rows())}",
        )
        check(
            "P12-20 去掉重复截断的黄色提示，只在下方自动换行展示大白话（零「能量」）",
            status_obj != "warning"
            and status_text == "分离完成"
            and ws._panel._stem_note.wordWrap()
            and "钢琴+其他" in note_text
            and "能量" not in note_text,
            f"status=({status_obj}, {status_text!r}), note={note_text!r}",
        )

        # 6) 4 轨分离：来源框仅保留 other，下方保留 4 轨
        stems_4s = [s for s in stems_solo if s.key in ("drums", "bass", "other", "vocals")]
        item.stems = stems_4s
        fake_task_4s = SimpleNamespace(
            id="t_4s_sep",
            kind="separate",
            state=TaskState.DONE,
            progress=1.0,
            stage="分离完成",
            meta={"song_id": item.song_id, "sep_model": "demucs"},
            result={"stems": stems_4s, "sep_model": "demucs"},
            error="",
        )
        ws._task_index[fake_task_4s.id] = 0
        ws._task_items[fake_task_4s.id] = item
        orig_get2 = tm.get
        tm.get = lambda tid: fake_task_4s if tid == fake_task_4s.id else orig_get2(tid)  # type: ignore[method-assign]
        try:
            ws._on_task_finished(fake_task_4s.id)
            app.processEvents()
        finally:
            tm.get = orig_get2  # type: ignore[method-assign]

        src_keys_4s = [ws._panel._source_box.itemData(i) for i in range(ws._panel._source_box.count())]
        check(
            "P12-21 4 轨分离后自动选 other，来源框仅含 other，下方保留 4 轨",
            item.selected_source == "other"
            and src_keys_4s == ["other"]
            and len(ws._panel.stem_rows()) == 4,
            f"selected={item.selected_source}, box={src_keys_4s}, rows={len(ws._panel.stem_rows())}",
        )
    finally:
        if win is not None:
            win._player.stop()
            win.close()
        tm.shutdown()
        _models_fixture.restore(backup)
        shutil.rmtree(model_tmp, ignore_errors=True)


def main() -> int:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_p12_"))
    try:
        test_aria_amt_core(tmp)
        test_postprocess_and_piano_stems(tmp)
        test_gui_and_workflow(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    print(f"\nP12 钢琴双旗舰与交互回归：{passed}/{total} PASS")
    if passed < total:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
