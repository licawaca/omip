"""离线自检：不创建窗口，跑一条音频的完整链路。

用法（开发态）：
    .venv\\Scripts\\python.exe main.py --selftest
    .venv\\Scripts\\python.exe main.py --selftest --audio some.wav --engine aria_amt

用法（打包态）：
    omip.exe --selftest

输出：``[selftest]`` 前缀的进度行 + 一行 ``SELFTEST_RESULT {...}`` JSON。
退出码 0 = 通过（MIDI + WAV 都产出且音符数 > 0）。
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
import wave

from .config import (
    DEFAULT_SOUNDFONT,
    MODEL_DIR,
    OUTPUT_DIR,
    PACKAGE_DIR,
    PROJECT_ROOT,
    USER_DATA_DIR,
    aria_amt_weight_path,
    default_device,
    ensure_dirs,
    resolve_soundfont,
    transkun_conf_path,
    transkun_weight_path,
)
from .exceptions import MidiAiError
from .logging_setup import get_logger, setup_logging

log = get_logger("selftest")


def _synth_audio(path: pathlib.Path, seconds: float = 8.0, sr: int = 44100) -> pathlib.Path:
    """合成一段带旋律的 WAV，作为没有测试音频时的输入。"""
    import numpy as np

    # C 大调音阶上下行 + 简单和弦垫底，给转写模型可辨识的音高序列
    melody = [261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88, 523.25,
              523.25, 493.88, 440.00, 392.00, 349.23, 329.63, 293.66, 261.63]
    beat = 0.5  # 每个音 0.5 s
    total = int(seconds * sr)
    buf = np.zeros(total, dtype=np.float64)
    per = int(beat * sr)
    for i, freq in enumerate(melody):
        start = i * per
        if start >= total:
            break
        n = min(per, total - start)
        t = np.arange(n) / sr
        env = np.minimum(1.0, np.arange(n) / (0.02 * sr)) * np.exp(-2.2 * t / beat)
        buf[start:start + n] += 0.35 * env * np.sin(2 * math.pi * freq * t)
        # 低八度垫底
        buf[start:start + n] += 0.12 * env * np.sin(2 * math.pi * (freq / 2) * t)
    # 轻微淡出
    fade = int(0.05 * sr)
    if total > fade:
        buf[-fade:] *= np.linspace(1.0, 0.0, fade)
    pcm = np.clip(buf, -1.0, 1.0)
    pcm16 = (pcm * 32767).astype("<i2")
    stereo = np.repeat(pcm16[:, None], 2, axis=1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(stereo.tobytes())
    return path


def _report(tag: str, **fields: object) -> None:
    print(f"[selftest] {tag}: {json.dumps(fields, ensure_ascii=False)}", flush=True)


def run_selftest(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="MIDI AI Studio --selftest")
    parser.add_argument("--audio", default="", help="输入音频；缺省则合成 8 s 旋律")
    parser.add_argument("--out", default="", help="输出目录；缺省用临时目录")
    parser.add_argument("--engine", default="transkun",
                        choices=["transkun", "aria_amt"])
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seconds", type=float, default=8.0, help="合成音频时长")
    # main() 会把 --selftest 一起传进来，先剔掉再交给 argparse
    raw = [a for a in (list(sys.argv[1:]) if argv is None else list(argv))
           if a != "--selftest"]
    args = parser.parse_args(raw)

    from .config import patch_runtime_env

    patch_runtime_env()
    setup_logging()

    ensure_dirs()
    work = pathlib.Path(args.out) if args.out else pathlib.Path(
        __import__("tempfile").gettempdir()) / "midi_ai_selftest"
    work.mkdir(parents=True, exist_ok=True)

    _report("env", python=sys.executable, version=sys.version.split()[0],
            frozen=getattr(sys, "frozen", False), meipass=getattr(sys, "_MEIPASS", ""))
    _report("paths", project_root=str(PROJECT_ROOT), package_dir=str(PACKAGE_DIR),
            output_dir=str(OUTPUT_DIR), user_data_dir=str(USER_DATA_DIR),
            model_dir=str(MODEL_DIR))
    _report("weights", transkun=str(transkun_weight_path()),
            transkun_conf=str(transkun_conf_path()),
            aria_amt=str(aria_amt_weight_path()))
    _report("soundfont", default=str(DEFAULT_SOUNDFONT),
            resolved=str(resolve_soundfont() or ""))

    audio = pathlib.Path(args.audio) if args.audio else _synth_audio(work / "_selftest_input.wav", args.seconds)
    if not audio.is_file():
        print(f"[selftest] 输入音频不存在：{audio}", flush=True)
        return 2

    from .core.audio import decode_wav, is_pcm16_wav, probe_audio, task_work_dir
    from .core.midi_project import export_midi
    from .core.playback import MidiRenderer
    from .core.postprocess import process_project
    from .core.transcription import (
        TranscribeParams,
        get_transcriber,
        read_audio_for_transkun,
    )

    device = default_device() if args.device == "auto" else args.device
    params = TranscribeParams(device=device)

    t0 = time.time()
    try:
        info = probe_audio(audio)
        _report("probe", seconds=round(info.duration, 2), sample_rate=info.sample_rate,
                channels=info.channels)

        # 与 GUI 完全一致的输入路径：任务独占工作目录 + PCM16 WAV，
        # 由 Transcriber 内部调用 read_audio_for_transkun() 读取，
        # 因此自检失败即代表 GUI 转写链路失败（含打包态缺 ffmpeg 的场景）。
        work_dir = task_work_dir("selftest")
        wav = work_dir / "input.wav"
        if wav.exists():
            wav.unlink()
        wav = decode_wav(audio, out_path=wav)
        _report("decode", wav=str(wav), wav_bytes=wav.stat().st_size,
                pcm16=is_pcm16_wav(wav), elapsed=round(time.time() - t0, 2))

        t_read = time.time()
        fs, audio_data = read_audio_for_transkun(wav)
        import numpy as np

        _report("read", fs=fs, shape=list(audio_data.shape),
                pcm16=is_pcm16_wav(wav),
                min=round(float(np.min(audio_data)), 4),
                max=round(float(np.max(audio_data)), 4),
                absmean=round(float(np.abs(audio_data).mean()), 4),
                elapsed=round(time.time() - t_read, 2))

        raw_midi = work / f"selftest_{args.engine}_raw.mid"
        t1 = time.time()
        project = get_transcriber(args.engine).transcribe(
            wav, raw_midi, params, lambda f, s="": _report("progress", frac=round(f, 3), stage=s),
            lambda: False,
        )
        _report("transcribe", engine=args.engine, notes=project.note_count,
                tracks=project.track_count, elapsed=round(time.time() - t1, 2),
                programs=sorted({tr.program for tr in project.tracks}),
                drums=any(tr.is_drum for tr in project.tracks))

        project = process_project(project)
        midi_path = work / f"selftest_{args.engine}.mid"
        export_midi(project, midi_path)
        _report("export", midi=str(midi_path), midi_bytes=midi_path.stat().st_size,
                notes=project.note_count)

        wav_path = work / f"selftest_{args.engine}_preview.wav"
        t2 = time.time()
        MidiRenderer(resolve_soundfont()).render(midi_path, wav_path)
        _report("render", wav=str(wav_path), wav_bytes=wav_path.stat().st_size,
                elapsed=round(time.time() - t2, 2))
    except MidiAiError as exc:
        print(f"[selftest] 失败：{type(exc).__name__}: {exc}", flush=True)
        print(f"SELFTEST_RESULT {json.dumps({'ok': False, 'error': f'{type(exc).__name__}: {exc}'})}",
              flush=True)
        return 1
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        print(f"SELFTEST_RESULT {json.dumps({'ok': False, 'error': f'{type(exc).__name__}: {exc}'})}",
              flush=True)
        return 1

    ok = (midi_path.stat().st_size > 0 and wav_path.stat().st_size > 0
          and project.note_count > 0)
    result = {
        "ok": ok,
        "engine": args.engine,
        "device": device,
        "notes": project.note_count,
        "tracks": project.track_count,
        "midi": str(midi_path),
        "wav": str(wav_path),
        "elapsed": round(time.time() - t0, 2),
    }
    print(f"SELFTEST_RESULT {json.dumps(result, ensure_ascii=False)}", flush=True)
    return 0 if ok else 1


def run_gui_selftest(argv: list[str] | None = None) -> int:
    """GUI 自检：创建主窗口，验证布局分区、混音试听与时间轴同步。

    打包态验收用（交接文档 §8.3「exe 可启动，4 页面可切」）。
    缺省使用 offscreen 平台，无显示环境也能跑。
    """
    parser = argparse.ArgumentParser(prog="MIDI AI Studio --gui-selftest")
    parser.add_argument("--platform", default="offscreen", help="QT_QPA_PLATFORM")
    parser.add_argument("--audio", default="", help="可选：导入一张音频验证工作台")
    parser.add_argument("--workdir", default="", help="可选：写入 state.settings.output_dir")
    # main() 会把 --gui-selftest 一起传进来，先剔掉再交给 argparse
    raw = [a for a in (list(sys.argv[1:]) if argv is None else list(argv))
           if a != "--gui-selftest"]
    args = parser.parse_args(raw)

    import os

    os.environ.setdefault("QT_QPA_PLATFORM", args.platform)

    checks: list[dict[str, object]] = []

    def check(name: str, ok: bool, detail: object = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        print(f"[gui-selftest] {'OK  ' if ok else 'FAIL'} {name}: {detail}", flush=True)

    try:
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication, QSplitter

        from .core.audio import probe_audio
        from .core.model_manager import default_model_manager
        from .core.tasks import TaskManager
        from .gui.main_window import MainWindow
        from .gui.state import AppState

        import shutil
        import tempfile

        tmp: pathlib.Path | None = None
        window = None
        tm = None
        app = QApplication.instance() or QApplication(["MIDI AI Studio"])
        state = AppState()
        if args.workdir:
            state.settings.output_dir = args.workdir
        mm = default_model_manager()
        tm = TaskManager(model_manager=mm)
        window = MainWindow(state, tm, mm)
        window.show()
        app.processEvents()

        check("主窗口创建", True, window.windowTitle())
        count = window._stack.count()
        check("页面数量 = 4", count == 4, count)

        switched: list[int] = []
        for i in range(count):
            window._switch(i)
            app.processEvents()
            switched.append(window._stack.currentIndex())
        check("四个页面可切换", switched == [0, 1, 2, 3], switched)

        for attr in ("_workspace", "_tasks_page", "_models_page", "_settings_page"):
            check(f"页面对象 {attr}", getattr(window, attr, None) is not None)

        try:
            sf_text = window._settings_page._soundfont.text()
            check("设置页 SoundFont", bool(sf_text), sf_text)
        except Exception as exc:  # noqa: BLE001
            check("设置页 SoundFont", False, f"{type(exc).__name__}: {exc}")

        ws = window._workspace
        check("顶部全局播放栏", ws._transport is not None,
              ws._transport.__class__.__name__)
        check("顶部混音滑块连续可调",
              ws._transport._mix_slider.maximum() > 10,
              ws._transport._mix_slider.maximum())
        check("顶部主输出音量", ws._transport._master_vol is not None)
        check("顶部停止键", ws._transport._btn_stop is not None)
        check("顶部进度条", ws._transport._slider is not None)
        check("左侧乐器面板", ws._panel is not None, ws._panel.__class__.__name__)
        check("右侧原曲时间轴波形", ws._wave is not None,
              ws._wave.__class__.__name__)
        check("右侧钢琴卷帘", ws._roll is not None, ws._roll.__class__.__name__)
        splitters = ws.findChildren(QSplitter)
        check("工作台使用 QSplitter 分栏", len(splitters) >= 2,
              [s.__class__.__name__ for s in splitters])
        check("钢琴卷帘最小可视高度 >= 320",
              ws._roll.minimumHeight() >= 320, ws._roll.minimumHeight())

        if args.audio:
            info = probe_audio(pathlib.Path(args.audio))
            item = state.add_file(info)
            app.processEvents()
            panel = ws._panel
            check("导入音频后左侧文件列表", len(panel._file_rows) == 1,
                  f"{item.name} files={len(panel._file_rows)}")
            if panel._file_rows:
                # 等后台波形算完，验证异步波形链路在打包态可用
                ws._wave_loader.wait_for_all(20000)
                app.processEvents()
                peaks = ws._wave.peaks()
                n = int(getattr(peaks, "size", 0) or 0)
                check("原曲波形异步计算", n > 0, f"peaks={n}")

                from .config import resolve_soundfont
                from .core.midi_project import MidiNote, MidiProject, MidiTrack
                from .core.playback import MidiRenderer
                from .core.separation import Stem
                from .gui.state import TranscriptionResult

                tmp = pathlib.Path(tempfile.mkdtemp(prefix="gui_selftest_"))
                sf_path = resolve_soundfont()
                audio_ext = pathlib.Path(args.audio).suffix or ".wav"
                stems = []
                for i, key in enumerate(["drums", "bass", "other", "vocals"]):
                    p = tmp / f"{i}_{key}{audio_ext}"
                    shutil.copy(pathlib.Path(args.audio), p)
                    stems.append(
                        Stem(key=key, name=key, path=p, duration=20.0,
                             sample_rate=44100, channels=2)
                    )
                item.stems = stems
                notes = [MidiNote(start=0.5 + i * 0.4, end=0.8 + i * 0.4,
                                  pitch=48 + i) for i in range(12)]
                proj = MidiProject(tracks=[
                    MidiTrack(name="Piano", notes=notes),
                    MidiTrack(name="Bass", notes=[MidiNote(0.0, 2.0, 36)]),
                ])
                midi_path = tmp / "a.mid"
                proj.save(midi_path)
                render = tmp / "a.wav"
                MidiRenderer(sf_path).render(midi_path, render)
                track_paths = MidiRenderer(sf_path).render_tracks(proj, tmp / "tracks")
                result = TranscriptionResult(
                    task_id="t0", engine="transkun", source="original",
                    project=proj, midi_path=midi_path, render_path=render,
                    variant="final", raw_note_count=12, final_note_count=12,
                    track_render_paths=track_paths,
                )
                item.results = [result]
                item.selected_result_id = result.result_id
                state.file_changed.emit(0)
                app.processEvents()
                check("MIDI 结果音轨数 = 工程音轨数",
                      panel._result is not None
                      and len(panel._result.project.tracks) == 2,
                      panel._result)
                check("左侧面板已删除 MIDI 乐器行区",
                      not hasattr(panel, "_track_rows"),
                      [name for name in vars(panel) if "track" in name])
                check("分离音轨行数", len(panel._stem_rows) == 4,
                      list(panel._stem_rows))
                check("分轨 MIDI 源数量", len(ws._build_midi_sources(0)) == 2,
                      len(ws._build_midi_sources(0)))

                # ---- 混音试听语义 ----
                roles: list[list[str]] = []
                ws.playAudioRequested.connect(
                    lambda srcs, _idx: roles.append([s.role for s in srcs]))
                ws._play(0, "original")
                app.processEvents()
                check("播放原曲只发原曲源", roles and roles[-1] == ["original"], roles)
                ws._play(0, "both")
                app.processEvents()
                expect_both = ["original"] + ["midi"] * len(result.project.tracks)
                check("混音试听同时发原曲+MIDI",
                      roles and roles[-1] == expect_both, roles)
                ws._play(0, "midi")
                app.processEvents()
                expect_midi = ["midi"] * len(result.project.tracks)
                check("只听 MIDI 只发 MIDI 源",
                      roles and roles[-1] == expect_midi, roles)

                # ---- ORIG ↔ MIDI 混音滑块 ----
                ws._transport.set_mix(0.0)
                app.processEvents()
                check("混音滑块 ORIG 端", abs(window._player.mix()) < 1e-6,
                      window._player.mix())
                ws._transport.set_mix(1.0)
                app.processEvents()
                check("混音滑块 MIDI 端", abs(window._player.mix() - 1.0) < 1e-6,
                      window._player.mix())
                ws._transport.set_mix(0.5)

                # ---- 分轨音量 / 静音 / 独奏（状态存于面板，轨道行已删除）----
                srcs = ws._build_midi_sources(0)
                key0 = srcs[0].key
                key1 = srcs[1].key
                panel.set_track_state(key0, volume=0.25, index=0)
                srcs = ws._build_midi_sources(0)
                first = next(s for s in srcs if s.key == key0)
                check("分轨音量写入", abs(first.volume - 0.25) < 1e-6, first.volume)
                panel.set_track_state(key0, muted=True, index=0)
                srcs = ws._build_midi_sources(0)
                first = next(s for s in srcs if s.key == key0)
                check("分轨静音写入", first.muted, first.muted)
                panel.set_track_state(key1, solo=True, index=0)
                srcs = ws._build_midi_sources(0)
                second = next(s for s in srcs if s.key == key1)
                check("分轨独奏写入", second.solo, second.solo)
                panel.set_track_state(key0, muted=False, index=0)
                panel.set_track_state(key1, solo=False, index=0)

                # ---- 播放头与时间轴同步 ----
                ws._stop_playback()
                app.processEvents()
                ws._apply_result(item, result)
                app.processEvents()
                check("MIDI 预览绑定结果", ws._roll._canvas._project is proj)
                check("进度条总时长覆盖 MIDI",
                      ws._roll._total_seconds >= proj.duration - 0.01,
                      ws._roll._total_seconds)
                ws.set_playhead(5.0)
                app.processEvents()
                check("播放头同步到卷帘",
                      abs(ws._roll._canvas._position - 5.0) < 1e-6,
                      ws._roll._canvas._position)
                check("播放头同步到原曲波形",
                      ws._wave._playhead_sec is not None
                      and abs(ws._wave._playhead_sec - 5.0) < 0.05,
                      ws._wave._playhead_sec)

                # ---- 进度条定位 ----
                seeks: list[float] = []
                ws._roll.seekRequested.connect(lambda frac: seeks.append(frac))
                ws._roll._progress_bar.setValue(500)
                ws._roll._on_progress_released()
                app.processEvents()
                check("进度条可拖动定位",
                      bool(seeks) and abs(seeks[-1] - 0.5) < 0.01, seeks)

                # ---- 点击轨道直接定位（QTest 真实鼠标事件）----
                roll_bar = ws._roll._progress_bar
                roll_rect = roll_bar.rect()
                seeks.clear()
                QTest.mouseClick(
                    roll_bar, Qt.MouseButton.LeftButton,
                    Qt.KeyboardModifier.NoModifier,
                    QPoint(int(roll_rect.width() * 0.8), roll_rect.height() // 2))
                app.processEvents()
                check("卷帘进度条点击轨道定位",
                      bool(seeks) and abs(seeks[-1] - 0.8) < 0.12, seeks)

                wave_seeks: list[float] = []
                ws._wave.seekRequested.connect(lambda sec: wave_seeks.append(sec))
                QTest.mouseClick(
                    ws._wave, Qt.MouseButton.LeftButton,
                    Qt.KeyboardModifier.NoModifier,
                    QPoint(ws._wave.width() // 2, ws._wave.height() // 2))
                app.processEvents()
                check("原曲波形点击定位", bool(wave_seeks), wave_seeks)

                transport_seeks: list[float] = []
                ws._transport._slider.seekRequested.connect(
                    lambda frac: transport_seeks.append(frac))
                top_bar = ws._transport._slider
                top_rect = top_bar.rect()
                QTest.mouseClick(
                    top_bar, Qt.MouseButton.LeftButton,
                    Qt.KeyboardModifier.NoModifier,
                    QPoint(int(top_rect.width() * 0.1), top_rect.height() // 2))
                app.processEvents()
                check("顶部进度条点击轨道定位",
                      bool(transport_seeks) and abs(transport_seeks[-1] - 0.1) < 0.12,
                      transport_seeks)

                # ---- 分离音轨增量播放 ----
                updates: list[list[str]] = []
                ws.updateAudioRequested.connect(
                    lambda srcs, _idx: updates.append([s.role for s in srcs]))
                panel._stem_rows["drums"]["check"].setChecked(True)
                app.processEvents()
                # 顶部接管的多轨混音：勾选变化才会增量更新混音源
                ws._play_stems(0, transport_owns=True)
                app.processEvents()
                check("音轨播放开始", ws._play_mode == "stem", ws._play_mode)
                check("多轨混音由顶部接管", ws._transport_owns is True,
                      ws._transport_owns)
                panel._stem_rows["bass"]["check"].setChecked(True)
                app.processEvents()
                check("播放中勾选新音轨增量加入",
                      updates and updates[-1] == ["stem", "stem"], updates)
                panel._stem_rows["drums"]["check"].setChecked(False)
                app.processEvents()
                check("播放中取消勾选移出",
                      updates and updates[-1] == ["stem"], updates)
                # 单轨独播不碰复选框
                for _k in list(panel._stem_rows):
                    panel._stem_rows[_k]["check"].setChecked(False)
                app.processEvents()
                ws._stop_playback()
                app.processEvents()
                before_sel = list(state.files[0].selected_stems)
                ws._play_stem(0, "bass")
                app.processEvents()
                check("单轨独播不自动勾选",
                      state.files[0].selected_stems == before_sel,
                      state.files[0].selected_stems)

                # ---- 底部状态区 ----
                for attr in ("_st_instruments", "_st_notes", "_st_model",
                             "_st_range", "_st_duration", "_st_task"):
                    check(f"状态区含 {attr}", getattr(ws, attr, None) is not None)

                # ---- 跨歌曲 MIDI 归属：切歌不得串用 ----
                # 用真实鼠标点击文件行，而不是直调 _set_active：信号链断掉时
                # 直调测试仍然全绿，而用户点击依旧串用（本轮问题的根源）。
                audio_b = tmp / f"b{audio_ext}"
                shutil.copy(pathlib.Path(args.audio), audio_b)
                item_b = state.add_file(probe_audio(audio_b))
                app.processEvents()

                def _click_file_row(i: int) -> None:
                    row = panel._file_list_layout.itemAt(i).widget()
                    QTest.mouseClick(
                        row, Qt.MouseButton.LeftButton,
                        Qt.KeyboardModifier.NoModifier,
                        QPoint(row.width() // 2, row.height() // 2))
                    app.processEvents()

                _click_file_row(1)
                check("切到无 MIDI 的歌曲：卷帘清空",
                      ws._roll._canvas._project is None,
                      ws._roll._canvas._project)
                check("切到无 MIDI 的歌曲：乐器结果清空",
                      panel._result is None, panel._result)
                check("切到无 MIDI 的歌曲：结果框空态",
                      ws._result_box.count() == 1
                      and ws._result_box.itemText(0) == "（暂无 MIDI 结果）",
                      [ws._result_box.itemText(i)
                       for i in range(ws._result_box.count())])
                check("切到无 MIDI 的歌曲：BPM 禁用",
                      not ws._bpm.spin_box().isEnabled(),
                      ws._bpm.value())

                _click_file_row(0)
                check("切回有 MIDI 的歌曲：卷帘恢复",
                      ws._roll._canvas._project is proj,
                      ws._roll._canvas._project)

                for _ in range(10):
                    _click_file_row(1)
                    _click_file_row(0)
                check("A/B 连续切换 10 次不串用",
                      ws._roll._canvas._project is proj
                      and panel._result is not None
                      and len(panel._result.project.tracks) == 2,
                      (ws._roll._canvas._project is proj, panel._result))

                # B 转写完成：结果挂在 B 自己身上；当前停在 A，不得覆盖 A 的界面
                notes_b = [MidiNote(0.2 + i * 0.3, 0.45 + i * 0.3, 55 + i)
                           for i in range(8)]
                proj_b = MidiProject(tracks=[MidiTrack(name="Piano", notes=notes_b)])
                midi_b = tmp / "b.mid"
                proj_b.save(midi_b)
                render_b = tmp / "b_render.wav"
                MidiRenderer(sf_path).render(midi_b, render_b)
                result_b = TranscriptionResult(
                    task_id="tb", engine="transkun", source="original",
                    project=proj_b, midi_path=midi_b, render_path=render_b,
                    variant="final", raw_note_count=8, final_note_count=8,
                )
                item_b.results = [result_b]
                item_b.selected_result_id = result_b.result_id
                state.file_changed.emit(1)
                app.processEvents()
                check("B 后台完成不覆盖当前 A 的界面",
                      ws._roll._canvas._project is proj
                      and panel._result is not None
                      and len(panel._result.project.tracks) == 2,
                      ws._roll._canvas._project is proj)

                _click_file_row(1)
                check("切到 B：显示 B 自己的 MIDI",
                      ws._roll._canvas._project is proj_b,
                      ws._roll._canvas._project)
                check("切到 B：乐器结果来自 B",
                      panel._result is not None
                      and len(panel._result.project.tracks) == 1,
                      panel._result)
                _click_file_row(0)
                check("再切回 A：恢复 A 的 MIDI",
                      ws._roll._canvas._project is proj,
                      ws._roll._canvas._project)

                shutil.rmtree(tmp, ignore_errors=True)
        else:
            check("导入音频卡片", True, "跳过（未指定 --audio）")

        # --- 模型页：卡片三态 + 全局任务队列联动 ---
        mp = window._models_page
        check("模型页接入全局任务管理器", getattr(mp, "_tm", None) is tm)
        check("模型页显示自定义模型目录卡片栏",
              getattr(mp, "_dir_path", None) is not None and bool(mp._dir_path.text()),
              getattr(mp, "_dir_path", None) and mp._dir_path.text())
        check("模型页卡片无手动「加载」按钮",
              all(not hasattr(r, "_load_btn") for r in mp._rows.values()))

        from .config import MODEL_WEIGHT_RELATIVE, model_root_dir, model_total_size

        model_root = model_root_dir()
        for key, row in mp._rows.items():
            ok, _size = model_total_size(key)
            rel = model_root / MODEL_WEIGHT_RELATIVE[key]
            expect = "已下载" if ok else "下载模型"
            check(f"模型页 {row.label} 状态 = {expect}",
                  row._download_btn.text() == expect,
                  f"{row._download_btn.text()} @ {rel}")
            check(f"模型页 {row.label} 默认不显示进度条", row._bar.isHidden())

        check("模型页当前没有进行中的下载",
              not any(r.downloading for r in mp._rows.values()))
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        check("GUI 自检异常", False, f"{type(exc).__name__}: {exc}")
    finally:
        if window is not None:
            try:
                window._workspace._stop_playback()
            except Exception:
                pass
            try:
                window.close()
                app.processEvents()
            except Exception:
                pass
        if tm is not None:
            try:
                tm.shutdown()
            except Exception:
                pass
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)

    ok = bool(checks) and all(c["ok"] for c in checks)
    result = {"ok": ok, "platform": args.platform, "checks": checks}
    print(f"SELFTEST_GUI_RESULT {json.dumps(result, ensure_ascii=False)}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run_selftest())
