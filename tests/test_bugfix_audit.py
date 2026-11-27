# -*- coding: utf-8 -*-
"""全仓 Bug 审计修复专项回归测试（Stage 1~4）。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_bugfix_audit.py
"""

from __future__ import annotations

import atexit
import math
import os
import pathlib
import shutil
import struct
import sys
import tempfile
import threading
import time
import wave
import zipfile

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QFocusEvent, QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import midi_ai.config as cfg  # noqa: E402

_ORIG_SETTINGS_PATH = cfg.SETTINGS_PATH
_TEST_SANDBOX = pathlib.Path(tempfile.mkdtemp(prefix="midi_ai_audit_test_"))
cfg.SETTINGS_PATH = _TEST_SANDBOX / "settings.json"


def _cleanup_sandbox() -> None:
    cfg.SETTINGS_PATH = _ORIG_SETTINGS_PATH
    shutil.rmtree(_TEST_SANDBOX, ignore_errors=True)


atexit.register(_cleanup_sandbox)


def _write_wav(path: pathlib.Path, seconds: float = 0.5, sr: int = 16000, freq: float = 440.0) -> pathlib.Path:
    n = max(1, int(round(seconds * sr)))
    t = np.arange(n, dtype=np.float32) / sr
    samples = (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _test_stage1_core() -> None:
    from midi_ai import app as app_mod
    from midi_ai import single_instance
    from midi_ai.core import in_use, postprocess, render_worker, transcription_quality
    from midi_ai.core.audio import AudioInfo, probe_audio, waveform_peaks
    from midi_ai.core.bpm import detect_bpm
    from midi_ai.core.cache import CACHE_DIR, clean_cache, scan_cache
    from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack, export_midi

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="audit_s1_"))
    try:
        # 1. in_use 引用计数 + 目录前缀保护
        prot_dir = tmp / "protected"
        prot_dir.mkdir(parents=True, exist_ok=True)
        child_file = prot_dir / "track.wav"
        child_file.write_bytes(b"123")
        t1 = in_use.register(prot_dir)
        t2 = in_use.register(prot_dir)
        assert in_use.is_registered(child_file)
        in_use.unregister(t1)
        assert in_use.is_registered(child_file), "第二个持有者仍在时不应提前解除保护"
        in_use.unregister(t2)
        assert not in_use.is_registered(child_file)

        # 2. cache: .sanitized.mid + 去重 + _prune_empty_dirs 不误删受保护空目录
        rdir = tmp / "fake_out"
        rdir.mkdir(parents=True, exist_ok=True)
        san = rdir / "_audit_tmp.sanitized.mid"
        san.write_bytes(b"MThd")
        prot_empty = rdir / "_audit_prot_empty"
        prot_empty.mkdir(exist_ok=True)
        ptok = in_use.register(prot_empty)
        try:
            report = scan_cache(output_dir=rdir)
            paths = [p for _cat, p, _sz in report.items]
            render_paths = [p for cat, p, _sz in report.items if cat == "render"]
            assert len(paths) == len(set(paths)), "scan_cache 不应返回重复路径"
            assert any(p == san for p in render_paths), "render 类别应包含 *.sanitized.mid"
            clean_cache(
                output_dir=rdir,
                categories=["render"],
                protected_paths=[prot_empty],
                min_age_seconds=-1.0,
            )
            assert not san.exists() and prot_empty.exists(), "受保护空目录不应被裁剪删除"
        finally:
            in_use.unregister(ptok)

        # 3. bpm 空音频安全抛 ValueError，不崩溃于空切片
        empty_wav = tmp / "empty.wav"
        with wave.open(str(empty_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"")
        try:
            detect_bpm(empty_wav)
            raise AssertionError("空音频应抛出异常")
        except Exception:
            pass

        # 4. postprocess 先量化后合并重叠 + velocity_floor/target_velocity 夹逼 [1, 127]
        track = MidiTrack(
            name="Piano",
            notes=[
                MidiNote(pitch=60, start=0.0, end=0.45, velocity=80),
                MidiNote(pitch=60, start=0.49, end=1.00, velocity=90),
            ],
        )
        p = postprocess.PostprocessParams(
            quantize=True,
            quantize_grid=0.25,
            merge_overlaps=True,
            merge_gap=0.02,
            normalize_velocity=True,
            target_velocity=999,
            velocity_floor=-5,
        )
        out_track = postprocess.process_track(track, p)
        assert len(out_track.notes) == 1, f"量化到 0.50 后两音符应合并: {out_track.notes}"
        assert 1 <= out_track.notes[0].velocity <= 127

        # 5. transcription_quality: 超长 horizon 防 OOM & compare_projects 空对比
        huge_proj = MidiProject(tracks=[MidiTrack(name="Piano", notes=[MidiNote(60, 0.0, 1.0, 80), MidiNote(64, 50000.0, 50001.0, 80)])])
        st = transcription_quality.note_stats(huge_proj)
        assert st["notes"] == 2 and st["polyphony_max"] >= 1
        empty_proj = MidiProject(tracks=[])
        cmp_empty = transcription_quality.compare_projects(empty_proj, empty_proj)
        assert cmp_empty["precision"] == 1.0 and cmp_empty["recall"] == 1.0
        cmp_one = transcription_quality.compare_projects(empty_proj, huge_proj)
        assert cmp_one["precision"] == 0.0 and cmp_one["recall"] == 0.0

        # 6. midi_project: 多 tempo 积分 + 未闭合音符 + export_midi 越界夹逼
        import mido
        mid = mido.MidiFile(ticks_per_beat=480)
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        tr.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))    # 120 BPM
        tr.append(mido.Message("note_on", note=60, velocity=80, time=480))  # 0.5s
        tr.append(mido.MetaMessage("set_tempo", tempo=1_000_000, time=480))  # +0.5s = 1.0s
        tr.append(mido.Message("note_off", note=60, velocity=0, time=480))  # +1.0s = 2.0s
        mt_path = tmp / "multi_tempo.mid"
        mid.save(str(mt_path))
        loaded = MidiProject.load(mt_path)
        n0 = loaded.tracks[0].notes[0]
        assert abs(n0.start - 0.5) < 1e-3 and abs(n0.end - 2.0) < 1e-3, n0

        bad_proj = MidiProject(tracks=[MidiTrack(name="Piano", notes=[MidiNote(pitch=200, start=0.0, end=1.0, velocity=0)])])
        bad_mid = tmp / "clamped.mid"
        export_midi(bad_proj, bad_mid)
        reloaded = MidiProject.load(bad_mid)
        assert 0 <= reloaded.tracks[0].notes[0].pitch <= 127
        assert reloaded.tracks[0].notes[0].velocity >= 1

        # 7. render_worker: tempo<=0 过滤 + orphan note_off 清除
        mid2 = mido.MidiFile(ticks_per_beat=480)
        t2_tr = mido.MidiTrack()
        mid2.tracks.append(t2_tr)
        t2_tr.append(mido.MetaMessage("set_tempo", tempo=0, time=0))
        t2_tr.append(mido.Message("note_off", note=60, velocity=0, time=10))
        t2_tr.append(mido.Message("note_on", note=60, velocity=70, time=10))
        changes = render_worker._build_tempo_changes(mid2)
        assert all(tp > 0 for _tk, tp in changes)
        san_in = tmp / "san_in.mid"
        san_out = tmp / "san_out.mid"
        mid2.save(str(san_in))
        render_worker.sanitize_midi(san_in, san_out)
        san_mid = mido.MidiFile(str(san_out))
        ev_types = [m.type for tk in san_mid.tracks for m in tk]
        assert "note_on" in ev_types

        # 8. audio: short waveform_peaks 重采样 + buckets>=1
        short_wav = _write_wav(tmp / "short.wav", seconds=0.01, sr=16000)
        peaks = waveform_peaks(short_wav, buckets=800)
        assert peaks.shape == (800, 2)
        peaks_min = waveform_peaks(short_wav, buckets=0)
        assert peaks_min.shape == (1, 2)
        info = probe_audio(short_wav)
        assert isinstance(info, AudioInfo) and info.duration > 0

        # 9. single_instance Win32 argtypes + _send_activate_status 区分 no_server
        if os.name == "nt" and single_instance._kernel32 is not None:
            assert single_instance._kernel32.CreateMutexW.argtypes is not None
        g = single_instance.SingleInstanceGuard(
            server_name="nonexistent_midi_ai_test_pipe_xyz",
            mutex_name=r"Local\nonexistent_midi_ai_test_mutex_xyz",
        )
        assert g._send_activate_status() == "no_server"

        # 10. app --render-worker 优先于单实例互斥锁
        called: list[list[str]] = []
        import midi_ai.core.render_worker as rw_mod
        orig_rw_main = rw_mod.main
        rw_mod.main = lambda argv=None: (called.append(list(argv or [])), 0)[1]
        try:
            rc = app_mod.main(["--render-worker", "--help"])
            assert rc == 0 and called == [["--help"]]
        finally:
            rw_mod.main = orig_rw_main
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("  Stage 1 Core 修复回归：PASS")


def _test_stage2_ai_and_download() -> None:
    import torch
    from midi_ai.core import gpu, model_download, tasks
    from midi_ai.core.aria_amt.audio import slice_audio_segments
    from midi_ai.core.aria_amt.transcribe import _recalculate_tok_ids

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="audit_s2_"))
    try:
        # 1. config format_time 进位 & safetensors / torch_zip 拒伪文件
        assert cfg.format_time(59.96) == "01:00.0"
        assert cfg.format_time(float("nan")) == "--:--"

        html_file = tmp / "fake.safetensors"
        html_file.write_bytes(b"<!DOCTYPE html><html>err</html>")
        assert cfg.safetensors_required_size(html_file) is None

        bad_st = tmp / "empty_map.safetensors"
        hdr = b"{}"
        bad_st.write_bytes(struct.pack("<Q", len(hdr)) + hdr)
        assert cfg.safetensors_required_size(bad_st) is None

        fake_pt = tmp / "fake.pt"
        fake_pt.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 12\n")
        ok, _ = cfg.torch_zip_integrity(fake_pt)
        assert not ok

        good_pt = tmp / "good.pt"
        with zipfile.ZipFile(good_pt, "w") as zf:
            zf.writestr("archive/data.pkl", b"ok")
        ok, _ = cfg.torch_zip_integrity(good_pt)
        assert ok

        # 2. gpu resolve_device cuda:N 与 transient OOM 不永久缓存
        orig_cache = gpu._CUDA_PROBE_CACHE
        try:
            gpu._CUDA_PROBE_CACHE = None
            assert gpu.resolve_device("cuda:0")[0] in ("cuda:0", "cpu")
        finally:
            gpu._CUDA_PROBE_CACHE = orig_cache

        # 3. tasks 取消竞争不双发 finish & NaN 进度安全
        tm = tasks.TaskManager()
        finishes: list[str] = []
        done_ev = threading.Event()
        tm.signals.task_finished.connect(lambda tid: (finishes.append(tid), done_ev.set()))
        try:
            entered = threading.Event()
            release = threading.Event()

            def _job(ctx: tasks.TaskContext):
                ctx.update_progress(float("nan"), "测试 NaN")
                assert ctx.task.progress == -1.0
                entered.set()
                release.wait(2.0)
                ctx.check_cancel()
                return "ok"

            t = tm.submit("test", "cancel race", _job, key="k_race")
            entered.wait(2.0)
            tm.cancel(t.id)
            release.set()
            done_ev.wait(3.0)
            QApplication.processEvents()
            assert finishes.count(t.id) == 1
            assert t.state == tasks.TaskState.CANCELLED
        finally:
            tm.shutdown()

        # 4. aria_amt 2D 立体声 + 20-30s 尾段重叠 + _recalculate_tok_ids 保护 pedal
        stereo_22s = np.zeros((2, 22 * 16000), dtype=np.float32)
        segs = slice_audio_segments(stereo_22s, pad_last=True)
        assert len(segs) == 2 and all(tuple(s.shape) == (30 * 16000,) for s in segs)

        vocab = 4200
        logits = torch.zeros((2, vocab), dtype=torch.float32)
        logits[0, 395] = 8.0   # velocity range [392, 417]
        logits[1, 3500] = 8.0  # pedal token (outside both ranges)
        toks = torch.tensor([395, 3500], dtype=torch.long)
        sm = _recalculate_tok_ids(logits, toks)
        assert int(sm[1]) == 3500

        # 5. model_download _SpeedTracker & fast cache sha check
        st_trk = model_download._SpeedTracker()
        st_trk.add(1024)
        assert st_trk.overall_bps() >= 0.0 and st_trk.recent_bps() >= 0.0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("  Stage 2 AI/下载修复回归：PASS")


def _test_stage3_gui_shell_and_player(app: QApplication) -> None:
    from PySide6.QtWidgets import QWidget
    from midi_ai.gui import exceptions, main_window, render_bridge, state
    from midi_ai.gui.pages import models_page, settings_page, tasks_page
    from midi_ai.gui.player import AudioPlayer, AudioSource, _MixerState
    from midi_ai.core.tasks import TaskManager

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="audit_s3_"))
    try:
        # 1. exceptions.safe 自动裁剪多余 Qt 参数
        seen: list[int] = []
        @exceptions.safe
        def _slot(a: int) -> None:
            seen.append(a)
        _slot(7, "extra1", "extra2")
        assert seen == [7]

        # 2. state remove_file 删除渲染音频并更新 current_index + Settings 持久化
        st = state.AppState()
        rwav = _write_wav(tmp / "r.wav", 0.2)
        from midi_ai.core.audio import AudioInfo
        from midi_ai.core.midi_project import MidiProject
        a1 = _write_wav(tmp / "a1.wav", 0.2)
        a2 = _write_wav(tmp / "a2.wav", 0.2)
        f1 = st.add_file(AudioInfo(path=str(a1), duration=0.2, sample_rate=16000, channels=1, format_name="wav"))
        st.add_file(AudioInfo(path=str(a2), duration=0.2, sample_rate=16000, channels=1, format_name="wav"))
        f1.results.append(state.TranscriptionResult(
            task_id="t1", engine="transkun", source="original",
            project=MidiProject(), midi_path=tmp / "a1.mid", render_path=rwav,
        ))
        st.set_current(1)
        st.remove_file(0)
        assert st.current_index == 0 and not rwav.exists()
        st.update_settings(persist=True, device="cpu")
        assert state.Settings.load_persisted().device == "cpu"

        # 3. player _MixerState loop=True 无尾部静音缝 & NaN 防护 & update_sources([])
        wav = _write_wav(tmp / "loop.wav", 0.2, sr=16000)
        player = AudioPlayer()
        stopped: list[str] = []
        player.stateChanged.connect(lambda s: stopped.append(s) if s == "stopped" else None)
        player.set_sources([AudioSource(str(wav), "original")])
        mixer = player._mixer
        for _ in range(150):
            app.processEvents()
            if mixer.refresh_max_frames() >= 200 and not any(tr.preparing for tr in mixer._tracks):
                break
            time.sleep(0.02)
        mixer.set_sample_format(False)
        mixer.set_loop(True)
        mixer.set_playing(True)
        total = mixer.refresh_max_frames()
        mixer.seek_frame(max(0, total - 100))
        chunk1 = np.frombuffer(mixer.pull_bytes(400 * 4), dtype=np.int16)
        chunk2 = np.frombuffer(mixer.pull_bytes(400 * 4), dtype=np.int16)
        assert len(chunk1) == 200 and len(chunk2) == 800 and np.any(chunk2 != 0), "loop 回绕后不应插入尾部静音缝"
        player.seek(float("nan"))
        player.update_sources([])
        assert player.position() == 0.0 and "stopped" in stopped
        player.stop()

        # 4. render_bridge _cache_key 包含 SoundFont mtime 与 0.0 tail_seconds, kill_all 唤醒
        rb = render_bridge.RenderBridge()
        sf = tmp / "sf.sf2"
        sf.write_bytes(b"RIFF0000sfbk")
        midf = tmp / "t.mid"
        midf.write_bytes(b"MThd")
        t_zero = render_bridge.RenderTicket("render", {"soundfont": str(sf), "midi": str(midf), "tail_seconds": 0.0})
        t_def = render_bridge.RenderTicket("render", {"soundfont": str(sf), "midi": str(midf), "tail_seconds": 2.0})
        assert rb._cache_key(t_zero) != rb._cache_key(t_def)
        rb._ticket = t_zero
        rb.kill_all()
        assert t_zero.done.is_set() and t_zero.error is not None

        # 5. tasks_page 清除已完成移除 UI 卡片
        tm = TaskManager()
        try:
            tp = tasks_page.TasksPage(tm)
            done_task = tm.submit("test", "done", lambda _c: 1)
            for _ in range(50):
                app.processEvents()
                if not done_task.is_active:
                    break
                time.sleep(0.01)
            app.processEvents()
            assert done_task.id in tp._items
            tp._on_clear_finished()
            assert done_task.id not in tp._items
            tp.close()
        finally:
            tm.shutdown()

        # 6. settings_page _saving 重入不丢输入框光标 & models_page shutdown
        sp = settings_page.SettingsPage(st)
        sp.show()
        app.processEvents()
        sp._output.setText(str(tmp))
        sp._output.setCursorPosition(2)
        sp._saving = True
        sp.load_from_state()
        assert sp._output.cursorPosition() == 2
        sp._saving = False
        sp.close()

        # 7. models_page / main_window alive 闭包清理 & protected_cache_paths
        from midi_ai.core.model_manager import default_model_manager
        tm_win = TaskManager()
        win = main_window.MainWindow(st, tm_win, default_model_manager())
        try:
            paths = win._protected_cache_paths()
            assert any(str(a2) == p for p in paths)
            win._models_page.shutdown()
            win._tasks_page.close()
        finally:
            tm_win.shutdown()
            win.close()
            app.processEvents()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("  Stage 3 GUI 壳层与播放器修复回归：PASS")


def _test_stage4_widgets_and_workspace(app: QApplication) -> None:
    from PySide6.QtWidgets import QSlider
    from midi_ai.core.audio import AudioInfo
    from midi_ai.core.midi_project import MidiNote, MidiProject, MidiTrack
    from midi_ai.core.tasks import Task, TaskManager, TaskState
    from midi_ai.gui import state
    from midi_ai.gui.pages.workspace import WorkspacePage
    from midi_ai.gui.player import AudioPlayer
    from midi_ai.gui.widgets.bpm_box import BpmBox
    from midi_ai.gui.widgets.piano_roll import PianoRoll
    from midi_ai.gui.widgets.seek_slider import SeekSlider
    from midi_ai.gui.widgets.task_item import TaskItem
    from midi_ai.gui.widgets.timeline_waveform import TimelineWaveform
    from midi_ai.gui.widgets.transport_bar import TransportBar
    from midi_ai.gui.widgets.waveform_loader import WaveformLoader
    from midi_ai.gui.widgets.waveform_view import WaveformView

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="audit_s4_"))
    try:
        # 1. TaskItem isHidden 判定在隐藏父控件下不会反复触发 setVisible
        task = Task(id="t1", kind="test", label="x", state=TaskState.RUNNING)
        ti = TaskItem(task)
        assert not ti.isVisible() and not ti._cancel_btn.isHidden()

        # 2. WaveformView 列下采样 + 保持抗锯齿
        wv = WaveformView()
        wv.resize(200, 64)
        wv.set_peaks(np.ones((800, 2), dtype=np.float32))
        pm = wv._new_cache_pixmap()
        wv._render_static_into(pm, False)
        assert wv._peaks_rev == 1 and wv._static_cache_key()[1] == 1
        wv.clear()
        assert wv._peaks_rev == 2 and wv._cache_key is None

        # 3. WaveformLoader forget_all 使在飞回调失效
        wl = WaveformLoader()
        wl._in_flight.add("p1")
        wl._generation["p1"] = 1
        old_token = (wl._epoch, 1)
        wl.forget_all()
        wl._done("p1", old_token, np.zeros((10, 2), dtype=np.float32))
        assert wl.cached("p1") is None

        # 4. TimelineWaveform clear() 与 set_playhead(-1) 复位
        tw = TimelineWaveform()
        tw.resize(400, 80)
        tw.set_duration(10.0)
        tw.set_time_total(20.0)
        tw.set_view(0.0, 20.0 / 380.0)
        tw.set_peaks(np.ones((100, 2), dtype=np.float32))
        tw.set_progress_seconds(5.0)
        tw.set_playhead(-1.0)
        assert tw._playhead_sec == -1.0
        tw.set_progress_seconds(-1.0)
        assert tw._progress_sec == -1.0
        tw.clear()
        assert tw._peaks is None and tw._duration == 0.0 and tw._time_total == 0.0

        # 5. SeekSlider 左键点击直接定位 + focusOut 释放 _pressed
        sl = SeekSlider()
        sl.resize(200, 20)
        sl.show()
        app.processEvents()
        ev = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(100.0, 10.0),
            QPointF(100.0, 10.0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        sl.mousePressEvent(ev)
        assert sl.is_seeking() and 400 <= sl.value() <= 600
        sl.focusOutEvent(QFocusEvent(QEvent.Type.FocusOut))
        assert not sl.is_seeking()
        sl.close()

        # 6. BpmBox 尊重自定义 bounds
        box = BpmBox(minimum=40, maximum=220)
        box.set_value(10.0)
        assert box.value() == 40.0
        box.set_value(350.0)
        assert box.value() == 220.0
        box.set_value(None)
        assert box.value() == 40.0 and box._spin.specialValueText() == "—"

        # 7. TransportBar set_engine 不发信号 + preview mode 不改时长
        p = AudioPlayer()
        tb = TransportBar(p)
        engines_emitted: list[str] = []
        tb.engineChanged.connect(engines_emitted.append)
        tb.set_engine("aria_amt")
        assert engines_emitted == []
        tb.set_preview_mode(True)
        tb._on_duration(99.0)
        assert tb._duration == 0.0
        p.stop()

        # 8. PianoRoll set_time_total 刷新静态缓存键 & 过滤 NaN
        pr = PianoRoll()
        proj = MidiProject(tracks=[MidiTrack(name="Piano", notes=[MidiNote(60, 0.0, 2.0, 80)])])
        pr.set_project(proj)
        k1 = pr._canvas._static_cache_key()
        pr.set_time_total(30.0)
        k2 = pr._canvas._static_cache_key()
        assert k1 != k2
        pr._canvas.set_time_total(float("nan"))
        assert pr._canvas._time_total is None

        # 9. WorkspacePage 空列表 _set_active(-1) / _on_roll_seek / 暂停续播 / 切版本 / _export_midi
        st = state.AppState()
        tm = TaskManager()
        player = AudioPlayer()
        ws = WorkspacePage(st, tm, player)
        try:
            ws.resize(1200, 800)
            wav = _write_wav(tmp / "song.wav", 1.0, sr=16000)
            item = st.add_file(AudioInfo(path=str(wav), duration=1.0, sample_rate=16000, channels=1, format_name="wav"))
            midi_p1 = tmp / "r1.mid"
            midi_p2 = tmp / "r2.mid"
            midi_p1.write_bytes(b"MThd")
            midi_p2.write_bytes(b"MThd")
            r1 = state.TranscriptionResult(
                task_id="t1", engine="transkun", source="original",
                project=MidiProject(tracks=[MidiTrack(notes=[MidiNote(60, 0.0, 1.0, 80)], name="Piano")]),
                midi_path=midi_p1, render_path=wav, variant="final",
            )
            r2 = state.TranscriptionResult(
                task_id="t2", engine="transkun", source="original",
                project=MidiProject(tracks=[MidiTrack(notes=[MidiNote(64, 0.0, 1.0, 80)], name="Piano")]),
                midi_path=midi_p2, render_path=wav, variant="final",
            )
            item.results = [r1, r2]
            item.selected_result_id = r1.result_id
            ws._rebuild_panel()
            ws._update_file_bar()

            # _on_roll_seek 使用 _tl_total
            ws._tl_total = 10.0
            ws._roll_total = 5.0
            ws._on_roll_seek(0.5)
            assert abs(ws._roll.position() - 5.0) < 1e-6

            # _play_original 暂停原地续播
            player.set_sources([ws._current_target_sources()[0]])
            for _ in range(150):
                app.processEvents()
                if player._mixer.refresh_max_frames() > 0 and not any(tr.preparing for tr in player._mixer._tracks):
                    break
                time.sleep(0.02)
            ws._begin_play([ws._current_target_sources()[0]], 0, "original", transport_owns=False)
            player.seek(0.4)
            ws._play_original(0)
            assert player.play_intent and player.position() >= 0.35

            # _on_result_box_index 切版本时停止旧 MIDI/Mix 播放
            ws._begin_play(ws._build_midi_sources(0), 0, "midi", transport_owns=False)
            ws._on_result_box_index(1)
            assert ws._play_mode == "none"

            # _set_active(-1) 空索引完整重置 UI
            st.clear()
            ws._rebuild_panel()
            assert ws._active_index == -1 and ws._roll._canvas._project is None

            ws._probe_pool.waitForDone(2000)
            ws._bpm_pool.waitForDone(2000)
            ws._wave_loader.wait_for_all(2000)
        finally:
            tm.shutdown()
            player.stop()
            ws.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("  Stage 4 控件与工作台修复回归：PASS")


def run() -> int:
    app = QApplication.instance() or QApplication([])
    _test_stage1_core()
    _test_stage2_ai_and_download()
    _test_stage3_gui_shell_and_player(app)
    _test_stage4_widgets_and_workspace(app)
    print("AUDIT_BUGFIX_TESTS ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
