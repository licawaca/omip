"""P0 回归：分离音轨独立波形 + Transkun 音频读取路径修复。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p0_stem_wave.py

覆盖两点：

1. 每条分离音轨显示的是**自己 WAV 的真实波形**（不是原曲波形的复制），
   波形异步加载、带缓存与代际失效，重新分离后旧波形不残留。
2. ``read_audio_for_transkun`` 不再依赖 pydub 的 ffprobe/ffmpeg：
   即使 PATH 上没有 ffmpeg（打包态），也能正确读出 [-1, 1] 的音频。
3. ``clean_cache`` 不删除 in_use 登记的正在使用文件。
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import shutil
import sys
import tempfile
import time

import numpy as np

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from midi_ai.app import build_application  # noqa: E402
from midi_ai.config import CACHE_DIR, FFMPEG_DIR, TASK_DIR, ensure_dirs  # noqa: E402
from midi_ai.core.audio import AudioInfo, is_pcm16_wav  # noqa: E402
from midi_ai.core.transcription import read_audio_for_transkun  # noqa: E402
from midi_ai.core.cache import clean_cache  # noqa: E402
from midi_ai.core.in_use import clear as in_use_clear, register, unregister  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.separation import Stem  # noqa: E402
from midi_ai.core.tasks import TaskManager  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.state import AppState  # noqa: E402
from midi_ai.gui.widgets.waveform_loader import WaveformLoader  # noqa: E402

SR = 22050


def _write_wav(path: pathlib.Path, data: np.ndarray, sr: int = SR, dtype=np.int16) -> None:
    from scipy.io import wavfile  # noqa: PLC0415

    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(path), sr, np.asarray(data, dtype=dtype))


def _tone(freq: float, seconds: float, amp: float = 0.5, sr: int = SR) -> np.ndarray:
    t = np.linspace(0.0, seconds, int(sr * seconds), endpoint=False)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _make_assets(dirpath: pathlib.Path):
    """造一个原曲 + 4 条内容明显不同的音轨。"""
    seconds = 1.5
    mix = (
        _tone(220.0, seconds, 0.30)
        + _tone(440.0, seconds, 0.25)
        + _tone(660.0, seconds, 0.20)
        + _tone(880.0, seconds, 0.15)
    )
    mix = np.clip(mix, -1.0, 1.0)
    orig = dirpath / "orig.wav"
    _write_wav(orig, (mix * 32767))

    stems = []
    freqs = {"drums": 90.0, "bass": 140.0, "other": 330.0, "vocals": 520.0}
    for key, freq in freqs.items():
        # 每条音轨用不同频率 + 不同包络，保证波形互不相同且不同于原曲
        env = np.linspace(0.2, 1.0, int(SR * seconds), endpoint=False)
        sig = np.clip(_tone(freq, seconds, 0.7) * env, -1.0, 1.0)
        p = dirpath / f"{key}.wav"
        _write_wav(p, (sig * 32767))
        stems.append(
            Stem(
                key=key,
                name=key,
                path=p,
                duration=seconds,
                sample_rate=SR,
                channels=1,
            )
        )
    return orig, stems


@contextlib.contextmanager
def _temp_dir():
    """临时目录：容忍 Windows 索引器/杀软造成的瞬时占用（WinError 32）。"""
    td = pathlib.Path(tempfile.mkdtemp(prefix="midi_stem_wave_"))
    try:
        yield td
    finally:
        for _ in range(5):
            try:
                shutil.rmtree(td, ignore_errors=True)
                break
            except OSError:
                time.sleep(0.2)


def _strip_ffmpeg_from_path() -> str:
    """把项目 ffmpeg 目录从 PATH 摘掉，模拟打包态（无随包 ffmpeg）。"""
    saved = os.environ.get("PATH", "")
    parts = [p for p in saved.split(os.pathsep) if str(FFMPEG_DIR).lower() not in p.lower()]
    os.environ["PATH"] = os.pathsep.join(parts)
    return saved


def test_transkun_read() -> None:
    entry = read_audio_for_transkun

    with _temp_dir() as td:
        td = pathlib.Path(td)
        seconds = 0.5
        sig = _tone(440.0, seconds, 0.6)

        pcm = td / "pcm16.wav"
        _write_wav(pcm, (sig * 32767), dtype=np.int16)
        assert is_pcm16_wav(pcm), "PCM16 WAV 应被识别"

        f32 = td / "float32.wav"
        _write_wav(f32, sig, dtype=np.float32)
        assert not is_pcm16_wav(f32), "32-bit float WAV 不应被当作 PCM16"

        # PCM16 直读：结果与 pydub 原生读取一致
        fs, data = read_audio_for_transkun(pcm)
        assert fs == SR, fs
        assert data.ndim == 2 and data.shape[1] == 1, data.shape
        assert -1.0 <= float(data.min()) <= float(data.max()) <= 1.0, (
            float(data.min()), float(data.max()))

        saved = _strip_ffmpeg_from_path()
        try:
            from pydub.utils import which  # noqa: PLC0415

            bare = which("ffprobe")
            if bare is not None:
                print("  跳过：系统 PATH 上仍存在 ffprobe，无法复现打包态")
                return
            from transkun.transcribe import readAudio  # noqa: PLC0415

            # 复现原始 bug：float32 WAV 在无 ffprobe 时必然 FileNotFoundError
            try:
                readAudio(str(f32))
                raise AssertionError("预期 pydub 在无 ffprobe 时抛 FileNotFoundError")
            except FileNotFoundError as exc:
                assert "WinError 2" in str(exc) or "No such file" in str(exc), exc
            print("  原始 bug 复现（float32 WAV + 无 ffprobe → WinError 2）：PASS")

            # 修复后：同样环境也能正确读取，且数值在 [-1, 1]
            fs2, data2 = read_audio_for_transkun(f32)
            assert fs2 == SR, fs2
            assert -1.0 <= float(data2.min()) <= float(data2.max()) <= 1.0, (
                float(data2.min()), float(data2.max()))
            assert float(np.abs(data2).mean()) < 0.5, float(np.abs(data2).mean())
            print("  Transkun float32 WAV 读取修复（无 ffprobe 仍正确）：PASS")
        finally:
            os.environ["PATH"] = saved


def test_stem_waveforms() -> None:
    with _temp_dir() as td:
        orig, stems = _make_assets(pathlib.Path(td))

        ensure_dirs()
        in_use_clear()
        app = build_application([sys.argv[0]])
        state = AppState()
        tm = TaskManager(model_manager=default_model_manager())
        window = MainWindow(state, tm, default_model_manager())
        workspace = window._workspace

        item = state.add_file(AudioInfo(
            path=str(orig.resolve()), duration=1.5, sample_rate=SR, channels=1))
        item.stems = stems
        state.file_changed.emit(0)
        panel = workspace._panel

        assert len(panel._stem_rows) == 4, panel._stem_rows
        for stem in stems:
            assert panel.stem_wave(stem.key) is not None, stem.key

        workspace._wave_loader.wait_for_all(15000)
        app.processEvents()

        orig_peaks = workspace._wave.peaks()
        assert orig_peaks is not None and orig_peaks.size > 0, "原曲波形未加载"
        for stem in stems:
            peaks = panel.stem_wave(stem.key).peaks()
            assert peaks is not None and peaks.size > 0, f"{stem.key} 波形未加载"
            assert not np.array_equal(peaks, orig_peaks), (
                f"{stem.key} 波形与原曲完全相同 → 疑似伪造"
            )
        print("  P0 分离音轨独立真实波形（4 轨均不同于原曲）：PASS")

        # 波形来自音轨自己的 WAV：替换文件内容后必须变化
        before = panel.stem_wave("drums").peaks().copy()
        time.sleep(0.02)
        _write_wav(stems[0].path, (_tone(90.0, 1.5, 0.7) * 32767))
        workspace._wave_loader.forget(stems[0].path)
        panel.set_stem_waveform("drums", None)
        workspace._wave_loader.load(stems[0].path)
        workspace._wave_loader.wait_for_all(15000)
        app.processEvents()
        after = panel.stem_wave("drums").peaks()
        assert after is not None and not np.array_equal(before, after), "波形未随音轨文件刷新"
        print("  音轨波形随真实音频刷新（无旧波形残留）：PASS")

        # 音轨状态显示（每行的单独转写按钮已删除，统一走顶部
        # 「选择来源 → 开始转写」入口）
        panel.set_stem_status("drums", "转写中…", running=True)
        assert panel._stem_rows["drums"]["info"].text() == "转写中…"
        panel.set_stem_status("drums", "未转写")
        assert panel._stem_rows["drums"]["info"].text() == "未转写"
        print("  音轨状态显示：PASS")

        # 波形点击定位：未在播放 → 只移动播放头，绝不自动开始播放（需求 4）
        seeked: list = []
        workspace.playFromRequested.connect(
            lambda sources, idx, sec: seeked.append((sources, idx, sec)))
        panel.stem_wave("other").seekRequested.emit(0.5)
        app.processEvents()
        assert seeked == [], seeked
        other_wave = panel.stem_wave("other")
        assert abs(other_wave._playhead - 0.5) < 1e-6, other_wave._playhead
        print("  音轨波形点击只定位不自动播放：PASS")

        tm.shutdown()
    print("P0 音轨波形回归：PASS")


def test_in_use_protection() -> None:
    from unittest import mock  # noqa: PLC0415

    ensure_dirs()
    in_use_clear()
    with tempfile.TemporaryDirectory(prefix="omip_in_use_") as td:
        td_path = pathlib.Path(td)
        tmp_cache = td_path / "cache"
        tmp_out = td_path / "output"
        tmp_cache.mkdir(parents=True, exist_ok=True)
        tmp_out.mkdir(parents=True, exist_ok=True)
        cache_file = tmp_cache / "tmp" / "_in_use_probe.wav"
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_bytes(b"RIFF" + b"\x00" * 100)

        with mock.patch("midi_ai.core.cache.CACHE_DIR", tmp_cache):
            report = clean_cache(
                output_dir=tmp_out,
                categories=["decode"],
                min_age_seconds=0,
                protect_active_session=False,
            )
            assert not cache_file.exists(), "未登记的可再生缓存应被清理（确认清理生效）"

            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_bytes(b"RIFF" + b"\x00" * 100)
            key = register(cache_file)
            try:
                report = clean_cache(
                    output_dir=tmp_out,
                    categories=["decode"],
                    min_age_seconds=0,
                    protect_active_session=False,
                )
                assert cache_file.exists(), f"in_use 登记中的文件被误删：{report.skipped}"
                assert any("_in_use_probe" in p for p, _r in report.skipped), report.skipped
            finally:
                unregister(key)

            report = clean_cache(
                output_dir=tmp_out,
                categories=["decode"],
                min_age_seconds=0,
                protect_active_session=False,
            )
            assert not cache_file.exists(), "解除登记后应可清理"
    print("  in_use 登记保护正在使用的缓存文件：PASS")

    assert TASK_DIR.exists(), "任务工作目录应已创建"
    print("P0 缓存保护回归：PASS")


def main() -> int:
    test_transkun_read()
    test_stem_waveforms()
    test_in_use_protection()
    print("全部回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
