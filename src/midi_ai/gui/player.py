"""统一音频播放控制：独立音频线程 + 单流样本级实时混音引擎（原曲 / 多分离音轨 / MIDI 渲染）。

架构要点（彻底解决多 ``QMediaPlayer`` 方案的「全选缺音/相位漂移」与「快速点击卡死」）：

- **单流零漂移实时混音**：整套应用只维护 **一个** ``QAudioSink`` + 一个拉取式
  ``QIODevice`` 实时混音器。所有参与播放的轨道（6 条分离音轨 / 原曲 / MIDI）
  在**同一采样帧下标**按 float32 直接相加，轨道间时间误差恒为 **0.000 ms**，
  全选全部音轨时精确还原原曲，不会出现漂移重定位引起的缺音、相位抵消或抖动。
- **独立音频线程（永不卡主界面、拖窗不卡音）**：``QAudioSink`` 与拉取混音运行在
  专用 ``QThread`` 上，与 GUI 线程完全解耦。即使主线程渲染波形、拖动窗口标题栏或
  高频连续点击音轨控件，音频硬件拉流仍以严格 1.0× 实时速率稳定输出，且主线程
  绝不发生同步 WASAPI 阻塞或死锁。
- **高频操作零卡顿、零死锁**：播放中切换音轨、全选/取消、静音 M、独奏 S、
  拖动音量滑块或快速来回切歌时，只更新内存增益或原子替换轨列表，**绝不销毁重建**
  音频会话或 FFmpeg 播放器线程，响应 < 1 ms 且无锁竞争。
- **低内存流式读取**：44.1 kHz PCM WAV（全部 Demucs 分轨与 MIDI 试听渲染）
  直接由 ``soundfile`` 按块流式读取（内存 O(1)）；MP3 / M4A / 异采样率文件在后台
  一次性解码到临时 WAV 缓存并热挂载，绝不阻塞主线程。
"""

from __future__ import annotations

import atexit
import hashlib
import math
import os
import pathlib
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import soundfile as sf
from PySide6.QtCore import (
    QCoreApplication,
    QEvent,
    QIODevice,
    QObject,
    QThread,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtMultimedia import (
    QAudio,
    QAudioDevice,
    QAudioFormat,
    QAudioSink,
    QMediaDevices,
    QMediaPlayer,
)

from ..config import TMP_DIR
from ..core.audio import decode_wav, probe_audio
from ..core.in_use import register, unregister
from ..logging_setup import get_logger

log = get_logger("player")

_DEFAULT_SR = 44100
_CHANNELS = 2
# 180 ms 硬件输出缓冲 + 单次最多 2048 帧（约 46.4 ms）：
# 保证缓冲池内始终保留 3–4 块余量抗 Windows GIL/磁盘抖动，同时保持低切轨延迟
_SINK_BUFFER_MS = 180
_MAX_CHUNK_FRAMES = 2048
# 切轨 / 定位 / 起播时 5 ms 微淡入，彻底消除爆破音（click/pop）
_FADE_FRAMES = 220
# UI 刷新节流：30 FPS 足够流畅，又不会让 positionChanged 信号洪泛阻塞事件循环
_POSITION_INTERVAL_MS = 33
_UI_EMIT_INTERVAL_S = 0.033
_ROLES = ("original", "midi", "stem")
_PLAYBACK_CACHE_DIR_READY: pathlib.Path | None = None

# 后台格式转码缓存池（仅用于 MP3 / M4A / 异采样率原曲，去重防重复解码）
_PREPARE_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="audio-prep")
_PREPARE_LOCK = threading.Lock()
_PREPARE_INFLIGHT: dict[str, threading.Event] = {}

# 记录存活的播放器实例，进程退出或 QApplication 退出前统一收尾音频线程
_LIVE_PLAYERS: "weakref.WeakSet[AudioPlayer]" = weakref.WeakSet()
_ATEXIT_REGISTERED = False


def _shutdown_all_players() -> None:
    for player in list(_LIVE_PLAYERS):
        try:
            player.shutdown()
        except Exception:  # noqa: BLE001
            pass


def _ensure_exit_hooks() -> None:
    global _ATEXIT_REGISTERED
    if not _ATEXIT_REGISTERED:
        atexit.register(_shutdown_all_players)
        _ATEXIT_REGISTERED = True
    app = QCoreApplication.instance()
    if app is not None and not getattr(app, "_omip_audio_hook", False):
        try:
            app.aboutToQuit.connect(_shutdown_all_players)
            setattr(app, "_omip_audio_hook", True)
        except Exception:  # noqa: BLE001
            pass


@dataclass
class AudioSource:
    """一路播放源。

    ``role`` 决定音量跟随哪个滑块：``original``（原曲）、``midi``（MIDI 试听）、
    ``stem``（分离音轨）。``volume`` 是每路额外的相对音量（默认 1.0），
    ``muted`` 为该路独立静音（不影响其它路）。

    ``key`` 是跨结果稳定的轨道身份（通常取轨道名），用于独奏状态在切换
    MIDI 结果后继续生效；``solo`` 表示该路是否被独奏。
    """

    path: str
    role: str = "original"
    volume: float = 1.0
    label: str = ""
    extra: dict = field(default_factory=dict)
    muted: bool = False
    key: str = ""
    solo: bool = False

    def __post_init__(self) -> None:
        if self.role not in _ROLES:
            self.role = "original"


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


# MIDI 通道补偿增益：TinySoundFont 渲染的钢琴音符稀疏、峰值因数高（实测
# crest ≈ 17 dB），与原曲同增益时主观响度明显偏小。混合播放按固定系数补偿，
# 使 50 : 50 下钢琴声清晰突出；最终仍 clamp 到 1.0，不会推爆输出。
_MIDI_GAIN_BOOST = 1.4


def _norm_key(path: str | pathlib.Path) -> str:
    try:
        resolved = str(pathlib.Path(path).resolve())
    except OSError:
        resolved = str(path)
    return os.path.normcase(os.path.normpath(resolved))


def _path_under(path: str | pathlib.Path, directory: str | pathlib.Path) -> bool:
    """大小写无关地判断 ``path`` 是否位于 ``directory`` 目录之内（含边界校验）。"""
    p = _norm_key(path)
    d = _norm_key(directory).rstrip(os.sep)
    return p == d or p.startswith(d + os.sep)


def _playback_cache_wav(src: pathlib.Path, target_sr: int) -> pathlib.Path | None:
    global _PLAYBACK_CACHE_DIR_READY
    try:
        st = src.stat()
    except OSError:
        return None
    sig = f"{_norm_key(src)}|{st.st_size}|{st.st_mtime_ns}|{target_sr}"
    digest = hashlib.sha1(sig.encode("utf-8", errors="ignore")).hexdigest()[:20]
    cache_dir = TMP_DIR / "playback_cache"
    if _PLAYBACK_CACHE_DIR_READY != cache_dir or not cache_dir.is_dir():
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            _PLAYBACK_CACHE_DIR_READY = cache_dir
        except OSError:
            return None
    return cache_dir / f"{digest}.wav"


def _file_has_wav_data(path: pathlib.Path | None) -> bool:
    if path is None:
        return False
    try:
        return path.is_file() and path.stat().st_size > 44
    except OSError:
        return False


def _ensure_cached_wav(src: pathlib.Path, target_sr: int) -> pathlib.Path | None:
    """将压缩或异采样率音频原子解码为 44.1 kHz 立体声 PCM WAV（并发去重）。"""
    cache_path = _playback_cache_wav(src, target_sr)
    if cache_path is None:
        return None
    if _file_has_wav_data(cache_path):
        return cache_path

    key = str(cache_path)
    with _PREPARE_LOCK:
        existing = _PREPARE_INFLIGHT.get(key)
        if existing is not None:
            owner = False
            ev = existing
        else:
            ev = threading.Event()
            _PREPARE_INFLIGHT[key] = ev
            owner = True

    if not owner:
        ev.wait(timeout=30.0)
        return cache_path if _file_has_wav_data(cache_path) else None

    tmp = cache_path.with_name(f".{cache_path.stem}.{threading.get_ident()}.tmp.wav")
    try:
        if not _file_has_wav_data(cache_path):
            decode_wav(src, tmp, sample_rate=target_sr, channels=_CHANNELS)
            os.replace(tmp, cache_path)
        return cache_path if _file_has_wav_data(cache_path) else None
    except Exception:  # noqa: BLE001
        log.debug("播放音频后台转码失败：%s", src, exc_info=True)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    finally:
        with _PREPARE_LOCK:
            _PREPARE_INFLIGHT.pop(key, None)
        ev.set()


def _can_stream_directly(path: pathlib.Path, target_sr: int) -> sf.SoundFile | None:
    """若文件本身已是与混音器同采样率的可精确随机定位格式，直接流式打开。"""
    try:
        fh = sf.SoundFile(str(path), mode="r")
    except Exception:  # noqa: BLE001
        return None
    if int(fh.samplerate) == int(target_sr) and str(fh.format).upper() in (
        "WAV",
        "AIFF",
        "FLAC",
    ):
        return fh
    try:
        fh.close()
    except Exception:  # noqa: BLE001
        pass
    return None


class _TrackStream:
    """单路流式音轨读取器（样本级精确 seek，O(1) 内存）。"""

    def __init__(
        self,
        source: AudioSource,
        target_sr: int,
        gain: float,
        on_ready=None,
    ) -> None:
        self.source = source
        self.norm_key = _norm_key(source.path)
        self.target_sr = int(target_sr)
        self.gain = float(gain)
        self._lock = threading.Lock()
        self._sf: sf.SoundFile | None = None
        self._cursor: int = -1
        self._total_frames: int = 0
        self._ready: bool = False
        self._preparing: bool = False
        self._closed: bool = False
        self._cache_reg: str | None = None
        self._on_ready = on_ready

        src = pathlib.Path(source.path)
        if not src.is_file():
            return

        # 快速路径：WAV / AIFF / FLAC 且采样率一致（全部 Demucs 分轨 & MIDI 试听）
        direct = _can_stream_directly(src, self.target_sr)
        if direct is not None:
            self._sf = direct
            self._total_frames = int(len(direct))
            self._cursor = 0
            self._ready = True
            return

        # 检查是否已有播放缓存 WAV
        cache_path = _playback_cache_wav(src, self.target_sr)
        if cache_path is not None and _file_has_wav_data(cache_path):
            cached_fh = _can_stream_directly(cache_path, self.target_sr)
            if cached_fh is not None:
                self._cache_reg = register(cache_path)
                self._sf = cached_fh
                self._total_frames = int(len(cached_fh))
                self._cursor = 0
                self._ready = True
                return

        # 尽量先读取音频头获取准确时长，避免 UI 进度条短暂为 0
        try:
            info = sf.info(str(src))
            if info.duration and info.duration > 0:
                self._total_frames = int(round(info.duration * self.target_sr))
        except Exception:  # noqa: BLE001
            pass

        # 后台异步解码为 44.1 kHz PCM WAV，解码完成即热挂载，绝不卡主线程
        self._preparing = True
        _PREPARE_POOL.submit(self._prepare_bg, src)

    def _prepare_bg(self, src: pathlib.Path) -> None:
        try:
            if self._closed:
                return
            if self._total_frames <= 0:
                try:
                    info = probe_audio(src)
                    if info.duration > 0:
                        with self._lock:
                            if not self._closed and self._total_frames <= 0:
                                self._total_frames = int(round(info.duration * self.target_sr))
                except Exception:  # noqa: BLE001
                    pass

            wav = _ensure_cached_wav(src, self.target_sr)
            if wav is None or self._closed:
                return
            fh = _can_stream_directly(wav, self.target_sr)
            if fh is None:
                return
            with self._lock:
                if self._closed:
                    try:
                        fh.close()
                    except Exception:  # noqa: BLE001
                        pass
                    return
                self._cache_reg = register(wav)
                self._sf = fh
                total = int(len(fh))
                self._total_frames = total
                self._cursor = 0
                self._ready = True
                self._preparing = False
            cb = self._on_ready
            if cb is not None and not self._closed:
                try:
                    cb(total)
                except Exception:  # noqa: BLE001
                    pass
        finally:
            self._preparing = False

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    @property
    def total_frames(self) -> int:
        return self._total_frames

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def preparing(self) -> bool:
        return self._preparing

    def read_at(self, frame_pos: int, n_frames: int) -> np.ndarray | None:
        """从精确采样帧 ``frame_pos`` 读取最多 ``n_frames`` 帧立体声 float32。"""
        with self._lock:
            if (
                self._closed
                or not self._ready
                or self._sf is None
                or frame_pos < 0
                or frame_pos >= self._total_frames
            ):
                return None
            if self._cursor != frame_pos:
                try:
                    self._sf.seek(frame_pos)
                    self._cursor = frame_pos
                except Exception:  # noqa: BLE001
                    return None
            try:
                data = self._sf.read(n_frames, dtype="float32", always_2d=True)
            except Exception:  # noqa: BLE001
                return None
            got = int(data.shape[0])
            if got <= 0:
                return None
            self._cursor += got
            ch = int(data.shape[1])
            if ch == 1:
                data = np.repeat(data, 2, axis=1)
            elif ch > 2:
                data = data[:, :2]
            return data

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._ready = False
            self._preparing = False
            fh = self._sf
            self._sf = None
            reg = self._cache_reg
            self._cache_reg = None
        if fh is not None:
            try:
                fh.close()
            except Exception:  # noqa: BLE001
                pass
        if reg is not None:
            unregister(reg)


class _MixerState:
    """线程安全的混音状态与核心混音器（GUI 线程写控制，音频线程读并拉流）。"""

    def __init__(self, sample_rate: int, use_float: bool) -> None:
        self._sr = int(sample_rate)
        self._use_float = bool(use_float)
        self._frame_bytes = 8 if self._use_float else 4
        self._lock = threading.RLock()
        self._tracks: list[_TrackStream] = []
        self._frame_pos: int = 0
        self._max_frames: int = 0
        self._playing: bool = False
        self._loop: bool = False
        self._eof: bool = False
        self._fade_remaining: int = 0
        self._pull_count: int = 0
        self._gen: int = 0
        self._silence_cache: dict[int, bytes] = {}
        self._mix_buf: np.ndarray | None = None

    @property
    def sample_rate(self) -> int:
        return self._sr

    @property
    def frame_bytes(self) -> int:
        return self._frame_bytes

    @property
    def pull_count(self) -> int:
        return self._pull_count

    def set_sample_format(self, use_float: bool) -> None:
        with self._lock:
            self._use_float = bool(use_float)
            self._frame_bytes = 8 if self._use_float else 4
            self._silence_cache.clear()

    def _silence_bytes(self, n_frames: int) -> bytes:
        nbytes = n_frames * self._frame_bytes
        buf = self._silence_cache.get(nbytes)
        if buf is None:
            buf = b"\x00" * nbytes
            if len(self._silence_cache) < 16:
                self._silence_cache[nbytes] = buf
        return buf

    def _work_mix_buffer(self, n_frames: int) -> np.ndarray:
        if self._mix_buf is None or self._mix_buf.shape[0] < n_frames:
            self._mix_buf = np.zeros((max(n_frames, _MAX_CHUNK_FRAMES), _CHANNELS), dtype=np.float32)
        buf = self._mix_buf[:n_frames]
        buf.fill(0.0)
        return buf

    def is_playing(self) -> bool:
        with self._lock:
            return self._playing and bool(self._tracks)

    def has_tracks(self) -> bool:
        with self._lock:
            return bool(self._tracks)

    def set_tracks(
        self,
        tracks: list[_TrackStream],
        *,
        reset_pos: bool,
        playing: bool,
    ) -> list[_TrackStream]:
        """原子替换音轨列表，返回需要调用方在锁外关闭的旧音轨。"""
        with self._lock:
            old = self._tracks
            self._tracks = list(tracks)
            self._max_frames = max((t.total_frames for t in self._tracks), default=0)
            if reset_pos:
                self._frame_pos = 0
            self._eof = False
            self._playing = bool(playing) and bool(self._tracks)
            if self._playing:
                self._fade_remaining = _FADE_FRAMES
            self._gen += 1
            return old

    def detach_tracks_under(self, directory: str | pathlib.Path) -> list[_TrackStream]:
        """线程安全地摘除落在 ``directory`` 下的全部音轨，返回给调用方在锁外关闭句柄。"""
        with self._lock:
            kept: list[_TrackStream] = []
            removed: list[_TrackStream] = []
            for tr in self._tracks:
                if _path_under(tr.source.path, directory):
                    removed.append(tr)
                else:
                    kept.append(tr)
            if not removed:
                return []
            self._tracks = kept
            self._max_frames = max((t.total_frames for t in self._tracks), default=0)
            if not self._tracks:
                self._playing = False
                self._frame_pos = 0
                self._eof = False
            self._gen += 1
            return removed

    def refresh_max_frames(self) -> int:
        with self._lock:
            self._max_frames = max((t.total_frames for t in self._tracks), default=0)
            return self._max_frames

    def update_gains(self, gains: list[float] | dict[int, float]) -> None:
        with self._lock:
            if isinstance(gains, dict):
                for tr in self._tracks:
                    g = gains.get(id(tr))
                    if g is not None:
                        tr.gain = float(g)
            else:
                if len(gains) != len(self._tracks):
                    return
                for tr, g in zip(self._tracks, gains):
                    tr.gain = float(g)

    def set_playing(self, playing: bool) -> None:
        with self._lock:
            self._playing = bool(playing) and bool(self._tracks)
            if self._playing:
                self._eof = False
                self._fade_remaining = _FADE_FRAMES
            self._gen += 1

    def set_loop(self, enabled: bool) -> None:
        with self._lock:
            self._loop = bool(enabled)

    def seek_frame(self, frame: int) -> None:
        with self._lock:
            target = max(0, int(frame))
            if self._max_frames > 0:
                target = min(target, self._max_frames)
            self._frame_pos = target
            self._eof = False
            self._fade_remaining = _FADE_FRAMES
            self._gen += 1

    def frame_pos(self) -> int:
        with self._lock:
            return self._frame_pos

    def max_frames(self) -> int:
        with self._lock:
            return self._max_frames

    def consume_eof(self) -> bool:
        with self._lock:
            if self._eof:
                self._eof = False
                return True
            return False

    def clock_snapshot(self) -> tuple[int, int, bool]:
        """单次短锁读回 (frame_pos, max_frames, eof_consumed)，减少 33ms 锁争用。"""
        with self._lock:
            eof = self._eof
            if eof:
                self._eof = False
            return self._frame_pos, self._max_frames, eof

    def advance_headless(self, frames: int) -> bool:
        """无声卡环境兜底：按墙钟推进帧位置，返回是否到达 EOF。"""
        with self._lock:
            if not self._playing or not self._tracks or frames <= 0:
                return False
            if all(tr.preparing for tr in self._tracks):
                return False
            if self._max_frames <= 0:
                if all((not tr.preparing) for tr in self._tracks):
                    self._playing = False
                    self._eof = True
                    return True
                return False
            self._frame_pos += frames
            if self._max_frames > 0 and self._frame_pos >= self._max_frames:
                if self._loop:
                    self._frame_pos = 0
                    return False
                self._frame_pos = self._max_frames
                self._playing = False
                self._eof = True
                return True
            return False

    def pull_bytes(self, maxlen: int) -> bytes:
        max_frames = min(int(maxlen) // self._frame_bytes, _MAX_CHUNK_FRAMES)
        if max_frames <= 0:
            return b""

        # 1) 极短锁内拍取当前帧游标与音轨快照，绝不在锁内做磁盘 I/O
        with self._lock:
            self._pull_count += 1
            if not self._playing or not self._tracks:
                return self._silence_bytes(max_frames)
            if all(tr.preparing for tr in self._tracks):
                # 全部音轨都在后台首次解码（如刚导入的大 MP3）：先出静音不跳前奏
                return self._silence_bytes(max_frames)
            if self._max_frames <= 0 and all((not tr.preparing) for tr in self._tracks):
                self._eof = True
                self._playing = False
                return self._silence_bytes(max_frames)

            if self._max_frames > 0 and self._frame_pos >= self._max_frames:
                if self._loop:
                    self._frame_pos = 0
                    self._fade_remaining = _FADE_FRAMES
                else:
                    self._eof = True
                    self._playing = False
                    return self._silence_bytes(max_frames)

            gen = self._gen
            pos = self._frame_pos
            if self._max_frames > 0:
                n_read = min(max_frames, self._max_frames - pos)
            else:
                n_read = max_frames
            fade_rem = self._fade_remaining
            track_gains = [(tr, tr.gain) for tr in self._tracks if tr.gain > 1e-6]

        if n_read <= 0:
            return self._silence_bytes(max_frames)

        # 2) 无锁执行各轨磁盘读取、浮点混音、淡入与软限幅
        mix = self._work_mix_buffer(n_read)
        for tr, gain in track_gains:
            chunk = tr.read_at(pos, n_read)
            if chunk is not None and chunk.shape[0] > 0:
                got = chunk.shape[0]
                if gain != 1.0:
                    chunk *= gain
                mix[:got] += chunk

        if fade_rem > 0 and n_read > 0:
            k = min(n_read, fade_rem)
            start_idx = _FADE_FRAMES - fade_rem
            ramp = (
                np.arange(start_idx, start_idx + k, dtype=np.float32) + 1.0
            ) / float(_FADE_FRAMES)
            mix[:k] *= ramp[:, None]

        if not np.isfinite(mix).all():
            np.nan_to_num(mix, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)

        # 柔和软限幅：低于 0.85 完全线性无音染，超过 0.85 时用 tanh 平滑逼近 0.98
        abs_mix = np.abs(mix)
        over = abs_mix > 0.85
        if bool(over.any()):
            knee = np.float32(0.85)
            span = np.float32(0.13)
            limited = knee + span * np.tanh((abs_mix - knee) / span)
            np.copyto(mix, np.sign(mix) * limited, where=over)
        np.clip(mix, -1.0, 1.0, out=mix)

        # 3) 短锁提交推进后的帧游标（若期间发生 seek/切轨/暂停则直接输出静音，绝不吐出旧片段）
        with self._lock:
            if self._gen != gen or not self._playing:
                return self._silence_bytes(n_read)
            self._frame_pos = pos + n_read
            if fade_rem > 0:
                self._fade_remaining = max(0, fade_rem - min(n_read, fade_rem))
            if self._max_frames > 0 and self._frame_pos >= self._max_frames:
                if self._loop:
                    self._frame_pos = 0
                    self._fade_remaining = _FADE_FRAMES
                else:
                    self._eof = True
                    self._playing = False

        if self._use_float:
            return mix.astype("<f4", copy=False).tobytes()
        return np.rint(mix * 32767.0).astype("<i2").tobytes()


class _MixerIO(QIODevice):
    """挂在独立音频线程 ``QAudioSink`` 上的拉取式混音设备。"""

    def __init__(self, state: _MixerState, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._state = state
        self.open(QIODevice.OpenModeFlag.ReadOnly)

    def isSequential(self) -> bool:  # noqa: N802
        return True

    def bytesAvailable(self) -> int:  # noqa: N802
        return 65536 + super().bytesAvailable()

    def readData(self, maxlen: int) -> bytes:  # noqa: N802
        return self._state.pull_bytes(maxlen)


class _AudioEngineWorker(QObject):
    """专用音频线程内的 ``QAudioSink`` 宿主：完全脱离 GUI 事件循环运行。"""

    def __init__(
        self,
        state: _MixerState,
        device,
        fmt: QAudioFormat,
    ) -> None:
        super().__init__()
        self._state = state
        self._device = device
        self._fmt = fmt
        self._io: _MixerIO | None = None
        self._sink: QAudioSink | None = None
        self._started = False
        self.failed = False

    def _close_io(self) -> None:
        if self._io is not None:
            try:
                self._io.close()
                self._io.deleteLater()
            except Exception:  # noqa: BLE001
                pass
            self._io = None

    def _init_sink(self) -> bool:
        if self.failed:
            return False
        if self._sink is not None:
            return True
        if self._device is None or self._device.isNull():
            self.failed = True
            return False
        try:
            if self._io is None:
                self._io = _MixerIO(self._state, self)
            elif not self._io.isOpen():
                self._io.open(QIODevice.OpenModeFlag.ReadOnly)
            self._sink = QAudioSink(self._device, self._fmt, self)
            buf_frames = max(
                1024, self._state.sample_rate * _SINK_BUFFER_MS // 1000
            )
            buf_bytes = buf_frames * self._state.frame_bytes
            self._sink.setBufferSize(max(4096, buf_bytes))
            self._started = False
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("音频线程初始化 QAudioSink 失败（降级无声时钟）：%s", exc)
            self._sink = None
            self._close_io()
            self.failed = True
            return False

    @Slot()
    def ensure_active(self) -> None:
        if not self._state.is_playing():
            return
        if not self._init_sink() or self._sink is None or self._io is None:
            return
        try:
            st = self._sink.state()
            err = self._sink.error()
            if (
                not self._started
                or st in (QAudio.State.StoppedState, QAudio.State.IdleState)
                or err != QAudio.Error.NoError
            ):
                if st != QAudio.State.StoppedState:
                    self._sink.stop()
                self._sink.start(self._io)
                self._started = True
            elif st == QAudio.State.SuspendedState:
                self._sink.resume()
        except Exception as exc:  # noqa: BLE001
            log.warning("音频线程启动 QAudioSink 失败（降级无声时钟）：%s", exc)
            self.failed = True

    @Slot()
    def suspend_if_idle(self) -> None:
        # 若主线程已紧接着重新 play()（例如快速切歌/切轨），跳过无谓的 WASAPI 挂起！
        if self._state.is_playing():
            return
        if self._sink is None:
            return
        try:
            if self._sink.state() == QAudio.State.ActiveState:
                self._sink.suspend()
        except Exception:  # noqa: BLE001
            log.debug("挂起 QAudioSink 失败", exc_info=True)

    @Slot()
    def stop_if_empty(self) -> None:
        if self._state.has_tracks():
            return
        if self._sink is None:
            return
        try:
            if self._sink.state() != QAudio.State.StoppedState:
                self._sink.stop()
            self._started = False
        except Exception:  # noqa: BLE001
            log.debug("停止 QAudioSink 失败", exc_info=True)

    @Slot(object, object)
    def rebind_device(self, device, fmt: QAudioFormat) -> None:
        """系统默认音频输出设备变更（插拔耳机/蓝牙）时无缝切换到新设备。"""
        if self._sink is not None:
            try:
                if self._sink.state() != QAudio.State.StoppedState:
                    self._sink.stop()
                self._sink.deleteLater()
            except Exception:  # noqa: BLE001
                pass
            self._sink = None
            self._started = False
        self._device = device
        self._fmt = fmt
        self.failed = device is None or device.isNull()
        if not self.failed and self._state.is_playing():
            self.ensure_active()

    @Slot()
    def shutdown(self) -> None:
        if self._sink is not None:
            try:
                if self._sink.state() != QAudio.State.StoppedState:
                    self._sink.stop()
                self._sink.setParent(None)
                self._sink.deleteLater()
            except Exception:  # noqa: BLE001
                pass
            self._sink = None
            self._started = False
        if self._io is not None:
            try:
                self._io.close()
                self._io.setParent(None)
                self._io.deleteLater()
            except Exception:  # noqa: BLE001
                pass
            self._io = None
        try:
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        except Exception:  # noqa: BLE001
            pass
        th = QThread.currentThread()
        if th is not None:
            th.quit()


class _SourceOutputProxy:
    """兼容查询接口：暴露单路实时生效增益（供测试与诊断读取）。"""

    def __init__(self, owner: "AudioPlayer", index: int) -> None:
        self._owner = owner
        self._index = index

    def volume(self) -> float:
        if 0 <= self._index < len(self._owner._sources):
            return self._owner._gain_for(self._owner._sources[self._index])
        return 0.0


class _SourcePlayerProxy:
    """兼容查询接口：暴露单路在统一混音时钟下的播放状态与位置。"""

    def __init__(self, owner: "AudioPlayer", index: int) -> None:
        self._owner = owner
        self._index = index

    def playbackState(self) -> QMediaPlayer.PlaybackState:  # noqa: N802
        if self._owner.is_playing:
            return QMediaPlayer.PlaybackState.PlayingState
        if self._owner._paused:
            return QMediaPlayer.PlaybackState.PausedState
        return QMediaPlayer.PlaybackState.StoppedState

    def position(self) -> int:
        return int(round(self._owner.position() * 1000.0))

    def duration(self) -> int:
        if 0 <= self._index < len(self._owner._tracks):
            tr = self._owner._tracks[self._index]
            if tr.total_frames > 0:
                return int(round(tr.total_frames / self._owner._sample_rate * 1000.0))
        return int(round(self._owner.duration() * 1000.0))


class AudioPlayer(QObject):
    positionChanged = Signal(float)
    durationChanged = Signal(float)
    stateChanged = Signal(str)
    errorOccurred = Signal(str)
    # 播放源整体替换/增量更新后发出，供界面同步波形播放头归属
    sourcesChanged = Signal(list)
    # 后台音频转码就绪信号（跨线程投递到主线程刷新时长）
    _trackReady = Signal()
    # 后台写出前摘除文件句柄后通知主线程同步状态
    _handlesReleased = Signal(object)
    # 主线程 → 音频线程异步控制信号（完全非阻塞）
    _cmdEnsureActive = Signal()
    _cmdSuspend = Signal()
    _cmdStop = Signal()
    _cmdRebindDevice = Signal(object, object)
    _cmdShutdown = Signal()

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._sources: list[AudioSource] = []
        self._tracks: list[_TrackStream] = []
        # 兼容保留：外部测试与诊断读取每路状态/增益
        self._players: list[_SourcePlayerProxy] = []
        self._outputs: list[_SourceOutputProxy] = []
        self._role_volumes: dict[str, float] = {"original": 0.8, "midi": 1.0, "stem": 1.0}
        self._duration = 0.0
        # ORIG ↔ MIDI 相对比例：0 = 只有原曲，1 = 只有 MIDI
        self._mix = 0.5
        self._master_volume = 1.0
        self._master_muted = False
        self._loop_enabled = False
        self._solo_keys: set[str] = set()
        self._setting_sources = False
        self._playing_intent = False
        self._paused = False
        self._play_started_at = 0.0
        self._in_use_keys: list[str] = []
        self._is_shutdown = False
        # 单流混音器样本级严格对齐，漂移校正次数恒为 0
        self.sync_corrections = 0

        self._sample_rate, self._use_float, self._audio_device, self._audio_format = (
            self._select_audio_format()
        )
        self._audio_device_id = (
            bytes(self._audio_device.id())
            if self._audio_device is not None and not self._audio_device.isNull()
            else b""
        )
        self._mixer = _MixerState(self._sample_rate, self._use_float)
        self._audio_thread: QThread | None = None
        self._audio_worker: _AudioEngineWorker | None = None
        self._last_headless_tick = 0.0
        self._start_audio_thread()

        self._media_devices = QMediaDevices(self)
        self._media_devices.audioOutputsChanged.connect(self._on_audio_outputs_changed)

        self._timer = QTimer(self)
        self._timer.setInterval(_POSITION_INTERVAL_MS)
        self._last_ui_emit = 0.0
        self._last_position_emitted: float | None = None
        self._timer.timeout.connect(self._sync)
        self._trackReady.connect(self._on_track_ready)
        self._handlesReleased.connect(self._on_handles_released)

        _ensure_exit_hooks()
        _LIVE_PLAYERS.add(self)

    def __del__(self) -> None:
        try:
            self.shutdown()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------
    # 独立音频线程生命周期（单一持久 QAudioSink，绝不频繁销毁重建）
    # ------------------------------------------------------------------
    @staticmethod
    def _select_audio_format() -> tuple[int, bool, object, QAudioFormat]:
        dev = QMediaDevices.defaultAudioOutput()
        fmt = QAudioFormat()
        fmt.setSampleRate(_DEFAULT_SR)
        fmt.setChannelCount(_CHANNELS)
        fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        if not dev.isNull():
            if dev.isFormatSupported(fmt):
                return _DEFAULT_SR, False, dev, fmt
            fmt_f32 = QAudioFormat()
            fmt_f32.setSampleRate(_DEFAULT_SR)
            fmt_f32.setChannelCount(_CHANNELS)
            fmt_f32.setSampleFormat(QAudioFormat.SampleFormat.Float)
            if dev.isFormatSupported(fmt_f32):
                return _DEFAULT_SR, True, dev, fmt_f32
            pref = dev.preferredFormat()
            sr = int(pref.sampleRate()) if pref.sampleRate() > 0 else _DEFAULT_SR
            use_float = pref.sampleFormat() == QAudioFormat.SampleFormat.Float
            fmt_alt = QAudioFormat()
            fmt_alt.setSampleRate(sr)
            fmt_alt.setChannelCount(_CHANNELS)
            fmt_alt.setSampleFormat(
                QAudioFormat.SampleFormat.Float
                if use_float
                else QAudioFormat.SampleFormat.Int16
            )
            if dev.isFormatSupported(fmt_alt):
                return sr, use_float, dev, fmt_alt
        return _DEFAULT_SR, False, dev, fmt

    def _start_audio_thread(self) -> None:
        if self._audio_device is None or self._audio_device.isNull():
            return
        thread = QThread()
        thread.setObjectName("omipAudioThread")
        worker = _AudioEngineWorker(self._mixer, self._audio_device, self._audio_format)
        worker.moveToThread(thread)
        self._cmdEnsureActive.connect(worker.ensure_active)
        self._cmdSuspend.connect(worker.suspend_if_idle)
        self._cmdStop.connect(worker.stop_if_empty)
        self._cmdRebindDevice.connect(worker.rebind_device)
        self._cmdShutdown.connect(worker.shutdown)
        thread.start(QThread.Priority.HighPriority)
        self._audio_thread = thread
        self._audio_worker = worker

    def _on_audio_outputs_changed(self) -> None:
        if self._is_shutdown:
            return
        try:
            new_dev = QMediaDevices.defaultAudioOutput()
            new_id = bytes(new_dev.id()) if not new_dev.isNull() else b""
        except Exception:  # noqa: BLE001
            return
        if new_id == self._audio_device_id:
            return
        self._audio_device_id = new_id
        self._audio_device = new_dev
        target_fmt = self._audio_format
        if not new_dev.isNull() and not new_dev.isFormatSupported(target_fmt):
            alt_fmt = QAudioFormat(self._audio_format)
            alt_fmt.setSampleFormat(
                QAudioFormat.SampleFormat.Int16
                if self._use_float
                else QAudioFormat.SampleFormat.Float
            )
            if new_dev.isFormatSupported(alt_fmt):
                target_fmt = alt_fmt
                self._audio_format = alt_fmt
                self._use_float = alt_fmt.sampleFormat() == QAudioFormat.SampleFormat.Float
                self._mixer.set_sample_format(self._use_float)
            else:
                new_dev = QAudioDevice()
        if self._audio_thread is None and not new_dev.isNull():
            self._start_audio_thread()
            if self._playing_intent:
                self._ensure_sink_active()
            return
        if self._audio_thread is not None and self._audio_thread.isRunning():
            log.info("检测到默认音频输出设备变化，正在无缝切换输出设备")
            self._cmdRebindDevice.emit(new_dev, target_fmt)

    @property
    def _has_hardware_engine(self) -> bool:
        return (
            self._audio_thread is not None
            and self._audio_thread.isRunning()
            and self._audio_worker is not None
            and not self._audio_worker.failed
        )

    def _ensure_sink_active(self) -> None:
        if self._has_hardware_engine:
            self._cmdEnsureActive.emit()

    def _suspend_sink(self) -> None:
        if self._has_hardware_engine:
            self._cmdSuspend.emit()

    def _stop_sink(self) -> None:
        if self._has_hardware_engine:
            self._cmdStop.emit()

    def prewarm_file(self, path: str | pathlib.Path) -> None:
        """导入音频后在后台预解码非 WAV 文件，使首次点击播放秒开（主线程零磁盘阻塞）。"""
        src = pathlib.Path(path)
        target_sr = self._sample_rate

        def _bg() -> None:
            if not src.is_file():
                return
            direct = _can_stream_directly(src, target_sr)
            if direct is not None:
                try:
                    direct.close()
                except Exception:  # noqa: BLE001
                    pass
                return
            _ensure_cached_wav(src, target_sr)

        _PREPARE_POOL.submit(_bg)

    # ------------------------------------------------------------------
    # 播放源管理
    # ------------------------------------------------------------------
    @property
    def sources(self) -> list[AudioSource]:
        return list(self._sources)

    @property
    def players(self) -> list:
        """底层轨道代理列表（与 ``sources`` 同序）。"""
        return list(self._players)

    @property
    def has_media(self) -> bool:
        return bool(self._sources)

    @staticmethod
    def _key(path) -> str:
        return _norm_key(path)

    def _rebuild_proxies(self) -> None:
        n = len(self._sources)
        self._players = [_SourcePlayerProxy(self, i) for i in range(n)]
        self._outputs = [_SourceOutputProxy(self, i) for i in range(n)]

    def _on_track_ready_from_worker(self, _frames: int) -> None:
        try:
            self._trackReady.emit()
        except RuntimeError:
            pass

    def _on_track_ready(self) -> None:
        max_f = self._mixer.refresh_max_frames()
        dur = max_f / float(self._sample_rate) if max_f > 0 else 0.0
        all_ready = all(not tr.preparing for tr in self._tracks)
        if dur > 0 and (dur > self._duration or (all_ready and abs(dur - self._duration) > 1e-3)):
            self._duration = dur
            self.durationChanged.emit(self._duration)

    def set_sources(self, sources: list[AudioSource]) -> None:
        """整体替换播放源；保留各角色音量 / 混音比例 / 独奏设置。"""
        self._setting_sources = True
        self._playing_intent = False
        self._paused = False
        self._timer.stop()
        self._mixer.set_playing(False)
        self._suspend_sink()

        for key in self._in_use_keys:
            unregister(key)

        new_sources = [s for s in sources if s and s.path]
        self._sources = new_sources
        self._solo_keys = {s.key for s in self._sources if s.solo and s.key}
        self._in_use_keys = [register(s.path) for s in self._sources]

        new_tracks = [
            _TrackStream(
                s,
                self._sample_rate,
                self._gain_for(s),
                on_ready=self._on_track_ready_from_worker,
            )
            for s in self._sources
        ]
        old_tracks = self._mixer.set_tracks(new_tracks, reset_pos=True, playing=False)
        self._tracks = new_tracks
        for tr in old_tracks:
            tr.close()

        if not self._sources:
            self._stop_sink()

        self._rebuild_proxies()
        self._duration = self._compute_duration()
        self._setting_sources = False
        self.durationChanged.emit(self._duration)
        self._last_ui_emit = time.monotonic()
        self.positionChanged.emit(0.0)
        self.stateChanged.emit("stopped")
        self.sourcesChanged.emit(list(self._sources))

    def update_sources(self, sources: list[AudioSource]) -> None:
        """增量更新播放源：在当前采样帧无缝增删音轨，0 漂移、不重启、不卡顿。"""
        new_sources = [s for s in sources if s and s.path]
        old_by_key = {tr.norm_key: tr for tr in self._tracks}
        playing = self._playing_intent

        for key in self._in_use_keys:
            unregister(key)
        self._sources = new_sources
        self._solo_keys = {s.key for s in self._sources if s.solo and s.key}
        self._in_use_keys = [register(s.path) for s in self._sources]

        kept_tracks: list[_TrackStream] = []
        reused_ids: set[int] = set()
        for source in self._sources:
            norm = self._key(source.path)
            existing = old_by_key.get(norm)
            gain = self._gain_for(source)
            if existing is not None and not existing.closed and id(existing) not in reused_ids:
                existing.source = source
                existing.gain = gain
                kept_tracks.append(existing)
                reused_ids.add(id(existing))
            else:
                kept_tracks.append(
                    _TrackStream(
                        source,
                        self._sample_rate,
                        gain,
                        on_ready=self._on_track_ready_from_worker,
                    )
                )

        old_tracks = self._mixer.set_tracks(
            kept_tracks, reset_pos=False, playing=playing
        )
        self._tracks = kept_tracks
        for tr in old_tracks:
            if id(tr) not in reused_ids:
                tr.close()

        self._rebuild_proxies()
        self._duration = self._compute_duration()
        stopped_now = False
        if playing and self._sources:
            self._ensure_sink_active()
            if not self._timer.isActive():
                self._timer.start()
        elif not self._sources:
            was_active = self._playing_intent or self._paused
            self._playing_intent = False
            self._paused = False
            self._timer.stop()
            self._mixer.seek_frame(0)
            self._stop_sink()
            stopped_now = was_active

        self.durationChanged.emit(self._duration)
        self._last_ui_emit = time.monotonic()
        self.positionChanged.emit(self.position())
        if stopped_now:
            self.stateChanged.emit("stopped")
        self.sourcesChanged.emit(list(self._sources))

    def set_original(self, path: str | pathlib.Path | None) -> None:
        """只播放原曲（兼容旧调用）。"""
        if not path:
            self.set_sources([])
            return
        self.set_sources([AudioSource(str(path), "original")])

    def set_midi_audio(self, path: str | pathlib.Path | None) -> None:
        """在保留原曲的基础上设置/清空 MIDI 轨。"""
        sources = [s for s in self._sources if s.role != "midi"]
        if path:
            sources.append(AudioSource(str(path), "midi"))
        self.set_sources(sources)

    def clear(self) -> None:
        self.set_sources([])

    def release_handles_under(self, directory: str | pathlib.Path) -> int:
        """线程安全地立即关闭指定目录下所有正在占用的音频文件句柄。

        供重新分离在覆盖同名 WAV 前调用（可在后台任务线程直接调用）：先在
        混音器锁内摘除并同步关闭 ``SoundFile`` 句柄，彻底避免 Windows
        ``os.replace`` 报 ``[WinError 5] 拒绝访问``，再投递信号同步主线程状态。
        """
        removed = self._mixer.detach_tracks_under(directory)
        if not removed:
            return 0
        removed_ids: set[int] = set()
        for tr in removed:
            removed_ids.add(id(tr))
            tr.close()
        if QThread.currentThread() == self.thread():
            self._on_handles_released(removed_ids)
        else:
            try:
                self._handlesReleased.emit(removed_ids)
            except RuntimeError:
                pass
        return len(removed)

    def _on_handles_released(self, removed_ids: set[int]) -> None:
        if not removed_ids or not any(id(tr) in removed_ids for tr in self._tracks):
            return
        kept_pairs = [
            (src, tr)
            for src, tr in zip(self._sources, self._tracks)
            if id(tr) not in removed_ids
        ]
        for key in self._in_use_keys:
            unregister(key)
        self._sources = [src for src, _ in kept_pairs]
        self._tracks = [tr for _, tr in kept_pairs]
        self._solo_keys = {s.key for s in self._sources if s.solo and s.key}
        self._in_use_keys = [register(s.path) for s in self._sources]
        self._rebuild_proxies()
        self._duration = self._compute_duration()
        if not self._sources:
            self._playing_intent = False
            self._paused = False
            self._timer.stop()
            self._stop_sink()
            self.durationChanged.emit(0.0)
            self._emit_position(0.0)
            self.stateChanged.emit("stopped")
        else:
            self._refresh_volumes()
            self.durationChanged.emit(self._duration)
        self.sourcesChanged.emit(list(self._sources))

    def shutdown(self) -> None:
        """退出应用时彻底停止音频线程与设备并释放所有文件句柄。"""
        if self._is_shutdown:
            return
        self._is_shutdown = True
        self._playing_intent = False
        self._paused = False
        try:
            self._timer.stop()
        except RuntimeError:
            pass
        self._mixer.set_playing(False)
        old_tracks = self._mixer.set_tracks([], reset_pos=True, playing=False)
        self._tracks = []
        self._sources = []
        self._players = []
        self._outputs = []
        for tr in old_tracks:
            tr.close()
        for key in self._in_use_keys:
            unregister(key)
        self._in_use_keys = []

        th = self._audio_thread
        self._audio_thread = None
        if th is not None:
            try:
                if th.isRunning():
                    try:
                        self._cmdShutdown.emit()
                    except RuntimeError:
                        th.quit()
                    if not th.wait(2000):
                        th.quit()
                        th.wait(1000)
            except RuntimeError:
                pass
        self._audio_worker = None

    # ------------------------------------------------------------------
    # 增益与混音计算
    # ------------------------------------------------------------------
    def _crossfade_active(self) -> bool:
        """只有同时存在原曲与 MIDI 源时，ORIG ↔ MIDI 比例才起作用。"""
        roles = {s.role for s in self._sources}
        return "original" in roles and "midi" in roles

    def _active_midi_count(self) -> int:
        """当前实际发声的 MIDI 分轨数（用于多轨等功率余量缩放）。"""
        count = 0
        for s in self._sources:
            if s.role != "midi" or s.muted:
                continue
            if self._solo_keys and s.key and s.key not in self._solo_keys:
                continue
            count += 1
        return count

    def _gain_for(self, source: AudioSource) -> float:
        """计算某一路的最终增益（角色音量 × 混音比例 × 单轨音量 × 主音量）。"""
        if self._master_muted or source.muted:
            return 0.0
        if self._solo_keys and source.key and source.key not in self._solo_keys:
            return 0.0
        gain = float(self._role_volumes.get(source.role, 1.0)) * float(source.volume)
        if source.role == "midi":
            gain *= _MIDI_GAIN_BOOST
            # 多轨 MIDI（如 YourMT3+ 4–10 轨）每轨各自归一化到 -13 dBFS，
            # 直接等权相加会推爆混音总线；按 1/sqrt(N) 保持总响度稳定且不失真。
            n_midi = self._active_midi_count()
            if n_midi > 1:
                gain /= math.sqrt(float(n_midi))
        if self._crossfade_active():
            if source.role == "original":
                gain *= math.cos(self._mix * math.pi / 2.0)
            elif source.role == "midi":
                gain *= math.sin(self._mix * math.pi / 2.0)
        gain *= float(self._master_volume)
        return _clamp01(gain)

    def _refresh_volumes(self) -> None:
        gains = {
            id(tr): self._gain_for(src)
            for src, tr in zip(self._sources, self._tracks)
        }
        self._mixer.update_gains(gains)

    # ------------------------------------------------------------------
    # 音量 / 混音
    # ------------------------------------------------------------------
    def set_role_volume(self, role: str, value: float) -> None:
        self._role_volumes[role] = _clamp01(value)
        self._refresh_volumes()

    def set_original_volume(self, value: float) -> None:
        self.set_role_volume("original", value)

    def set_midi_volume(self, value: float) -> None:
        self.set_role_volume("midi", value)

    def set_stem_volume(self, value: float) -> None:
        self.set_role_volume("stem", value)

    def set_mix(self, value: float) -> None:
        """设置原曲 ↔ MIDI 相对比例（0 = 只有原曲，1 = 只有 MIDI）。"""
        self._mix = _clamp01(value)
        self._refresh_volumes()

    def mix(self) -> float:
        return self._mix

    def set_master_volume(self, value: float) -> None:
        self._master_volume = _clamp01(value)
        self._refresh_volumes()

    def master_volume(self) -> float:
        return self._master_volume

    def set_master_muted(self, muted: bool) -> None:
        self._master_muted = bool(muted)
        self._refresh_volumes()

    def master_muted(self) -> bool:
        return self._master_muted

    def set_loop_enabled(self, enabled: bool) -> None:
        self._loop_enabled = bool(enabled)
        self._mixer.set_loop(self._loop_enabled)

    def loop_enabled(self) -> bool:
        return self._loop_enabled

    def set_source_volume(self, path: str | pathlib.Path, value: float) -> bool:
        """单独调整某一路（按路径）的音量，不重启播放、零延迟生效。"""
        key = self._key(path)
        changed = False
        for source in self._sources:
            if self._key(source.path) == key:
                source.volume = _clamp01(value)
                changed = True
        if changed:
            self._refresh_volumes()
        return changed

    def set_source_muted(self, path: str | pathlib.Path, muted: bool) -> bool:
        """单独静音/恢复某一路（按路径），不重启播放、零延迟生效。"""
        key = self._key(path)
        changed = False
        for source in self._sources:
            if self._key(source.path) == key:
                source.muted = bool(muted)
                changed = True
        if changed:
            self._refresh_volumes()
        return changed

    def set_source_solo(self, path: str | pathlib.Path, solo: bool) -> bool:
        """单独独奏/取消独奏某一路（按路径），不重启播放、零延迟生效。"""
        key = self._key(path)
        changed = False
        for source in self._sources:
            if self._key(source.path) == key:
                source.solo = bool(solo)
                changed = True
        if changed:
            self._solo_keys = {s.key for s in self._sources if s.solo and s.key}
            self._refresh_volumes()
        return changed

    def clear_solo(self) -> None:
        """取消所有独奏，恢复正常混音。"""
        self._solo_keys.clear()
        for source in self._sources:
            source.solo = False
        self._refresh_volumes()

    def solo_keys(self) -> set[str]:
        return set(self._solo_keys)

    def set_role_muted(self, role: str, muted: bool) -> int:
        """按角色整体静音/恢复（原曲 / MIDI / 音轨），不重启播放。"""
        changed = 0
        for source in self._sources:
            if source.role == role:
                source.muted = bool(muted)
                changed += 1
        if changed:
            self._refresh_volumes()
        return changed

    def role_muted(self, role: str) -> bool:
        return any(s.role == role and s.muted for s in self._sources)

    def role_volume(self, role: str) -> float:
        return self._role_volumes.get(role, 1.0)

    def original_volume(self) -> float:
        return self.role_volume("original")

    def midi_volume(self) -> float:
        return self.role_volume("midi")

    # ------------------------------------------------------------------
    # 播放控制
    # ------------------------------------------------------------------
    @property
    def is_playing(self) -> bool:
        return self._playing_intent and bool(self._sources)

    @property
    def play_intent(self) -> bool:
        return self._playing_intent

    def _compute_duration(self) -> float:
        max_f = self._mixer.refresh_max_frames()
        return max_f / float(self._sample_rate) if max_f > 0 else 0.0

    def position(self) -> float:
        """统一播放时钟（秒）：由唯一混音器帧计数器直接换算。"""
        if not self._sources:
            return 0.0
        pos = self._mixer.frame_pos() / float(self._sample_rate)
        dur = self.duration()
        if dur > 0:
            return min(max(0.0, pos), dur)
        return max(0.0, pos)

    def duration(self) -> float:
        """全局时间轴时长：所有源中的最大时长（秒）。"""
        if self._duration <= 0.0 and self._tracks:
            cur = self._compute_duration()
            if cur > self._duration:
                self._duration = cur
        return self._duration

    def play(self) -> None:
        if not self._sources:
            return
        max_f = self._mixer.refresh_max_frames()
        dur = max_f / float(self._sample_rate) if max_f > 0 else 0.0
        if dur > self._duration:
            self._duration = dur
        if max_f > 0 and self._mixer.frame_pos() >= max_f:
            self._mixer.seek_frame(0)
        self._playing_intent = True
        self._paused = False
        self._refresh_volumes()
        self._mixer.set_playing(True)
        self._ensure_sink_active()
        self._play_started_at = time.monotonic()
        self._last_headless_tick = self._play_started_at
        self._timer.start()
        self._emit_position(self.position())
        self.stateChanged.emit("playing")

    def pause(self) -> None:
        if not self._sources:
            return
        self._playing_intent = False
        self._paused = True
        self._mixer.set_playing(False)
        self._suspend_sink()
        self._timer.stop()
        self._emit_position(self.position())
        self.stateChanged.emit("paused")

    def stop(self) -> None:
        self._playing_intent = False
        self._paused = False
        self._timer.stop()
        self._mixer.set_playing(False)
        self._mixer.seek_frame(0)
        self._suspend_sink()
        self._emit_position(0.0)
        self.stateChanged.emit("stopped")

    def seek(self, seconds: float) -> None:
        try:
            sec = float(seconds)
        except (TypeError, ValueError):
            return
        if not math.isfinite(sec):
            return
        duration = self.duration()
        if duration > 0:
            sec = min(max(0.0, sec), duration)
        else:
            sec = max(0.0, sec)
        self._mixer.seek_frame(int(round(sec * self._sample_rate)))
        self._emit_position(sec)

    def _emit_position(self, seconds: float) -> None:
        self._last_ui_emit = time.monotonic()
        self._last_position_emitted = seconds
        self.positionChanged.emit(seconds)

    def toggle(self) -> None:
        if self.is_playing:
            self.pause()
        else:
            self.play()

    # ------------------------------------------------------------------
    # 定时推进 UI 播放头 & 处理自然结束
    # ------------------------------------------------------------------
    def _sync(self) -> None:
        if not self._sources or not self._playing_intent:
            return
        now = time.monotonic()

        # 无可用音频硬件时的兜底墙钟（确保无声卡测试机/拔掉声卡后也能准确接管而不跳爆）
        if not self._has_hardware_engine:
            dt = max(0.0, now - self._last_headless_tick)
            self._last_headless_tick = now
            self._mixer.advance_headless(int(round(dt * self._sample_rate)))
        else:
            self._last_headless_tick = now

        frame_pos, max_f, eof = self._mixer.clock_snapshot()
        if max_f > 0:
            dur = max_f / float(self._sample_rate)
            if dur > self._duration:
                self._duration = dur
                self.durationChanged.emit(self._duration)
        pos = frame_pos / float(self._sample_rate)
        if self._duration > 0:
            pos = min(max(0.0, pos), self._duration)
        else:
            pos = max(0.0, pos)

        if eof:
            self._timer.stop()
            self._playing_intent = False
            self._paused = False
            self._suspend_sink()
            self._emit_position(pos)
            self.stateChanged.emit("stopped")
            return

        if now - self._last_ui_emit >= _UI_EMIT_INTERVAL_S:
            self._emit_position(pos)
