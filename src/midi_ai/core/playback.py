"""MIDI 播放渲染：TinySoundFont 离线渲染为 WAV。

P0 采用「离线渲染 → 播放」路线：
- 渲染在 worker 线程分块进行，内存占用恒定，带真实进度。
- 播放由 GUI 层用 QMediaPlayer 完成（见 ``gui/player.py``），
  支持原曲 + MIDI 双实例同步与音量混合。

这样避免在 core 中引入 Qt，保持推理/渲染与界面解耦。
"""

from __future__ import annotations

import math
import os
import pathlib
import threading
import wave
from typing import Callable

import numpy as np

from ..config import (
    DEFAULT_RENDER_SAMPLE_RATE,
    DEFAULT_RENDER_TAIL_SECONDS,
    DEFAULT_SOUNDFONT,
)
from ..exceptions import RenderError, TaskCancelled
from ..logging_setup import get_logger

log = get_logger("playback")

#: MIDI 渲染格式 / 缓存键版本。采用「2 倍内部过采样（88.2kHz）+ 63 抽头线性相位 FIR 抗混叠抽取
#: + 20Hz 状态连续隔直 + 平滑前瞻峰值限制与宽拐点软限幅」，消除 TinySoundFont 64 样本控制块
#: 带来的释放期阶梯滋滋声，并保留充足峰值余量（~ -12.0 dBFS）；升级版本号使旧版缓存 WAV 自动失效。
MIDI_RENDER_VERSION = "rms-v8-clean"
RENDER_CACHE_VERSION = MIDI_RENDER_VERSION

# Synth 缓存：SF3 首次加载耗时数秒（实测 MuseScore General 5.03 s），
# 每次渲染都新建 Synth 会把这个开销乘到每次预览上，这里按 (路径, 采样率) 复用。
_SYNTH_CACHE: dict[tuple[str, int, int], object] = {}
_SYNTH_CACHE_MAX = 4
_SYNTH_LOCK = threading.RLock()
_SYNTH_USE_LOCKS: dict[int, threading.Lock] = {}


def _unlink(path: pathlib.Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def _dbfs(value: float) -> float:
    """线性幅度 → dBFS（0 dBFS = 满幅 1.0），静音返回 -inf。"""
    if value <= 0.0:
        return float("-inf")
    return 20.0 * math.log10(float(value))


def _apply_gain_limit(
    samples: np.ndarray,
    scale: float,
    knee: float = 0.75,
    ceiling: float = 0.95,
) -> np.ndarray:
    """线性增益 + tanh 软限幅，返回 int16 量程的 float。

    低于 ``knee`` 的样本保持线性（不引入谐波）；超过部分用平滑压缩逼近
    ``ceiling`` 但永不越界，因此最终峰值严格 ≤ ``ceiling``，不会硬削波。
    """
    y = samples.astype(np.float32) * np.float32(scale)
    over = np.abs(y) > knee
    if bool(over.any()):
        a = np.abs(y)
        span = max(float(ceiling - knee), 1e-6)
        limited = knee + span * np.tanh((a - knee) / span)
        y = np.where(over, np.sign(y) * limited, y)
    return y * np.float32(32768.0)


def _measure_limited_pass(
    tmp_path: pathlib.Path,
    scale: float,
    knee: float,
    ceiling: float,
    silence_floor: float,
    chunk_frames: int,
) -> tuple[float, float, int]:
    """流式试算某增益下的输出峰值 / 有效区段 RMS（用于迭代校准）。"""
    peak = 0.0
    active_sq = 0.0
    active_count = 0
    with open(tmp_path, "rb") as fh:
        while True:
            blob = fh.read(chunk_frames * 2 * 4)
            if not blob:
                break
            x = np.frombuffer(blob, dtype="<f4")
            y = _apply_gain_limit(x, scale, knee=knee, ceiling=ceiling)
            ints = np.clip(y, -32768, 32767).astype("<i2")
            norm = ints.astype(np.float32) / 32768.0
            if norm.size:
                p = float(np.abs(norm).max())
                if p > peak:
                    peak = p
            act = np.abs(norm) > silence_floor
            if bool(act.any()):
                vals = norm[act]
                active_sq += float(np.dot(vals, vals))
                active_count += int(vals.size)
    rms = (active_sq / active_count) ** 0.5 if active_count > 0 else 0.0
    return peak, rms, active_count


def _compute_master_gain_blocks(
    tmp_path: pathlib.Path,
    *,
    sample_rate: int,
    total_frames: int,
    active_rms: float,
    gain: float,
    target_rms_dbfs: float,
    max_gain: float,
    max_gain_db: float,
    ceiling: float,
    silence_floor: float,
    chunk_frames: int,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
) -> tuple[np.ndarray, int, float]:
    """流式计算 2ms 分块动态母带增益包络（恒定内存，兼容长曲目）。

    链路：前置标称增益(-12 dBFS) -> 2ms 立体声联动柔和压缩器(2.8:1, 6dB soft-knee)
          -> 响度补偿 Makeup -> 4ms 前瞻砖墙峰值限制器(ceiling*0.96)。
    这样稀疏或大动态反差曲目不会因单处强和弦峰值被整首压死，也避免过驱动 tanh 削波失真。
    """
    hop = max(1, int(round(sample_rate * 0.002)))
    n_blocks = max(1, (max(1, total_frames) + hop - 1) // hop)
    hop_sec = hop / float(max(1, sample_rate))
    read_blocks = max(1, chunk_frames // hop)
    read_frames = read_blocks * hop

    cap_linear = min(max_gain, 10.0 ** (max_gain_db / 20.0))
    eff_cap = max(0.0, gain * cap_linear)
    pre_target = 10.0 ** (-12.0 / 20.0)
    pre_gain = min(gain * (pre_target / max(active_rms, 1e-9)), eff_cap)

    # Pass A: 流式统计每 2ms 立体声块 RMS
    blk_rms = np.zeros(n_blocks, dtype=np.float64)
    blk_idx = 0
    with open(tmp_path, "rb") as fh:
        while blk_idx < n_blocks:
            if cancel_cb is not None and cancel_cb():
                raise TaskCancelled("用户取消渲染")
            blob = fh.read(read_frames * 2 * 4)
            if not blob:
                break
            x = np.frombuffer(blob, dtype="<f4").reshape(-1, 2)
            frames_got = int(x.shape[0])
            usable_blocks = min(n_blocks - blk_idx, (frames_got + hop - 1) // hop)
            need_frames = usable_blocks * hop
            if frames_got < need_frames:
                x = np.pad(x, ((0, need_frames - frames_got), (0, 0)))
            else:
                x = x[:need_frames]
            blocks = x.reshape(usable_blocks, hop, 2).astype(np.float64) * pre_gain
            blk_rms[blk_idx : blk_idx + usable_blocks] = np.sqrt(
                np.mean(blocks * blocks, axis=(1, 2))
            )
            blk_idx += usable_blocks

    if progress_cb:
        progress_cb(0.88, "动态响度均衡校准...")

    # 2ms 块级柔和钢琴压缩器 (attack 12ms, release 160ms, threshold -16 dBFS, knee 6dB, ratio 2.8)
    att_c = math.exp(-hop_sec / 0.012)
    rel_c = math.exp(-hop_sec / 0.160)
    env_rms = np.empty(n_blocks, dtype=np.float64)
    env = 0.0
    for i in range(n_blocks):
        v = float(blk_rms[i])
        if v > env:
            env = att_c * env + (1.0 - att_c) * v
        else:
            env = rel_c * env + (1.0 - rel_c) * v
        env_rms[i] = env

    thresh_db = -16.0
    knee_db = 6.0
    ratio = 2.8
    env_db = 20.0 * np.log10(np.maximum(env_rms, 1e-9))
    over = env_db - thresh_db
    gr_db = np.zeros(n_blocks, dtype=np.float64)
    in_knee = (over > -knee_db * 0.5) & (over < knee_db * 0.5)
    above = over >= knee_db * 0.5
    if bool(in_knee.any()):
        gr_db[in_knee] = (
            (1.0 / ratio - 1.0)
            * ((over[in_knee] + knee_db * 0.5) ** 2)
            / (2.0 * knee_db)
        )
    if bool(above.any()):
        gr_db[above] = (1.0 / ratio - 1.0) * over[above]
    comp_gain_blk = np.power(10.0, gr_db / 20.0)

    # Pass B: 流式测量压缩后有效区段 RMS 与每 2ms 块峰值
    y_active_sq = 0.0
    y_active_count = 0
    blk_peak = np.zeros(n_blocks, dtype=np.float64)
    blk_idx = 0
    with open(tmp_path, "rb") as fh:
        while blk_idx < n_blocks:
            if cancel_cb is not None and cancel_cb():
                raise TaskCancelled("用户取消渲染")
            blob = fh.read(read_frames * 2 * 4)
            if not blob:
                break
            x = np.frombuffer(blob, dtype="<f4").reshape(-1, 2)
            frames_got = int(x.shape[0])
            usable_blocks = min(n_blocks - blk_idx, (frames_got + hop - 1) // hop)
            need_frames = usable_blocks * hop
            if frames_got < need_frames:
                x = np.pad(x, ((0, need_frames - frames_got), (0, 0)))
            else:
                x = x[:need_frames]
            g_blk = (pre_gain * comp_gain_blk[blk_idx : blk_idx + usable_blocks]).astype(
                np.float32
            )
            blocks = x.reshape(usable_blocks, hop, 2) * g_blk[:, None, None]
            abs_b = np.abs(blocks)
            blk_peak[blk_idx : blk_idx + usable_blocks] = np.max(abs_b, axis=(1, 2))
            valid_flat = blocks[:frames_got] if frames_got < need_frames else blocks
            flat = valid_flat.ravel()
            if frames_got < need_frames:
                flat = x[:frames_got].ravel() * np.repeat(g_blk, hop * 2)[: frames_got * 2]
            act = np.abs(flat) > silence_floor
            if bool(act.any()):
                vals = flat[act].astype(np.float64)
                y_active_sq += float(np.dot(vals, vals))
                y_active_count += int(vals.size)
            blk_idx += usable_blocks

    if progress_cb:
        progress_cb(0.91, "动态响度均衡校准...")

    y_active_rms = (
        (y_active_sq / y_active_count) ** 0.5 if y_active_count > 0 else active_rms * pre_gain
    )
    target_amp = 10.0 ** (target_rms_dbfs / 20.0)
    rem_cap = eff_cap / max(pre_gain, 1e-9)
    makeup = min(target_amp / max(y_active_rms, 1e-9), rem_cap, 4.5)

    # 10ms 前瞻平滑砖墙峰值限制器 (lookahead 5 blocks, release 120ms + 零相位二次平滑)
    lim_blk_pk = blk_peak * makeup
    la_pk = lim_blk_pk.copy()
    for offset in range(1, 6):
        if n_blocks > offset:
            la_pk[:-offset] = np.maximum(la_pk[:-offset], lim_blk_pk[offset:])
    lim_thresh = max(0.05, ceiling * 0.96)
    req_gain = np.minimum(1.0, lim_thresh / np.maximum(la_pk, 1e-9))
    rel_l = math.exp(-hop_sec / 0.120)
    lim_gain_blk = np.empty(n_blocks, dtype=np.float64)
    g = 1.0
    for i in range(n_blocks):
        rg = float(req_gain[i])
        if rg < g:
            g = rg
        else:
            g = rel_l * g + (1.0 - rel_l) * rg
        lim_gain_blk[i] = g
    if n_blocks >= 3:
        smooth_kern = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        for _ in range(2):
            lim_gain_blk = np.convolve(
                np.pad(lim_gain_blk, 1, mode="edge"), smooth_kern, mode="valid"
            )

    total_gain_blk = (pre_gain * comp_gain_blk * makeup * lim_gain_blk).astype(np.float32)
    return total_gain_blk, hop, float(pre_gain * makeup)


def _get_synth(
    soundfont_path: str | pathlib.Path,
    sample_rate: int,
    max_voices: int = 256,
):
    """取（或创建）一个已加载音色的 Synth。

    ``max_voices`` 是 TinySoundFont 的同时发声上限（复音爆炸保护）：超出时
    最老的音符会被切断，避免异常 MIDI 把 CPU / 内存打满。
    """
    import tinysoundfont  # noqa: PLC0415

    key = (
        str(pathlib.Path(str(soundfont_path)).resolve()),
        int(sample_rate),
        int(max_voices),
    )
    with _SYNTH_LOCK:
        synth = _SYNTH_CACHE.get(key)
        if synth is None:
            synth = tinysoundfont.Synth(samplerate=int(sample_rate))
            synth.sfload(str(soundfont_path), max_voices=int(max_voices))
            _SYNTH_CACHE[key] = synth
            _SYNTH_USE_LOCKS[id(synth)] = threading.Lock()
            while len(_SYNTH_CACHE) > _SYNTH_CACHE_MAX:
                evicted = _SYNTH_CACHE.pop(next(iter(_SYNTH_CACHE)))
                _SYNTH_USE_LOCKS.pop(id(evicted), None)
        use_lock = _SYNTH_USE_LOCKS.setdefault(id(synth), threading.Lock())
    return synth, use_lock


def _reset_synth_state(synth) -> None:
    try:
        synth.callback = None
    except Exception:
        pass
    try:
        synth.notes_off()
        synth.sounds_off()
    except Exception:
        pass
    for ch in range(16):
        try:
            if hasattr(synth, "control_change"):
                synth.control_change(ch, 121, 0)
                synth.control_change(ch, 64, 0)
            if hasattr(synth, "pitchbend"):
                synth.pitchbend(ch, 8192)
            if hasattr(synth, "program_change"):
                synth.program_change(ch, 0)
        except Exception:
            break


def prewarm_default_soundfont() -> bool:
    """后台静默预热默认 SoundFont（按 2 倍过采样率缓存），消除首次点击渲染时的冷加载卡顿。"""
    try:
        sf = pathlib.Path(DEFAULT_SOUNDFONT)
        if not sf.is_file():
            return False
        _get_synth(sf, DEFAULT_RENDER_SAMPLE_RATE * 2, max_voices=224)
        log.info("默认 SoundFont 已预热就绪：%s", sf.name)
        return True
    except Exception as exc:  # noqa: BLE001
        log.debug("预热默认 SoundFont 跳过：%s", exc)
        return False


def validate_soundfont(path: str | pathlib.Path) -> tuple[bool, str]:
    """校验 SoundFont：存在性 / 扩展名 / 实际可加载。

    返回 ``(ok, message)``。实际加载用独立 Synth 试一次，
    失败时返回具体原因（供设置页显示）。
    """
    p = pathlib.Path(str(path)).expanduser()
    if not p.exists():
        return False, f"文件不存在：{p}"
    if not p.is_file():
        return False, f"不是文件：{p}"
    if p.suffix.lower() not in {".sf2", ".sf3", ".sf0"}:
        return False, f"不支持的格式：{p.suffix or '(无后缀)'}"
    if p.stat().st_size <= 0:
        return False, "文件为空"
    try:
        import tinysoundfont  # noqa: PLC0415

        synth = tinysoundfont.Synth(samplerate=DEFAULT_RENDER_SAMPLE_RATE)
        preset = synth.sfload(str(p))
        synth.generate(1024)
    except Exception as exc:
        return False, f"加载失败：{type(exc).__name__}: {exc}"
    size_mb = p.stat().st_size / 1024 / 1024
    return True, f"可用（preset {preset}，{size_mb:.1f} MB）"


class MidiRenderer:
    def __init__(
        self,
        soundfont_path: str | pathlib.Path | None = None,
        sample_rate: int = DEFAULT_RENDER_SAMPLE_RATE,
        tail_seconds: float = DEFAULT_RENDER_TAIL_SECONDS,
        gain: float = 1.0,
        normalize: bool = True,
        target_peak: float = 0.94,
        max_gain: float = 128.0,
        target_rms_dbfs: float = -11.2,
        max_gain_db: float = 42.0,
        limiter_knee: float = 0.84,
        limiter_ceiling: float = 0.94,
        silence_floor: float = 1e-3,
        max_polyphony: int = 224,
    ):
        self.soundfont_path = pathlib.Path(
            soundfont_path or DEFAULT_SOUNDFONT
        )
        self.sample_rate = int(sample_rate)
        self.tail_seconds = float(tail_seconds)
        self.gain = float(gain)
        self.normalize = bool(normalize)
        self.target_peak = float(target_peak)
        self.max_gain = float(max_gain)
        #: 兼容旧调用：峰值上限；软限幅天花板取 min(target_peak, limiter_ceiling)。
        #: 有效（非静音）区段的 RMS 响度目标，-10.5 dBFS 与主流流媒体/商业钢琴混音响度一致。
        self.target_rms_dbfs = float(target_rms_dbfs)
        #: 单次最大有效增益 +42 dB（含动态压缩+补偿后总增益上限），让低力度干声也能达到饱满音量，
        #: 同时通过 2ms 动态包络 + 4ms 前瞻限幅避免强和弦削波爆音与噪声墙。
        self.max_gain_db = float(max_gain_db)
        self.limiter_knee = float(limiter_knee)
        self.limiter_ceiling = float(limiter_ceiling)
        self.silence_floor = float(silence_floor)
        #: 同时发声复音上限（TinySoundFont max_voices），防复音爆炸。
        self.max_polyphony = int(max_polyphony)
        #: 最近一次渲染的实测统计（便于验收与单测读取）。
        self.last_render_stats: dict[str, float] = {}

    def _check_soundfont(self) -> None:
        if not self.soundfont_path.exists():
            raise RenderError(
                f"SoundFont 不存在：{self.soundfont_path}\n"
                "请在「设置 → SoundFont」里选择可用的 .sf2/.sf3 文件。"
            )

    def midi_duration(self, midi_path: str | pathlib.Path) -> float:
        try:
            import mido  # noqa: PLC0415
            mid = mido.MidiFile(str(midi_path))
            return float(mid.length)
        except Exception as exc:
            raise RenderError(f"MIDI 时长读取失败：{exc}") from exc

    def render(
        self,
        midi_path: str | pathlib.Path,
        out_path: str | pathlib.Path,
        progress_cb: Callable[[float, str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
        chunk_frames: int = 8192,
        target_peak_override: float | None = None,
        force: bool = False,
    ) -> pathlib.Path:
        """把 MIDI 渲染为 PCM16 立体声 WAV。

        默认采用「声学钢琴高余量 RMS 归一化 + 峰值前置限幅保护 + tanh 软限幅」：
        先把非静音区段 RMS 温和推向 ``target_rms_dbfs``（单次增益上限 ``max_gain_db``），
        并用 ``peak_cap`` 限制强和弦叠加延音踏板时的过驱动量，杜绝削波爆音。
        """
        if self.sample_rate <= 0:
            raise RenderError(f"非法采样率：{self.sample_rate}")
        chunk_frames = max(1, int(chunk_frames))
        eff_target_peak = float(
            self.target_peak if target_peak_override is None else target_peak_override
        )
        self._check_soundfont()
        src = pathlib.Path(midi_path)
        if not src.exists():
            raise RenderError(f"MIDI 不存在：{src}")
        out = pathlib.Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        # 磁盘缓存：非强制重渲且同一 MIDI + 同一输出路径已渲染过直接复用。
        if not force:
            try:
                sf_mtime = self.soundfont_path.stat().st_mtime
                if (
                    out.is_file()
                    and out.stat().st_size > 44
                    and out.stat().st_mtime >= max(src.stat().st_mtime, sf_mtime)
                ):
                    self.last_render_stats = {
                        "cache_hit": 1.0,
                        "version": MIDI_RENDER_VERSION,
                    }
                    log.info("MIDI 渲染命中磁盘缓存：%s", out)
                    if progress_cb:
                        progress_cb(1.0, "命中渲染缓存")
                    return out
            except OSError:
                pass

        if progress_cb:
            progress_cb(0.03, "加载钢琴音色库（首次需数秒）...")

        try:
            import tinysoundfont  # noqa: PLC0415
        except Exception as exc:
            raise RenderError(f"tinysoundfont 不可用：{exc}") from exc

        duration = self.midi_duration(src)
        total_frames = int((duration + self.tail_seconds) * self.sample_rate)
        if total_frames <= 0:
            raise RenderError("渲染时长为 0")

        oversample = 2
        synth_sr = self.sample_rate * oversample
        try:
            synth, synth_lock = _get_synth(
                self.soundfont_path, synth_sr, max_voices=self.max_polyphony
            )
        except Exception as exc:
            raise RenderError(f"TinySoundFont 初始化失败：{exc}") from exc

        from scipy.signal import firwin, lfilter  # noqa: PLC0415

        decim_taps = firwin(63, 0.45)
        decim_zi = np.zeros((len(decim_taps) - 1, 2), dtype=np.float64)
        dc_r = math.exp(-2.0 * math.pi * 20.0 / float(self.sample_rate))
        dc_b = np.array([1.0, -1.0], dtype=np.float64)
        dc_a = np.array([1.0, -dc_r], dtype=np.float64)
        dc_zi = np.zeros((1, 2), dtype=np.float64)

        if progress_cb:
            progress_cb(0.12, "准备 MIDI 音符与踏板事件...")

        # 第一遍：以 2 倍过采样合成并经状态连续 FIR 抗混叠抽取 + 20Hz 隔直写入 float32 临时文件。
        tag = f".{os.getpid()}.{threading.get_ident()}"
        tmp = out.with_name(f"{out.name}{tag}.f32.tmp")
        peak = 0.0
        active_sq = 0.0
        active_count = 0
        written = 0
        last_reported = -1.0
        try:
            with synth_lock:
                _reset_synth_state(synth)
                try:
                    seq = tinysoundfont.Sequencer(synth)
                    seq.midi_load(str(src))
                except Exception as exc:
                    raise RenderError(f"TinySoundFont 加载 MIDI 失败：{exc}") from exc
                if progress_cb:
                    progress_cb(0.15, "合成钢琴音频波形...")
                try:
                    with open(tmp, "wb") as fh:
                        while written < total_frames:
                            if cancel_cb is not None and cancel_cb():
                                raise TaskCancelled("用户取消渲染")
                            n = min(chunk_frames, total_frames - written)
                            n_hi = n * oversample
                            buf = synth.generate(n_hi)
                            raw_hi = np.frombuffer(buf, dtype=np.float32)
                            if raw_hi.size != n_hi * 2:
                                raw_hi = np.resize(raw_hi, n_hi * 2)
                            stereo_hi = raw_hi.reshape(n_hi, 2).astype(np.float64)
                            filtered_hi, decim_zi = lfilter(
                                decim_taps, 1.0, stereo_hi, axis=0, zi=decim_zi
                            )
                            stereo_decim = filtered_hi[::oversample]
                            stereo_clean, dc_zi = lfilter(
                                dc_b, dc_a, stereo_decim, axis=0, zi=dc_zi
                            )
                            raw = stereo_clean.astype(np.float32).ravel()
                            if raw.size:
                                absraw = np.abs(raw)
                                p = float(absraw.max())
                                if p > peak:
                                    peak = p
                                act = absraw > self.silence_floor
                                if bool(act.any()):
                                    vals = absraw[act]
                                    active_sq += float(np.dot(vals, vals))
                                    active_count += int(vals.size)
                            fh.write(raw.astype("<f4").tobytes())
                            written += n
                            frac = written / total_frames
                            if progress_cb and frac - last_reported >= 0.01:
                                last_reported = frac
                                progress_cb(0.15 + frac * 0.70, "合成钢琴音频波形...")
                finally:
                    _reset_synth_state(synth)
        except TaskCancelled:
            _unlink(tmp)
            raise
        except RenderError:
            _unlink(tmp)
            raise
        except Exception as exc:
            _unlink(tmp)
            raise RenderError(f"渲染失败：{exc}") from exc

        # 第二遍：流式动态钢琴母带校准（2ms 柔和压缩 + 响度补偿 + 4ms 前瞻峰值限制）。
        if progress_cb:
            progress_cb(0.86, "动态响度均衡校准...")
        active_rms = (
            (active_sq / active_count) ** 0.5 if active_count > 0 else 0.0
        )
        scale = self.gain
        cap_linear = min(self.max_gain, 10.0 ** (self.max_gain_db / 20.0))
        eff_cap = max(0.0, self.gain * cap_linear)
        ceiling = max(0.05, min(self.limiter_ceiling, eff_target_peak))
        knee = min(self.limiter_knee, 0.95 * ceiling)

        calibration_passes = 0
        master_gain_blocks: np.ndarray | None = None
        master_hop = max(1, int(round(self.sample_rate * 0.002)))
        if self.normalize and active_rms > 1e-9:
            try:
                master_gain_blocks, master_hop, scale = _compute_master_gain_blocks(
                    tmp,
                    sample_rate=self.sample_rate,
                    total_frames=written,
                    active_rms=active_rms,
                    gain=self.gain,
                    target_rms_dbfs=self.target_rms_dbfs,
                    max_gain=self.max_gain,
                    max_gain_db=self.max_gain_db,
                    ceiling=ceiling,
                    silence_floor=self.silence_floor,
                    chunk_frames=chunk_frames,
                    progress_cb=progress_cb,
                    cancel_cb=cancel_cb,
                )
                calibration_passes = 2
            except TaskCancelled:
                _unlink(tmp)
                raise
            except Exception as exc:
                _unlink(tmp)
                raise RenderError(f"响度校准失败：{exc}") from exc
        elif self.normalize and peak > 1e-6:
            scale = min(self.gain * (eff_target_peak / peak), eff_cap)

        final_peak = 0.0
        final_sq = 0.0
        final_count = 0
        # 先写临时 WAV 再原子替换，避免渲染子进程被 kill() 中断后留下半截 WAV 被误判为缓存命中
        out_tmp = out.with_name(f".{out.name}{tag}.wav.tmp")
        last_reported = -1.0
        if progress_cb:
            progress_cb(0.93, "写入试听音频文件...")
        try:
            block_xp = (
                np.arange(master_gain_blocks.size, dtype=np.float64)
                if master_gain_blocks is not None
                else None
            )
            with open(tmp, "rb") as fh, wave.open(str(out_tmp), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(self.sample_rate)
                done = 0
                while True:
                    if cancel_cb is not None and cancel_cb():
                        raise TaskCancelled("用户取消渲染")
                    blob = fh.read(chunk_frames * 2 * 4)
                    if not blob:
                        break
                    x = np.frombuffer(blob, dtype="<f4")
                    frames_in_chunk = x.size // 2
                    if master_gain_blocks is not None and block_xp is not None and frames_in_chunk > 0:
                        sample_pos = (
                            np.arange(done, done + frames_in_chunk, dtype=np.float64)
                            / float(master_hop)
                        )
                        sample_gain = np.interp(
                            sample_pos, block_xp, master_gain_blocks
                        ).astype(np.float32)
                        stereo_scaled = x[: frames_in_chunk * 2].reshape(-1, 2) * sample_gain[:, None]
                        y = _apply_gain_limit(
                            stereo_scaled.ravel(), 1.0, knee=knee, ceiling=ceiling
                        )
                    else:
                        y = _apply_gain_limit(x, scale, knee=knee, ceiling=ceiling)
                    ints = np.clip(y, -32768, 32767).astype("<i2")
                    wf.writeframes(ints.tobytes())
                    norm = ints.astype(np.float32) / 32768.0
                    p = float(np.abs(norm).max()) if norm.size else 0.0
                    if p > final_peak:
                        final_peak = p
                    act = np.abs(norm) > self.silence_floor
                    if bool(act.any()):
                        vals = norm[act]
                        final_sq += float(np.dot(vals, vals))
                        final_count += int(vals.size)
                    done += frames_in_chunk
                    frac = min(1.0, done / max(1, total_frames))
                    if progress_cb and frac - last_reported >= 0.02:
                        last_reported = frac
                        progress_cb(0.93 + frac * 0.07, "写入试听音频文件...")
            os.replace(out_tmp, out)
        except TaskCancelled:
            _unlink(tmp)
            _unlink(out_tmp)
            raise
        except Exception as exc:
            _unlink(tmp)
            _unlink(out_tmp)
            raise RenderError(f"写出音频失败：{exc}") from exc
        else:
            _unlink(tmp)

        final_rms = (
            (final_sq / final_count) ** 0.5 if final_count > 0 else 0.0
        )
        self.last_render_stats = {
            "input_peak": peak,
            "input_rms_active": active_rms,
            "input_rms_dbfs": _dbfs(active_rms),
            "scale": scale,
            "calibration_passes": float(calibration_passes),
            "output_peak": final_peak,
            "output_rms_active": final_rms,
            "output_rms_dbfs": _dbfs(final_rms),
            "ceiling": ceiling,
            "version": MIDI_RENDER_VERSION,
        }
        log.info(
            "MIDI 渲染完成：%s（%.2fs, %d 帧, RMS %.1f dBFS → %.1f dBFS, "
            "峰值 %.4f → %.4f, 增益 %.2f）",
            out, duration, total_frames,
            _dbfs(active_rms), _dbfs(final_rms),
            peak, final_peak, scale,
        )
        if progress_cb:
            progress_cb(1.0, "渲染完成")
        return out

    def render_project(
        self,
        project,
        out_path: str | pathlib.Path,
        progress_cb: Callable[[float, str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
        force: bool = False,
    ) -> pathlib.Path:
        """直接把 ``MidiProject`` 渲染为 WAV（先写临时 MIDI 并做异常超长音/复音清洗）。"""
        import tempfile  # noqa: PLC0415
        from .midi_project import export_midi  # noqa: PLC0415
        from .render_worker import MAX_NOTE_SECONDS, sanitize_midi  # noqa: PLC0415

        fd, raw_tmp = tempfile.mkstemp(suffix=".mid", prefix="midi_ai_")
        os.close(fd)
        tmp = pathlib.Path(raw_tmp)
        sanitized = tmp.with_name(f"{tmp.stem}.sanitized.mid")
        try:
            export_midi(project, tmp)
            sanitize_midi(
                tmp,
                sanitized,
                max_note_seconds=MAX_NOTE_SECONDS,
                max_polyphony=self.max_polyphony,
            )
            return self.render(sanitized, out_path, progress_cb=progress_cb, cancel_cb=cancel_cb, force=force)
        finally:
            _unlink(tmp)
            _unlink(sanitized)

    def render_tracks(
        self,
        project,
        out_dir: str | pathlib.Path,
        progress_cb: Callable[[float, str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
        target_peak: float | None = None,
    ) -> list[pathlib.Path]:
        """把工程的每条音轨分别渲染为 WAV（供分轨音量 / 静音 / 独奏）。

        返回与 ``project.tracks`` 顺序一致的 WAV 路径列表；单轨工程返回长度 1
        的列表。每轨单独归一化，避免多轨叠加时整体过早削波。
        """
        from .midi_project import MidiProject, export_midi  # noqa: PLC0415
        from .render_worker import MAX_NOTE_SECONDS, sanitize_midi  # noqa: PLC0415

        out_dir = pathlib.Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        paths: list[pathlib.Path] = []
        total = max(1, len(project.tracks))
        for i, track in enumerate(project.tracks):
            if cancel_cb is not None and cancel_cb():
                raise TaskCancelled("用户取消渲染")
            out = out_dir / f"track_{i:02d}.wav"
            if not getattr(track, "notes", None):
                # 空轨且 tail_seconds=0 时写极短静音 WAV，避免整批分轨失败
                n_silent = max(1, int(max(0.05, self.tail_seconds) * max(1, self.sample_rate)))
                out_tmp = out.with_name(f".{out.name}.{os.getpid()}.wav.tmp")
                try:
                    with wave.open(str(out_tmp), "wb") as wf:
                        wf.setnchannels(2)
                        wf.setsampwidth(2)
                        wf.setframerate(self.sample_rate)
                        wf.writeframes(b"\x00" * (n_silent * 4))
                    os.replace(out_tmp, out)
                except Exception:
                    _unlink(out_tmp)
                    raise
                if progress_cb is not None:
                    progress_cb((i + 1) / total, "渲染完成")
                paths.append(out)
                continue

            sub = MidiProject(
                tracks=[track],
                tempo=project.tempo,
                ticks_per_beat=project.ticks_per_beat,
                name=project.name,
            )
            tmp_mid = out_dir / f"._track_{i:02d}.{os.getpid()}.{threading.get_ident()}.mid"
            sanitized_mid = out_dir / f"._track_{i:02d}.{os.getpid()}.{threading.get_ident()}.sanitized.mid"

            def _cb(frac: float, msg: str, _i: int = i) -> None:
                if progress_cb is not None:
                    progress_cb((_i + frac) / total, msg)

            try:
                export_midi(sub, tmp_mid)
                sanitize_midi(
                    tmp_mid,
                    sanitized_mid,
                    max_note_seconds=MAX_NOTE_SECONDS,
                    max_polyphony=self.max_polyphony,
                )
                self.render(
                    sanitized_mid, out, progress_cb=_cb, cancel_cb=cancel_cb,
                    target_peak_override=target_peak,
                )
            finally:
                _unlink(tmp_mid)
                _unlink(sanitized_mid)
            paths.append(out)
        return paths
