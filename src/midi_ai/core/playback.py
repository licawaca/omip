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

#: MIDI 渲染格式 / 缓存键版本。算法从「只做峰值归一化」升级为
#: 「有效区段 RMS 响度归一化 + tanh 软限幅」，输出文件名带上该后缀，
#: 旧的“小音量预览 WAV”不会再被新结果复用，避免旧缓存掩盖修复效果。
MIDI_RENDER_VERSION = "rms-v3"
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
        target_peak: float = 0.95,
        max_gain: float = 64.0,
        target_rms_dbfs: float = -13.0,
        max_gain_db: float = 36.0,
        limiter_knee: float = 0.75,
        limiter_ceiling: float = 0.95,
        silence_floor: float = 1e-3,
        max_polyphony: int = 96,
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
        #: 有效（非静音）区段的 RMS 响度目标，-13 dBFS 落在商业原曲常见区间。
        self.target_rms_dbfs = float(target_rms_dbfs)
        #: 单次最大增益 +36 dB：TinySoundFont 干声非常轻（velocity 64 稀疏旋律
        #: 有效 RMS 实测约 -46 dBFS），要落到商业级 RMS 需要 ~+33~36 dB。
        #: 上限固定 + 有效区段门控 + tanh 软限幅，避免把数字静音放大成底噪墙。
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
    ) -> pathlib.Path:
        """把 MIDI 渲染为 PCM16 立体声 WAV。

        默认做「有效区段 RMS 响度归一化」+ tanh 软限幅：先把非静音区段的
        RMS 拉到 ``target_rms_dbfs``（单次增益不超过 ``max_gain_db``），
        再由软限幅把最终峰值压在 ``min(target_peak, limiter_ceiling)`` 以内。
        只影响试听 WAV，不修改 MIDI 音符力度或导出数据。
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

        # 磁盘缓存：同一 MIDI + 同一输出路径已渲染过（且未更换更晚修改的音色）直接复用。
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

        try:
            import tinysoundfont  # noqa: PLC0415
        except Exception as exc:
            raise RenderError(f"tinysoundfont 不可用：{exc}") from exc

        duration = self.midi_duration(src)
        total_frames = int((duration + self.tail_seconds) * self.sample_rate)
        if total_frames <= 0:
            raise RenderError("渲染时长为 0")

        try:
            synth, synth_lock = _get_synth(
                self.soundfont_path, self.sample_rate, max_voices=self.max_polyphony
            )
        except Exception as exc:
            raise RenderError(f"TinySoundFont 初始化失败：{exc}") from exc

        # 第一遍：合成到 float32 临时文件，同时统计真实峰值与有效区段 RMS。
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
                try:
                    with open(tmp, "wb") as fh:
                        while written < total_frames:
                            if cancel_cb is not None and cancel_cb():
                                raise TaskCancelled("用户取消渲染")
                            n = min(chunk_frames, total_frames - written)
                            buf = synth.generate(n)
                            raw = np.frombuffer(buf, dtype=np.float32)
                            if raw.size != n * 2:
                                raw = np.resize(raw, n * 2)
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
                                progress_cb(frac * 0.9, "渲染 MIDI 音频")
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

        # 第二遍：有效区段 RMS 响度归一化 + 软限幅，写出 PCM16。
        active_rms = (
            (active_sq / active_count) ** 0.5 if active_count > 0 else 0.0
        )
        scale = self.gain
        cap_linear = min(self.max_gain, 10.0 ** (self.max_gain_db / 20.0))
        eff_cap = max(0.0, self.gain * cap_linear)
        target_amp = 10.0 ** (self.target_rms_dbfs / 20.0)
        calibration_passes = 0
        if self.normalize:
            if active_rms > 1e-9:
                scale = self.gain * min(target_amp / active_rms, cap_linear)
            elif peak > 1e-6:
                # 全静音但合成器有噪声等边角情况，退回旧峰值归一化行为
                scale = self.gain * min(eff_target_peak / peak, cap_linear)
        ceiling = max(0.05, min(self.limiter_ceiling, eff_target_peak))
        knee = min(self.limiter_knee, 0.85 * ceiling)

        # 迭代校准：软限幅会压低实际 RMS，线性预测往往偏乐观；用同一份
        # float32 临时文件流式试算，把「限幅后有效区段 RMS」拉到目标附近。
        if self.normalize and active_rms > 1e-9:
            try:
                for _ in range(4):
                    if cancel_cb is not None and cancel_cb():
                        raise TaskCancelled("用户取消渲染")
                    _p, measured_rms, measured_count = _measure_limited_pass(
                        tmp, scale, knee, ceiling, self.silence_floor, chunk_frames
                    )
                    calibration_passes += 1
                    if measured_count == 0 or measured_rms <= 1e-12:
                        break
                    ratio = target_amp / measured_rms
                    if abs(ratio - 1.0) <= 0.01:
                        break
                    ratio = max(0.5, min(2.0, ratio))
                    next_scale = min(scale * ratio, eff_cap)
                    if abs(next_scale - scale) <= 1e-6:
                        break
                    scale = next_scale
            except TaskCancelled:
                _unlink(tmp)
                raise
            except Exception as exc:
                _unlink(tmp)
                raise RenderError(f"响度校准失败：{exc}") from exc

        final_peak = 0.0
        final_sq = 0.0
        final_count = 0
        # 先写临时 WAV 再原子替换，避免渲染子进程被 kill() 中断后留下半截 WAV 被误判为缓存命中
        out_tmp = out.with_name(f".{out.name}{tag}.wav.tmp")
        last_reported = -1.0
        try:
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
                    done += x.size // 2
                    frac = min(1.0, done / max(1, total_frames))
                    if progress_cb and frac - last_reported >= 0.01:
                        last_reported = frac
                        progress_cb(0.9 + frac * 0.1, "归一化 MIDI 音频")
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
    ) -> pathlib.Path:
        """直接把 ``MidiProject`` 渲染为 WAV（先写临时 MIDI）。"""
        import tempfile  # noqa: PLC0415
        from .midi_project import export_midi  # noqa: PLC0415

        fd, raw_tmp = tempfile.mkstemp(suffix=".mid", prefix="midi_ai_")
        os.close(fd)
        tmp = pathlib.Path(raw_tmp)
        try:
            export_midi(project, tmp)
            return self.render(tmp, out_path, progress_cb=progress_cb, cancel_cb=cancel_cb)
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass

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
            export_midi(sub, tmp_mid)

            def _cb(frac: float, msg: str, _i: int = i) -> None:
                if progress_cb is not None:
                    progress_cb((_i + frac) / total, msg)

            try:
                self.render(
                    tmp_mid, out, progress_cb=_cb, cancel_cb=cancel_cb,
                    target_peak_override=target_peak,
                )
            finally:
                _unlink(tmp_mid)
            paths.append(out)
        return paths
