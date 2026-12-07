"""音频导入与解码。

统一使用项目内 ffmpeg / ffprobe：

- ``probe_audio``  —— ffprobe 读取时长 / 采样率 / 声道 / 位深 / 容器格式。
- ``decode_wav``   —— 任意受支持格式 → PCM16 WAV（transkun / basic-pitch 输入）。
- ``decode_float`` —— 任意受支持格式 → float32 单声道 PCM（波形 / 分析）。
- ``AudioDecoder`` —— 带磁盘缓存的解码器，避免同一文件重复解码。

绝不修改或覆盖输入文件；所有中间产物写入 ``.cache/tmp``。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import wave
from dataclasses import dataclass, field

import numpy as np

from ..config import CACHE_DIR, FFMPEG, FFPROBE, TASK_DIR, TMP_DIR, ffmpeg_env
from ..exceptions import AudioDecodeError
from ..logging_setup import get_logger

log = get_logger("audio")


@dataclass
class AudioInfo:
    path: str
    duration: float
    sample_rate: int
    channels: int
    bit_depth: int | None = None
    codec: str = ""
    format_name: str = ""
    size_bytes: int = 0

    @property
    def is_stereo(self) -> bool:
        return self.channels >= 2

    def describe(self) -> str:
        bd = f"{self.bit_depth}bit" if self.bit_depth else "?"
        return (
            f"{self.duration:.2f}s · {self.sample_rate}Hz · "
            f"{self.channels}ch · {bd} · {self.codec or self.format_name}"
        )


def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    env = ffmpeg_env()
    if sys.platform == "win32":
        kwargs.setdefault("creationflags", getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        return subprocess.run(
            cmd,
            env=env,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **kwargs,
        )
    except FileNotFoundError as exc:
        raise AudioDecodeError(
            f"ffmpeg/ffprobe 未找到：{exc.filename}（预期路径 {FFMPEG.parent} 或系统 PATH）"
        ) from exc
    except subprocess.CalledProcessError as exc:
        err = (exc.stderr or b"").decode("utf-8", "replace").strip()
        raise AudioDecodeError(f"ffmpeg 调用失败：{err[:500]}") from exc


def _resolve_ffmpeg() -> str | None:
    """按用户零配置安装 → 随包 ``tools/ffmpeg`` → 系统 PATH 顺序解析 ffmpeg。"""
    from ..config import user_ffmpeg_dir  # noqa: PLC0415

    for cand in (user_ffmpeg_dir() / "ffmpeg.exe", user_ffmpeg_dir() / "ffmpeg", pathlib.Path(FFMPEG)):
        if cand.is_file():
            return str(cand)
    return shutil.which("ffmpeg")


def _resolve_ffprobe() -> str | None:
    """按用户零配置安装 → 随包 ``tools/ffmpeg`` → 系统 PATH 顺序解析 ffprobe。"""
    from ..config import user_ffmpeg_dir  # noqa: PLC0415

    for cand in (user_ffmpeg_dir() / "ffprobe.exe", user_ffmpeg_dir() / "ffprobe", pathlib.Path(FFPROBE)):
        if cand.is_file():
            return str(cand)
    return shutil.which("ffprobe")


def ffmpeg_available() -> bool:
    """随包 ``tools/ffmpeg`` 或系统 PATH 中的 ffmpeg / ffprobe 是否就位。

    打包态不随包分发 ffmpeg（GPL）：用户安装到系统 PATH 后可直接生效；
    未安装时走 soundfile / torchaudio 回退。
    """
    return _resolve_ffmpeg() is not None and _resolve_ffprobe() is not None


def _probe_with_backend(p: pathlib.Path) -> AudioInfo:
    """无 ffprobe 时用 soundfile / torchaudio 读取元数据。"""
    duration = sample_rate = channels = 0
    bit_depth = None
    codec = ""
    format_name = ""
    try:
        import soundfile as sf  # noqa: PLC0415

        info = sf.info(str(p))
        sample_rate = int(info.samplerate)
        channels = int(info.channels)
        duration = float(info.frames) / max(1, sample_rate)
        codec = (info.format or "").lower()
        subtype = (info.subtype or "").upper()
        if subtype.startswith("PCM_") and subtype[4:].isdigit():
            bit_depth = int(subtype[4:])
        format_name = f"{info.format}/{info.subtype}".strip("/")
    except Exception:
        try:
            import torchaudio  # noqa: PLC0415

            info = torchaudio.info(str(p))
            sample_rate = int(info.sample_rate)
            channels = int(info.num_channels)
            duration = float(info.num_frames) / max(1, sample_rate)
            format_name = p.suffix.lstrip(".").lower()
        except Exception as exc:  # noqa: BLE001
            raise AudioDecodeError(
                f"回退探测音频失败（{p.name}）：{type(exc).__name__}: {exc}"
            ) from exc
    if sample_rate <= 0 or channels <= 0 or not math.isfinite(duration) or duration <= 0:
        raise AudioDecodeError(
            "回退解码无法确定音频参数（该格式可能不受 soundfile/torchaudio 支持）"
        )
    return AudioInfo(
        path=str(p.resolve()),
        duration=duration,
        sample_rate=sample_rate,
        channels=channels,
        bit_depth=bit_depth,
        codec=codec,
        format_name=format_name,
        size_bytes=p.stat().st_size,
    )


def _safe_float(val) -> float | None:
    if val is None:
        return None
    if isinstance(val, str) and val.strip().upper() in ("", "N/A", "NAN", "INF", "-INF"):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _safe_int(val) -> int:
    if val is None:
        return 0
    if isinstance(val, str) and val.strip().upper() in ("", "N/A"):
        return 0
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return 0


def probe_audio(path: str | pathlib.Path) -> AudioInfo:
    """读取音频元数据（优先 ffprobe，缺失时回退 soundfile/torchaudio）。"""
    p = pathlib.Path(path)
    if not p.exists():
        raise AudioDecodeError(f"文件不存在：{p}")

    if not ffmpeg_available():
        return _probe_with_backend(p)
    ffprobe_bin = _resolve_ffprobe()
    assert ffprobe_bin is not None

    cmd = [
        ffprobe_bin, "-v", "error",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(p),
    ]
    proc = _run(cmd)
    try:
        data = json.loads(proc.stdout.decode("utf-8", "replace"))
    except json.JSONDecodeError as exc:
        raise AudioDecodeError("ffprobe 输出解析失败") from exc

    streams = data.get("streams", [])
    fmt = data.get("format", {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if audio is None:
        raise AudioDecodeError("文件中没有音频流")

    duration = _safe_float(audio.get("duration")) or _safe_float(fmt.get("duration")) or 0.0
    if duration <= 0:
        # 部分容器（如部分 mp3）需要靠 bitrate 推算
        bitrate = _safe_float(fmt.get("bit_rate")) or _safe_float(audio.get("bit_rate")) or 0.0
        size = _safe_float(fmt.get("size")) or 0.0
        if size <= 0:
            try:
                size = float(p.stat().st_size)
            except OSError:
                size = 0.0
        if bitrate > 0 and size > 0:
            duration = size * 8.0 / bitrate
    if not math.isfinite(duration) or duration <= 0:
        raise AudioDecodeError("无法确定音频时长")

    sample_rate = _safe_int(audio.get("sample_rate"))
    channels = _safe_int(audio.get("channels"))
    if sample_rate <= 0 or channels <= 0:
        raise AudioDecodeError("无法确定采样率或声道数")

    bit_depth = audio.get("bits_per_sample")
    if bit_depth is None:
        bit_depth = audio.get("bits_per_raw_sample")
    bd_val = _safe_int(bit_depth)
    bit_depth = bd_val if bd_val > 0 else None

    size_bytes = _safe_int(fmt.get("size"))
    if size_bytes <= 0:
        try:
            size_bytes = p.stat().st_size
        except OSError:
            size_bytes = 0

    return AudioInfo(
        path=str(p.resolve()),
        duration=duration,
        sample_rate=sample_rate,
        channels=channels,
        bit_depth=bit_depth,
        codec=audio.get("codec_name", "") or "",
        format_name=fmt.get("format_name", "") or "",
        size_bytes=size_bytes,
    )


def _resample_numpy(data: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """轻量多声道重采样（(C, N) float32）：优先 scipy.signal.resample_poly，零 torch 依赖。"""
    if int(orig_sr) == int(target_sr) or data.shape[1] == 0:
        return data
    from math import gcd  # noqa: PLC0415
    from scipy.signal import resample_poly  # noqa: PLC0415

    g = gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    out = resample_poly(data, up, down, axis=1)
    return np.ascontiguousarray(out, dtype=np.float32)


def _read_with_soundfile(
    src: pathlib.Path,
    sample_rate: int | None = None,
    channels: int | None = None,
    *,
    max_seconds: float | None = None,
) -> tuple[np.ndarray, int] | None:
    """优先用纯 C libsndfile（soundfile）直接解码 WAV/MP3/FLAC/OGG/OPUS。

    避免导入 2 GB+ 的 torch/torchaudio DLL 触发 Python 导入锁导致导入音频时卡界面；
    仅对 libsndfile 不支持的格式（如 M4A/AAC/WMA）返回 None 回退 torchaudio。
    """
    try:
        import soundfile as sf  # noqa: PLC0415

        with sf.SoundFile(str(src), mode="r") as fh:
            sr = int(fh.samplerate)
            frames = -1
            if max_seconds is not None and max_seconds > 0 and sr > 0:
                frames = int(round(max_seconds * sr))
            arr = fh.read(frames=frames, dtype="float32", always_2d=True)
    except Exception:  # noqa: BLE001
        return None
    if arr.size == 0 or sr <= 0:
        return None
    # (N, C) -> (C, N)
    data = np.ascontiguousarray(arr.T, dtype=np.float32)
    if channels is not None:
        if data.shape[0] == 1 and channels == 2:
            data = np.repeat(data, 2, axis=0)
        elif data.shape[0] > 1 and channels == 1:
            data = data.mean(axis=0, keepdims=True)
        elif data.shape[0] > channels:
            data = data[:channels]
    if sample_rate is not None and int(sr) != int(sample_rate):
        data = _resample_numpy(data, sr, int(sample_rate))
        sr = int(sample_rate)
    return data, sr


def _temp_sibling(target: pathlib.Path, tag: str = ".tmp") -> pathlib.Path:
    return target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}{tag}")


def _unlink_quiet(path: pathlib.Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _decode_wav_backend(
    src: pathlib.Path,
    out: pathlib.Path,
    sample_rate: int | None,
    channels: int | None,
) -> None:
    """无 ffmpeg 时优先 soundfile 纯 C 解码写 PCM16 WAV，不支持格式再回退 torchaudio。"""
    if channels is not None and channels <= 0:
        raise AudioDecodeError(f"非法声道数：{channels}")
    sf_res = _read_with_soundfile(src, sample_rate=sample_rate, channels=channels)
    tmp_out = _temp_sibling(out, ".tmp.wav")
    if sf_res is not None:
        data, sr = sf_res
        if not np.isfinite(data).all():
            data = np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=-1.0)
        pcm = np.rint(np.clip(data, -1.0, 1.0) * 32767.0).astype("<i2")
        if pcm.ndim == 1:
            pcm = pcm[None, :]
        try:
            with wave.open(str(tmp_out), "wb") as wf:
                wf.setnchannels(int(pcm.shape[0]))
                wf.setsampwidth(2)
                wf.setframerate(int(sr))
                wf.writeframes(np.ascontiguousarray(pcm.T).tobytes())
            os.replace(tmp_out, out)
        except Exception:
            _unlink_quiet(tmp_out)
            raise
        return

    import torch  # noqa: PLC0415
    import torchaudio  # noqa: PLC0415

    waveform, sr = torchaudio.load(str(src))
    if waveform.numel() == 0 or sr <= 0:
        raise AudioDecodeError(f"音频内容为空：{src.name}")
    if channels is not None:
        if waveform.shape[0] == 1 and channels == 2:
            waveform = waveform.repeat(2, 1)
        elif waveform.shape[0] > 1 and channels == 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        elif waveform.shape[0] > channels:
            waveform = waveform[:channels]
    if sample_rate is not None and int(sr) != int(sample_rate):
        waveform = torchaudio.functional.resample(waveform, int(sr), int(sample_rate))
        sr = int(sample_rate)
    waveform = torch.nan_to_num(waveform, nan=0.0, posinf=1.0, neginf=-1.0)
    pcm = (waveform.clamp(-1.0, 1.0) * 32767.0).to(torch.int16).numpy()
    if pcm.ndim == 1:
        pcm = pcm[None, :]
    try:
        with wave.open(str(tmp_out), "wb") as wf:
            wf.setnchannels(int(pcm.shape[0]))
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(np.ascontiguousarray(pcm.T).tobytes())
        os.replace(tmp_out, out)
    except Exception:
        _unlink_quiet(tmp_out)
        raise


def _decode_float_backend(
    src: pathlib.Path,
    sample_rate: int | None,
    channels: int,
    *,
    max_seconds: float | None = None,
) -> tuple[np.ndarray, int]:
    """无 ffmpeg 时优先 soundfile 纯 C 解码为 float32，不支持格式再回退 torchaudio。"""
    if channels <= 0:
        raise AudioDecodeError(f"非法声道数：{channels}")
    sf_res = _read_with_soundfile(
        src, sample_rate=sample_rate, channels=channels, max_seconds=max_seconds
    )
    if sf_res is not None:
        return sf_res

    import torch  # noqa: PLC0415
    import torchaudio  # noqa: PLC0415

    waveform, sr = torchaudio.load(str(src))
    if waveform.numel() == 0 or sr <= 0:
        raise AudioDecodeError(f"音频内容为空：{src.name}")
    if max_seconds is not None and max_seconds > 0 and sr > 0:
        limit = int(round(max_seconds * sr))
        if waveform.shape[1] > limit:
            waveform = waveform[:, :limit]
    if channels == 1 and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    elif channels == 2 and waveform.shape[0] == 1:
        waveform = waveform.repeat(2, 1)
    elif waveform.shape[0] > channels:
        waveform = waveform[:channels]
    if sample_rate is not None and int(sr) != int(sample_rate):
        waveform = torchaudio.functional.resample(waveform, int(sr), int(sample_rate))
        sr = int(sample_rate)
    return waveform.to(torch.float32).numpy().copy(), int(sr)


def _cached_wav_path(src: pathlib.Path, sample_rate: int | None, channels: int | None) -> pathlib.Path:
    sr_tag = f"sr{int(sample_rate)}" if sample_rate else "srorig"
    ch_tag = f"{int(channels)}ch" if channels else "origch"
    return TMP_DIR / f"{_cache_key(src)}_{sr_tag}_{ch_tag}.wav"


def _cached_float_wav_path(src: pathlib.Path, sample_rate: int | None, channels: int) -> pathlib.Path:
    sr_tag = f"sr{int(sample_rate)}" if sample_rate else "srorig"
    return CACHE_DIR / "float" / f"{_cache_key(src)}_{sr_tag}_{int(channels)}ch.wav"


def decode_wav(
    path: str | pathlib.Path,
    out_path: str | pathlib.Path | None = None,
    sample_rate: int | None = None,
    channels: int | None = None,
) -> pathlib.Path:
    """解码为 PCM16 WAV。

    不指定 ``sample_rate`` / ``channels`` 时保留原始值。
    返回输出文件路径。
    """
    src = pathlib.Path(path)
    if not src.exists():
        raise AudioDecodeError(f"文件不存在：{src}")
    if channels is not None and channels <= 0:
        raise AudioDecodeError(f"非法声道数：{channels}")

    use_cache = out_path is None
    out = _cached_wav_path(src, sample_rate, channels) if use_cache else pathlib.Path(out_path)
    if use_cache and out.exists() and out.stat().st_size > 44:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)

    if not ffmpeg_available():
        try:
            _decode_wav_backend(src, out, sample_rate, channels)
        except AudioDecodeError:
            raise
        except Exception as exc:
            raise AudioDecodeError(f"回退解码失败：{type(exc).__name__}: {exc}") from exc
        if not out.exists() or out.stat().st_size <= 44:
            raise AudioDecodeError(f"解码输出为空：{out}")
        log.info("回退解码（无 ffmpeg）：%s → %s", src, out)
        return out

    ffmpeg_bin = _resolve_ffmpeg()
    assert ffmpeg_bin is not None
    tmp_out = _temp_sibling(out, ".tmp.wav")
    cmd = [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(src), "-vn"]
    if sample_rate is not None:
        cmd += ["-ar", str(sample_rate)]
    if channels is not None:
        cmd += ["-ac", str(channels)]
    cmd += ["-acodec", "pcm_s16le", str(tmp_out)]

    try:
        _run(cmd)
        if not tmp_out.exists() or tmp_out.stat().st_size <= 44:
            raise AudioDecodeError(f"解码输出为空：{out}")
        os.replace(tmp_out, out)
    except Exception:
        _unlink_quiet(tmp_out)
        raise
    return out


def decode_float(
    path: str | pathlib.Path,
    sample_rate: int | None = None,
    channels: int = 1,
) -> tuple[np.ndarray, int]:
    """解码为 float32 PCM（归一化到 [-1, 1]），返回 (data, sr)。

    ``data`` 形状为 ``(channels, n)``。
    """
    src = pathlib.Path(path)
    if not src.exists():
        raise AudioDecodeError(f"文件不存在：{src}")
    if channels <= 0:
        raise AudioDecodeError(f"非法声道数：{channels}")

    if not ffmpeg_available():
        try:
            return _decode_float_backend(src, sample_rate, channels)
        except AudioDecodeError:
            raise
        except Exception as exc:
            raise AudioDecodeError(f"回退解码失败：{type(exc).__name__}: {exc}") from exc

    sr = sample_rate or probe_audio(src).sample_rate
    ffmpeg_bin = _resolve_ffmpeg()
    assert ffmpeg_bin is not None
    cmd = [
        ffmpeg_bin, "-loglevel", "error",
        "-i", str(src), "-vn",
        "-f", "f32le", "-acodec", "pcm_f32le",
        "-ar", str(sr), "-ac", str(channels),
        "-",
    ]
    proc = _run(cmd)
    frame_bytes = 4 * int(channels)
    valid = (len(proc.stdout) // frame_bytes) * frame_bytes
    if valid <= 0:
        raise AudioDecodeError("解码输出为空")
    raw = np.frombuffer(memoryview(proc.stdout)[:valid], dtype="<f4")
    data = raw.reshape(-1, channels).T.copy()
    return data, sr


def decode_float_wav(
    path: str | pathlib.Path,
    out_path: str | pathlib.Path | None = None,
    sample_rate: int | None = None,
    channels: int = 1,
) -> pathlib.Path:
    """解码为 32-bit float WAV（保留完整动态范围，供转写模型使用）。

    PCM16 解码会引入一次量化；对弱音/动态范围敏感的转写模型，
    float32 输入更忠实。缓存位于 ``CACHE_DIR/float``。
    """
    src = pathlib.Path(path)
    if not src.exists():
        raise AudioDecodeError(f"文件不存在：{src}")
    if channels <= 0:
        raise AudioDecodeError(f"非法声道数：{channels}")
    use_cache = out_path is None
    out = (
        _cached_float_wav_path(src, sample_rate, channels)
        if use_cache
        else pathlib.Path(out_path)
    )
    if use_cache and out.exists() and out.stat().st_size > 44:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    data, sr = decode_float(src, sample_rate=sample_rate, channels=channels)
    tmp_out = _temp_sibling(out, ".tmp.wav")
    try:
        from scipy.io import wavfile  # noqa: PLC0415

        wavfile.write(str(tmp_out), int(sr), np.ascontiguousarray(data.T, dtype=np.float32))
        if not tmp_out.exists() or tmp_out.stat().st_size <= 44:
            raise AudioDecodeError(f"float WAV 输出为空：{out}")
        os.replace(tmp_out, out)
    except AudioDecodeError:
        _unlink_quiet(tmp_out)
        raise
    except Exception as exc:
        _unlink_quiet(tmp_out)
        raise AudioDecodeError(f"float WAV 写出失败：{type(exc).__name__}: {exc}") from exc
    return out


def _waveform_peaks_soundfile(src: pathlib.Path, buckets: int) -> np.ndarray | None:
    """用 soundfile 直接流式计算波形包络（免重采样、免 torch、内存 O(1)、耗时 <0.1s）。"""
    buckets = max(1, int(buckets))
    try:
        import soundfile as sf  # noqa: PLC0415

        with sf.SoundFile(str(src), mode="r") as fh:
            total = int(len(fh))
            if total <= 0:
                return None
            # 流式分块读取并累积每个 bucket 的 (min, max)
            lo = np.full(buckets, np.inf, dtype=np.float32)
            hi = np.full(buckets, -np.inf, dtype=np.float32)
            chunk_frames = 65536
            offset = 0
            while True:
                block = fh.read(chunk_frames, dtype="float32", always_2d=True)
                n = int(block.shape[0])
                if n <= 0:
                    break
                mono = block[:, 0] if block.shape[1] == 1 else block.mean(axis=1)
                if not np.isfinite(mono).all():
                    mono = np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0)
                b_start = min(buckets - 1, max(0, int(offset * buckets // total)))
                b_end = min(buckets, int(((offset + n) * buckets + total - 1) // total))
                if b_end <= b_start:
                    b_end = min(buckets, b_start + 1)
                if b_end - b_start == 1:
                    b = b_start
                    mn = float(mono.min())
                    mx = float(mono.max())
                    if mn < lo[b]:
                        lo[b] = mn
                    if mx > hi[b]:
                        hi[b] = mx
                else:
                    idx = ((np.arange(offset, offset + n, dtype=np.int64) * buckets) // total)
                    np.clip(idx, 0, buckets - 1, out=idx)
                    np.minimum.at(lo, idx, mono)
                    np.maximum.at(hi, idx, mono)
                offset += n
            if offset == 0:
                return None
            empty = (~np.isfinite(lo)) | (~np.isfinite(hi))
            if empty.any():
                lo[empty] = 0.0
                hi[empty] = 0.0
            return np.stack([lo, hi], axis=1)
    except Exception:  # noqa: BLE001
        return None


def waveform_peaks(
    path: str | pathlib.Path,
    buckets: int = 2000,
    target_sr: int = 22050,
) -> np.ndarray:
    """计算波形峰值包络，形状 ``(buckets, 2)``，每行 = (min, max)。

    用于 GUI 波形绘制，数据量固定，与音频时长无关。
    """
    buckets = max(1, int(buckets))
    src = pathlib.Path(path)
    if src.is_file():
        fast = _waveform_peaks_soundfile(src, buckets=buckets)
        if fast is not None:
            return fast

    data, _sr = decode_float(path, sample_rate=target_sr, channels=1)
    mono = data[0]
    if not np.isfinite(mono).all():
        mono = np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0)
    n = mono.size
    if n == 0:
        return np.zeros((buckets, 2), dtype=np.float32)

    if n < buckets:
        idx = np.clip((np.arange(buckets, dtype=np.int64) * n) // buckets, 0, n - 1)
        vals = mono[idx].astype(np.float32)
        return np.stack([vals, vals], axis=1)

    # 每个 bucket 的样本数
    per = max(1, n // buckets)
    usable = per * buckets
    mono = mono[:usable].reshape(buckets, per)
    lo = mono.min(axis=1).astype(np.float32)
    hi = mono.max(axis=1).astype(np.float32)
    return np.stack([lo, hi], axis=1)


def task_work_dir(task_id: str) -> pathlib.Path:
    """返回任务独占工作目录。

    目录位于 ``WRITE_ROOT/tasks/<task_id>``，刻意不落在
    ``CACHE_DIR`` / ``OUTPUT_DIR`` / ``LOG_DIR`` 之下：
    缓存清理只扫描这三个根，因此运行中的任务输入文件不会被误删。
    """
    safe = "".join(c for c in str(task_id) if c.isalnum() or c in "-_") or "task"
    d = TASK_DIR / safe
    d.mkdir(parents=True, exist_ok=True)
    return d


def is_pcm16_wav(path: str | pathlib.Path) -> bool:
    """判断是否为 pydub ``_from_safe_wav`` 能原生读取的 PCM16 WAV。

    pydub 对 32-bit float WAV 会解析失败并回落到 ffmpeg/ffprobe 分支，
    而打包态不随包分发 ffmpeg → 直接 ``FileNotFoundError``。
    PCM16 WAV 走原生分支，不依赖任何外部程序。
    """
    p = pathlib.Path(path)
    if not p.is_file():
        return False
    try:
        with wave.open(str(p), "rb") as wf:
            return wf.getcomptype() == "NONE" and wf.getsampwidth() == 2
    except Exception:  # noqa: BLE001 - 任何解析失败都按“需要转码”处理
        return False


def _cache_key(path: str | pathlib.Path) -> str:
    p = pathlib.Path(path)
    if not p.exists():
        raise AudioDecodeError(f"文件不存在：{p}")
    try:
        stat = p.stat()
        norm = os.path.normcase(os.path.normpath(str(p.resolve())))
    except OSError as exc:
        raise AudioDecodeError(f"无法读取文件信息：{p}（{exc}）") from exc
    raw = f"{norm}|{stat.st_size}|{stat.st_mtime_ns}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


class AudioDecoder:
    """带缓存的音频解码器。

    缓存键 = 路径 + 大小 + mtime，源文件变化后自动失效。
    """

    def __init__(self, cache_dir: str | pathlib.Path | None = None):
        self.cache_dir = pathlib.Path(cache_dir) if cache_dir else TMP_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._info_cache: dict[str, AudioInfo] = {}
        self._wave_cache: dict[str, np.ndarray] = {}

    def info(self, path: str | pathlib.Path) -> AudioInfo:
        key = _cache_key(path)
        with self._lock:
            cached = self._info_cache.get(key)
        if cached is not None:
            return cached
        res = probe_audio(path)
        with self._lock:
            self._info_cache[key] = res
        return res

    def wav_path(self, path: str | pathlib.Path) -> pathlib.Path:
        """返回 PCM16 WAV 缓存路径（必要时解码）。"""
        src = pathlib.Path(path)
        out = self.cache_dir / f"{_cache_key(src)}_srorig_origch.wav"
        try:
            if out.exists() and out.stat().st_size > 44:
                return out
        except OSError:
            pass
        return decode_wav(src, out_path=out)

    def float_wav_path(self, path: str | pathlib.Path) -> pathlib.Path:
        """返回 float32 WAV 缓存路径（必要时解码，保留完整动态范围）。"""
        src = pathlib.Path(path)
        out = _cached_float_wav_path(src, None, 1)
        try:
            if out.exists() and out.stat().st_size > 44:
                return out
        except OSError:
            pass
        return decode_float_wav(src, out_path=out, channels=1)

    def waveform(self, path: str | pathlib.Path, buckets: int = 2000) -> np.ndarray:
        key = f"{_cache_key(path)}|{max(1, int(buckets))}"
        with self._lock:
            cached = self._wave_cache.get(key)
        if cached is not None:
            return cached
        res = waveform_peaks(path, buckets=buckets)
        with self._lock:
            self._wave_cache[key] = res
        return res

    def clear_cache(self) -> None:
        from .in_use import is_registered  # noqa: PLC0415

        with self._lock:
            self._info_cache.clear()
            self._wave_cache.clear()
        for f in self.cache_dir.glob("*.wav"):
            if is_registered(f):
                continue
            try:
                f.unlink()
            except OSError:
                pass
        # float32 WAV 缓存（转写用）
        float_dir = CACHE_DIR / "float"
        if float_dir.exists():
            for f in float_dir.glob("*.wav"):
                if is_registered(f):
                    continue
                try:
                    f.unlink()
                except OSError:
                    pass


# 全局默认解码器（GUI / 任务共用）
_default_decoder: AudioDecoder | None = None


def default_decoder() -> AudioDecoder:
    global _default_decoder
    if _default_decoder is None:
        _default_decoder = AudioDecoder()
    return _default_decoder
