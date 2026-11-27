"""音源分离：Demucs（htdemucs / htdemucs_6s / htdemucs_ft）。

- ``demucs``：标准 4 轨（drums / bass / other / vocals），4G+ 推荐。
- ``demucs_6s``：6 轨（含独立 piano / guitar），6G+ 推荐。
- ``demucs_ft``：高质 4 轨精调 4 模型集成（更干净），6G+ 推荐。

显存保护：
- 空闲显存偏低时自动缩小切片；CUDA OOM 时自动降档并回退 CPU 完成分离。
"""

from __future__ import annotations

import math
import os
import pathlib
import re
import shutil
import threading
import uuid
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from ..exceptions import ExportError, ModelLoadError, SeparationError, TaskCancelled
from ..logging_setup import get_logger
from .audio import decode_float
from .gpu import (
    empty_cache,
    is_oom_error,
    recommended_demucs_segment,
    resolve_device,
)
from .model_manager import ModelManager, default_model_manager

log = get_logger("separation")


@dataclass
class Stem:
    key: str
    name: str
    path: pathlib.Path
    duration: float
    sample_rate: int
    channels: int
    peak_rms: float = 0.0

    @property
    def is_piano_candidate(self) -> bool:
        return self.key in ("piano", "other")


STEM_DISPLAY = {
    "drums": "鼓",
    "bass": "贝斯",
    "other": "其他",
    "vocals": "人声",
    "guitar": "吉他",
    "piano": "钢琴",
    "piano+other": "钢琴+其他",
    "instrumental": "伴奏",
}


@dataclass(frozen=True)
class StemPianoDiagnosis:
    """基于各分离音轨声音占比的钢琴音轨诊断结果。"""

    kind: str  # "solo_piano" | "piano_empty" | "piano_leaked_mixed" | "piano_clean_mixed" | "unknown"
    piano_share: float = 0.0
    other_share: float = 0.0
    non_po_share: float = 0.0
    other_in_po_share: float = 0.0
    recommended_source: str = "piano"
    summary: str = ""


def analyze_stems_for_piano(stems: list[Stem] | None) -> StemPianoDiagnosis:
    """诊断 Demucs 6 轨分离后的钢琴声音分布，识别纯钢琴曲与几乎无声的钢琴轨。

    仅依赖 ``Stem.peak_rms``（分离写出时已计算，零额外磁盘 I/O）：
    - ``solo_piano``：鼓/贝斯/人声/吉他声音占比 < 5% 且钢琴占比 >= 20% ——
      原曲几乎只有钢琴声，6 轨分离容易把部分弱音或泛音分到 ``other``，
      自动推荐「分离：钢琴+其他（防漏音）」以保持完整度。
    - ``piano_empty``：钢琴轨声音占比 < 3% —— 钢琴轨几乎没声音，
      自动推荐「分离：钢琴+其他（防漏音）」。
    - ``piano_leaked_mixed``：含人声/乐队的曲目且有钢琴，但 ``other`` 占比 >= 15%，
      默认用「钢琴」轨，同时提示漏音时可改选「钢琴+其他（防漏音）」。
    - ``unknown``：不含钢琴轨或无有效 RMS 数据（如单测占位音轨），保持默认策略。
    """
    if not stems:
        return StemPianoDiagnosis(kind="unknown")
    power_by_key = {s.key: float(s.peak_rms) ** 2 for s in stems}
    if "piano" not in power_by_key:
        return StemPianoDiagnosis(kind="unknown")
    total_p = sum(power_by_key.values())
    if total_p <= 1e-12:
        return StemPianoDiagnosis(kind="unknown")

    p_piano = power_by_key.get("piano", 0.0)
    p_other = power_by_key.get("other", 0.0)
    p_non_po = sum(
        v for k, v in power_by_key.items() if k not in ("piano", "other")
    )
    piano_share = p_piano / total_p
    other_share = p_other / total_p
    non_po_share = p_non_po / total_p
    po_total = p_piano + p_other
    other_in_po_share = (p_other / po_total) if po_total > 1e-12 else 0.0

    if non_po_share < 0.05 and piano_share >= 0.20:
        return StemPianoDiagnosis(
            kind="solo_piano",
            piano_share=piano_share,
            other_share=other_share,
            non_po_share=non_po_share,
            other_in_po_share=other_in_po_share,
            recommended_source="piano+other",
            summary=(
                "这首歌听起来几乎只有钢琴声，已自动为您选好「钢琴+其他（防漏音）」，"
                "避免部分弱音或高音被分到其他轨而漏音。"
            ),
        )
    if piano_share < 0.03:
        return StemPianoDiagnosis(
            kind="piano_empty",
            piano_share=piano_share,
            other_share=other_share,
            non_po_share=non_po_share,
            other_in_po_share=other_in_po_share,
            recommended_source="piano+other",
            summary=(
                "6 轨分离的「钢琴」轨几乎没声音，琴声大概率被分进了「其他」轨，"
                "已自动为您选好「钢琴+其他（防漏音）」。"
            ),
        )
    if other_in_po_share >= 0.15:
        return StemPianoDiagnosis(
            kind="piano_leaked_mixed",
            piano_share=piano_share,
            other_share=other_share,
            non_po_share=non_po_share,
            other_in_po_share=other_in_po_share,
            recommended_source="piano",
            summary=(
                "已提取独立「钢琴」轨；如果听出弱音或高音漏音，"
                "可在上方改选「分离：钢琴+其他（防漏音）」。"
            ),
        )
    return StemPianoDiagnosis(
        kind="piano_clean_mixed",
        piano_share=piano_share,
        other_share=other_share,
        non_po_share=non_po_share,
        other_in_po_share=other_in_po_share,
        recommended_source="piano",
        summary="已提取独立「钢琴」轨，可直接开始转写钢琴 MIDI。",
    )


def allowed_transcribe_sources(stems: list[Stem] | None) -> list[str]:
    """根据当前分离出的音轨，返回允许用于钢琴转写的音源 key 列表。

    规则：
    - 未分轨：返回空列表（不允许原曲直转 MIDI）；
    - 6 轨分离（含 ``piano``）：仅允许 ``piano`` 与 ``piano+other``（若存在 ``other``）；
    - 4 轨分离（不含 ``piano``）：仅允许 ``other``。
    """
    if not stems:
        return []
    keys = {s.key for s in stems}
    if "piano" in keys:
        allowed = ["piano"]
        if "other" in keys:
            allowed.append("piano+other")
        return allowed
    if "other" in keys:
        return ["other"]
    return [s.key for s in stems]


def recommended_transcribe_source(stems: list[Stem] | None) -> str:
    """根据当前分离结果返回最合适的默认钢琴转写音源 key；未分轨返回空串。"""
    allowed = allowed_transcribe_sources(stems)
    if not allowed:
        return ""
    if "piano" in allowed:
        diag = analyze_stems_for_piano(stems)
        if diag.recommended_source in allowed:
            return diag.recommended_source
        return "piano"
    return allowed[0]


def mix_stems_to_wav(
    stem_paths: list[str | pathlib.Path],
    out_path: str | pathlib.Path,
) -> pathlib.Path:
    """将多条同采样率分离音轨流式合成为 PCM16 WAV（纯 soundfile，无 ffmpeg 依赖）。"""
    import soundfile as sf  # noqa: PLC0415

    valid = [pathlib.Path(p) for p in stem_paths if pathlib.Path(p).is_file()]
    if not valid:
        raise SeparationError("没有可合成的有效音轨文件")
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if len(valid) == 1:
        src_one = valid[0]
        try:
            if out.exists() and os.path.samefile(src_one, out):
                return out
        except OSError:
            pass
        tmp_one = out.with_name(f".{out.name}.{os.getpid()}.{threading.get_ident()}.mix.tmp.wav")
        try:
            with sf.SoundFile(str(src_one), mode="r") as reader:
                sr = int(reader.samplerate)
                ch = int(reader.channels)
                with sf.SoundFile(
                    str(tmp_one),
                    mode="w",
                    samplerate=sr,
                    channels=ch,
                    format="WAV",
                    subtype="PCM_16",
                ) as writer:
                    while True:
                        blk = reader.read(65536, dtype="float32", always_2d=True)
                        if blk.shape[0] <= 0:
                            break
                        np.clip(blk, -1.0, 1.0, out=blk)
                        writer.write(blk)
            os.replace(tmp_one, out)
            return out
        finally:
            tmp_one.unlink(missing_ok=True)

    blocksize = 65536
    # 第一遍：求样本级相加后的全局峰值（O(1) 内存），防止叠加削波
    peak = 0.0
    sr = 0
    channels = 0
    max_frames = 0
    readers: list = []
    try:
        for p in valid:
            readers.append(sf.SoundFile(str(p), mode="r"))
        sr = int(readers[0].samplerate)
        for r, p in zip(readers, valid):
            if int(r.samplerate) != sr:
                raise SeparationError(
                    f"分轨采样率不一致：{p.name} ({r.samplerate}Hz) vs {sr}Hz"
                )
        channels = max(int(r.channels) for r in readers)
        max_frames = max(int(len(r)) for r in readers)
        pos = 0
        while pos < max_frames:
            n = min(blocksize, max_frames - pos)
            acc = np.zeros((n, channels), dtype=np.float32)
            for r in readers:
                blk = r.read(n, dtype="float32", always_2d=True)
                if blk.shape[0] <= 0:
                    continue
                if blk.shape[1] == 1 and channels == 2:
                    blk = np.repeat(blk, 2, axis=1)
                elif blk.shape[1] > channels:
                    blk = blk[:, :channels]
                acc[: blk.shape[0], : blk.shape[1]] += blk
            p = float(np.max(np.abs(acc))) if acc.size else 0.0
            if p > peak:
                peak = p
            pos += n

        scale = (0.99 / peak) if peak > 1.0 else 1.0
        for r in readers:
            r.seek(0)

        tmp = out.with_name(f".{out.name}.{os.getpid()}.{threading.get_ident()}.mix.tmp.wav")
        try:
            with sf.SoundFile(
                str(tmp),
                mode="w",
                samplerate=sr,
                channels=channels,
                format="WAV",
                subtype="PCM_16",
            ) as writer:
                pos = 0
                while pos < max_frames:
                    n = min(blocksize, max_frames - pos)
                    acc = np.zeros((n, channels), dtype=np.float32)
                    for r in readers:
                        blk = r.read(n, dtype="float32", always_2d=True)
                        if blk.shape[0] <= 0:
                            continue
                        if blk.shape[1] == 1 and channels == 2:
                            blk = np.repeat(blk, 2, axis=1)
                        elif blk.shape[1] > channels:
                            blk = blk[:, :channels]
                        acc[: blk.shape[0], : blk.shape[1]] += blk
                    if scale != 1.0:
                        acc *= np.float32(scale)
                    np.clip(acc, -1.0, 1.0, out=acc)
                    writer.write(acc)
                    pos += n
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
    finally:
        for r in readers:
            try:
                r.close()
            except Exception:  # noqa: BLE001
                pass
    return out

#: 单条分离音轨另存为对话框的格式过滤器（按常用度排序，默认无损 WAV）。
STEM_EXPORT_FILTERS = (
    "WAV 无损音频 (*.wav);;"
    "FLAC 无损音频 (*.flac);;"
    "MP3 音频 (*.mp3);;"
    "OGG 音频 (*.ogg)"
)

#: 受支持的音轨导出扩展名 -> (soundfile format, subtype | None)。
STEM_EXPORT_FORMATS: dict[str, tuple[str, str | None]] = {
    ".wav": ("WAV", "PCM_16"),
    ".flac": ("FLAC", "PCM_16"),
    ".mp3": ("MP3", None),
    ".ogg": ("OGG", None),
}

_INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def default_stem_export_name(song_name: str, stem_key: str, ext: str = ".wav") -> str:
    """生成单条分离音轨的默认下载文件名（自动清理 Windows 非法字符）。"""
    clean_song = _INVALID_FILENAME_RE.sub("_", (song_name or "").strip()).strip(" .")
    if not clean_song:
        clean_song = "audio"
    label = STEM_DISPLAY.get(stem_key, stem_key or "stem")
    clean_label = _INVALID_FILENAME_RE.sub("_", label).strip(" .") or "stem"
    suffix = ext if ext.startswith(".") else f".{ext}"
    return f"{clean_song}_{clean_label}{suffix.lower()}"


def infer_stem_export_ext(selected_filter: str) -> str:
    """根据保存对话框选中的格式过滤器推断扩展名（缺省回退 ``.wav``）。"""
    text = (selected_filter or "").lower()
    for ext in (".flac", ".mp3", ".ogg", ".wav"):
        if f"*{ext}" in text:
            return ext
    return ".wav"


def export_stem(
    stem_path: str | pathlib.Path,
    dest_path: str | pathlib.Path,
) -> pathlib.Path:
    """把单条分离音轨另存为用户指定的音频文件（支持 WAV / FLAC / MP3 / OGG）。

    - 源文件缺失时抛出 :class:`ExportError`；
    - 目标未写扩展名时自动补全 ``.wav``；
    - 源与目标指向同一文件时直接返回，不触发 ``SameFileError``；
    - 写盘一律先写同目录临时文件再原子替换，避免失败留下半截损坏文件。
    """
    src = pathlib.Path(stem_path)
    if not src.is_file():
        raise ExportError(f"音轨文件不存在：{src}")

    dst = pathlib.Path(dest_path)
    ext = dst.suffix.lower()
    if not ext:
        ext = ".wav"
        dst = dst.with_suffix(ext)
    if ext not in STEM_EXPORT_FORMATS:
        supported = ", ".join(sorted(STEM_EXPORT_FORMATS))
        raise ExportError(f"不支持的音频导出格式「{ext}」（支持：{supported}）")

    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        if dst.exists() and src.resolve() == dst.resolve():
            return dst
    except OSError:
        pass

    tmp = dst.with_name(f".{dst.name}.export.tmp")
    try:
        if ext == ".wav" and src.suffix.lower() == ".wav":
            shutil.copy2(src, tmp)
        else:
            import soundfile as sf  # noqa: PLC0415

            fmt, subtype = STEM_EXPORT_FORMATS[ext]
            with sf.SoundFile(str(src), mode="r") as reader:
                open_kwargs: dict = {
                    "mode": "w",
                    "samplerate": int(reader.samplerate),
                    "channels": int(reader.channels),
                    "format": fmt,
                }
                if subtype:
                    open_kwargs["subtype"] = subtype
                # 分块流式写出（每块 65536 帧 ≈ 1.5s）：内存恒定 O(1)，
                # 同时避免 Windows 下 libsndfile/libvorbis 单次写入长音频触发栈溢出。
                with sf.SoundFile(str(tmp), **open_kwargs) as writer:
                    for block in reader.blocks(
                        blocksize=65536, dtype="float32", always_2d=True
                    ):
                        writer.write(block)
        os.replace(tmp, dst)
    except ExportError:
        tmp.unlink(missing_ok=True)
        raise
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise ExportError(f"导出音轨失败：{exc}") from exc

    log.info("单条音轨已导出：%s -> %s", src.name, dst)
    return dst

# 能力边界（P0-6）：htdemucs 只有 4 个源，不含独立钢琴 Stem。
# 本地仅有 htdemucs.th（无 htdemucs_6s / piano 源）且无网络，
# 因此不伪造钢琴轨：钢琴内容真实地包含在 other 中。
PIANO_STEM_AVAILABLE = False
PIANO_STEM_NOTE = (
    "4 轨模型不单独拆钢琴，钢琴声在「其他」轨里；"
    "请先点「分离音轨」，完成后将自动选好「其他」轨转写钢琴 MIDI。"
)


def piano_track_status() -> tuple[bool, str]:
    """返回 (是否可独立分离钢琴, 说明)。"""
    return PIANO_STEM_AVAILABLE, PIANO_STEM_NOTE


def stem_model_note(
    model_key: str = "demucs_6s",
    stems: list[Stem] | None = None,
) -> str:
    """按当前分离模型或实际音轨列表，返回界面展示的大白话说明。"""
    keys = {s.key for s in (stems or [])}
    if "piano" in keys:
        diag = analyze_stems_for_piano(stems)
        if diag.summary:
            return diag.summary
        return "已提取独立「钢琴」轨，可直接开始转写钢琴 MIDI。"
    if keys:
        return "4 轨分离已完成，钢琴声包含在「其他」轨里，已自动选好「分离：其他」供转写。"
    if model_key == "demucs_6s":
        return "当前使用 6 轨含钢琴模型，请先点「分离音轨」提取钢琴声部，再开始转写。"
    if model_key == "demucs_ft":
        return (
            "高质 4 轨模型不单独拆钢琴，钢琴声在「其他」轨里；"
            "请先点「分离音轨」，完成后将自动转写「其他」轨。"
        )
    return PIANO_STEM_NOTE


def _conserve_mixture_residual(
    mix: np.ndarray,
    tracks: list[tuple[str, np.ndarray]],
) -> list[tuple[str, np.ndarray]]:
    """将模型未归属的残差回补到 ``other`` 轨，保证全轨叠加还原原曲。

    ``htdemucs_6s`` 在纯伴奏前奏或稀疏乐段容易出现单个 5.85s 切片内 ``other``
    轨输出塌陷，丢失大量中高频与音量，导致全选 6 轨一起播放时发闷、断断续续。
    把未归属残差 ``mix - sum(tracks)`` 回补到 ``other`` 轨：
    - 鼓 / 贝斯 / 人声 / 吉他 / 钢琴轨保持 100% 原样不串音；
    - 全轨叠加严格满足样本级能量守恒（全频段不发闷、切片边界不断音）；
    - ``钢琴+其他（防漏音）`` 转写源也能保留完整前奏与泛音。
    """
    other_idx = next((i for i, (k, _) in enumerate(tracks) if k == "other"), None)
    if other_idx is None:
        return tracks
    mix_arr = np.asarray(mix, dtype=np.float32)
    if mix_arr.ndim == 1:
        mix_arr = np.stack([mix_arr, mix_arr], axis=0)
    elif mix_arr.shape[0] == 1:
        mix_arr = np.concatenate([mix_arr, mix_arr], axis=0)
    elif mix_arr.shape[0] > 2:
        mix_arr = mix_arr[:2]

    prepared: list[tuple[str, np.ndarray]] = []
    min_len = int(mix_arr.shape[1])
    for key, arr in tracks:
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 1:
            a = np.stack([a, a], axis=0)
        elif a.shape[0] == 1:
            a = np.concatenate([a, a], axis=0)
        elif a.shape[0] > 2:
            a = a[:2]
        min_len = min(min_len, int(a.shape[1]))
        prepared.append((key, a))

    if min_len <= 0:
        return prepared

    total_sum = np.zeros((2, min_len), dtype=np.float32)
    for _, a in prepared:
        total_sum += a[:, :min_len]
    residual = mix_arr[:, :min_len] - total_sum
    resid_rms = float(np.sqrt(np.mean(residual ** 2)))
    other_key, other_arr = prepared[other_idx]
    updated_other = other_arr.copy()
    updated_other[:, :min_len] += residual
    prepared[other_idx] = (other_key, updated_other)
    if resid_rms >= 0.005:
        log.info(
            "残差能量守恒：已将未归属残差（rms=%.4f）回补至 other 轨",
            resid_rms,
        )
    return prepared


def _write_stems(
    out_base: pathlib.Path,
    tracks: list[tuple[str, np.ndarray]],
    sr: int,
    duration: float,
    before_write: Callable[[], None] | None = None,
) -> list[Stem]:
    """把各声部数组统一防削波并写出为 16-bit PCM WAV。"""
    try:
        import soundfile as sf  # noqa: PLC0415
    except Exception as exc:
        raise SeparationError(f"soundfile 不可用：{exc}") from exc

    prepared: list[tuple[str, np.ndarray]] = []
    max_peak = 1.0
    for key, track in tracks:
        arr = np.asarray(track, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.stack([arr, arr], axis=0)
        elif arr.shape[0] == 1:
            arr = np.concatenate([arr, arr], axis=0)
        elif arr.shape[0] > 2:
            arr = arr[:2]
        if arr.size:
            peak = float(np.max(np.abs(arr)))
            if peak > max_peak:
                max_peak = peak
        prepared.append((key, arr))

    # 全轨统一缩放防削波：避免只压低某一条超峰音轨而破坏全轨叠加的相位/响度平衡
    scale = (1.0 / max_peak) if max_peak > 1.0 else 1.0

    if before_write is not None:
        try:
            before_write()
        except Exception:  # noqa: BLE001
            log.debug("before_write 钩子执行异常", exc_info=True)

    staged: list[tuple[str, pathlib.Path, pathlib.Path, int, float]] = []
    tid = threading.get_ident()
    pid = os.getpid()
    try:
        for key, arr in prepared:
            if scale < 1.0:
                arr = arr * scale
            path = out_base / f"{key}.wav"
            tmp_path = out_base / f".{key}.{pid}.{tid}.{uuid.uuid4().hex[:6]}.tmp.wav"
            sf.write(str(tmp_path), arr.T, sr, subtype="PCM_16")
            rms = float(np.sqrt(np.mean(arr ** 2))) if arr.size else 0.0
            staged.append((key, path, tmp_path, int(arr.shape[0]), rms))

        stems: list[Stem] = []
        for key, path, tmp_path, n_ch, rms in staged:
            last_err: OSError | None = None
            for attempt in range(8):
                try:
                    os.replace(tmp_path, path)
                    last_err = None
                    break
                except PermissionError as exc:
                    last_err = exc
                    if attempt == 0 and before_write is not None:
                        try:
                            before_write()
                        except Exception:  # noqa: BLE001
                            pass
                    import time as _time  # noqa: PLC0415
                    _time.sleep(0.15)
            if last_err is not None:
                raise SeparationError(
                    f"写入音轨 {key}.wav 失败（文件可能正被占用）：{last_err}"
                ) from last_err
            stems.append(
                Stem(
                    key=key,
                    name=STEM_DISPLAY.get(key, key),
                    path=path,
                    duration=duration,
                    sample_rate=sr,
                    channels=n_ch,
                    peak_rms=rms,
                )
            )
            log.info("音轨 %s 已写出：%s (%.2fs, rms=%.4f)", key, path, duration, rms)
        return stems
    finally:
        for _key, _path, tmp_path, _n_ch, _rms in staged:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


class DemucsSeparator:
    def __init__(self, model_manager: ModelManager | None = None):
        self._mm = model_manager or default_model_manager()

    def separate(
        self,
        audio_path: str | pathlib.Path,
        out_dir: str | pathlib.Path,
        device: str | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
        shifts: int = 1,
        overlap: float = 0.25,
        segment: float | None = None,
        model_key: str = "demucs",
        before_write: Callable[[], None] | None = None,
    ) -> list[Stem]:
        """分离音频，返回各音轨 wav 路径。

        支持 ``demucs`` (htdemucs) / ``demucs_6s`` (htdemucs_6s) / ``demucs_ft`` (htdemucs_ft)。
        CUDA OOM 时自动三级兜底：缩小切片到 3.5s → 自动切换 CPU 完成分离。
        """
        src = pathlib.Path(audio_path)
        if not src.exists():
            raise SeparationError(f"音频不存在：{src}")
        out_base = pathlib.Path(out_dir)
        out_base.mkdir(parents=True, exist_ok=True)

        # 先在加载前解析真实设备：auto / 旧驱动 cuda 都会无感回退 CPU
        device, _note = resolve_device(device or "auto")
        try:
            model = self._mm.load_demucs(
                device=device, progress=progress_cb, model_key=model_key
            )
        except ModelLoadError as exc:
            if device == "cuda" and is_oom_error(exc):
                log.warning("Demucs 加载时显存不足，回退 CPU：%s", exc)
                if progress_cb:
                    progress_cb(0.04, "显存不足，已自动切换 CPU 完成分离")
                self._mm.unload(model_key)
                empty_cache()
                device = "cpu"
                model = self._mm.load_demucs(
                    device="cpu", progress=progress_cb, model_key=model_key
                )
            else:
                raise

        if cancel_cb is not None and cancel_cb():
            raise TaskCancelled("用户取消音源分离")

        sr = int(model.samplerate)
        sources = list(model.sources)

        if progress_cb:
            progress_cb(0.02, "解码音频")
        data, _sr2 = decode_float(src, sample_rate=sr, channels=2)
        if cancel_cb is not None and cancel_cb():
            raise TaskCancelled("用户取消音源分离")
        if data.shape[0] == 1:
            data = np.concatenate([data, data], axis=0)
        elif data.shape[0] > 2:
            data = data[:2]
        mix_cpu = torch.from_numpy(np.ascontiguousarray(data)).unsqueeze(0)
        total = int(mix_cpu.shape[-1])
        if total <= 0:
            raise SeparationError(f"解码后的音频为空：{src.name}")

        try:
            from demucs.apply import apply_model  # noqa: PLC0415
        except Exception as exc:
            raise SeparationError(f"demucs.apply 导入失败：{exc}") from exc

        # 6G/8G 精调/6轨在 CUDA 上开启 FP16 autocast 降显存峰值
        use_fp16 = model_key in ("demucs_6s", "demucs_ft")

        def _run_once(run_model, run_device: str, run_segment: float | None):
            if hasattr(run_model, "max_allowed_segment"):
                default_seg = float(run_model.max_allowed_segment)
                n_models = len(getattr(run_model, "models", []) or [run_model])
            else:
                default_seg = float(getattr(run_model, "segment", 8.0))
                n_models = 1
            if not (math.isfinite(default_seg) and default_seg > 0):
                default_seg = 8.0

            seg_sec = run_segment if run_segment is not None else default_seg
            seg_len = int(sr * seg_sec)
            stride = int((1 - overlap) * seg_len)
            total_segments = (
                max(1, int(np.ceil(total / max(1, stride))))
                * max(1, shifts)
                * max(1, n_models)
            )
            counter = {"done": 0, "last_stage": ""}

            def _callback(d: dict) -> None:
                if cancel_cb is not None and cancel_cb():
                    raise TaskCancelled("用户取消音源分离")
                if d.get("state") == "end":
                    counter["done"] += 1
                if progress_cb:
                    frac = min(1.0, counter["done"] / total_segments)
                    stage = f"分离中 {counter['done']}/{total_segments} 段"
                    if stage != counter["last_stage"]:
                        counter["last_stage"] = stage
                        progress_cb(0.02 + 0.9 * frac, stage)

            mix = mix_cpu.to(run_device)
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.float16)
                if (run_device == "cuda" and use_fp16)
                else nullcontext()
            )
            try:
                with torch.no_grad(), amp_ctx:
                    return apply_model(
                        run_model,
                        mix,
                        shifts=shifts,
                        split=True,
                        overlap=overlap,
                        transition_power=1.0,
                        progress=False,
                        device=run_device,
                        segment=run_segment,
                        callback=_callback,
                    )
            finally:
                del mix
                empty_cache()

        eff_segment = (
            segment
            if segment is not None
            else recommended_demucs_segment(device)
        )
        out = None
        try:
            try:
                out = _run_once(model, device, eff_segment)
            except TaskCancelled:
                raise
            except Exception as exc:
                if device != "cuda" or not is_oom_error(exc):
                    raise SeparationError(f"demucs 推理失败：{exc}") from exc

                # 第 2 级兜底：CUDA 下缩小切片到 3.5s 重试
                retried_smaller = False
                if eff_segment is None or eff_segment > 3.5:
                    retried_smaller = True
                    log.warning("Demucs CUDA 显存不足，缩小切片到 3.5s 重试：%s", exc)
                    if progress_cb:
                        progress_cb(0.05, "显存紧张，缩小切片重试（3.5s）")
                    empty_cache()
                    try:
                        out = _run_once(model, "cuda", 3.5)
                    except TaskCancelled:
                        raise
                    except Exception as exc2:
                        if not is_oom_error(exc2):
                            raise SeparationError(f"demucs 推理失败：{exc2}") from exc2
                        exc = exc2
                        out = None

                # 第 3 级兜底：自动切换 CPU 完成分离
                if out is None:
                    log.warning(
                        "Demucs CUDA 显存不足（已缩片=%s），自动回退 CPU：%s",
                        retried_smaller, exc,
                    )
                    if progress_cb:
                        progress_cb(0.05, "显存不足，已自动切换 CPU 完成分离")
                    model = None
                    self._mm.unload(model_key)
                    empty_cache()
                    cpu_model = self._mm.load_demucs(
                        device="cpu", progress=None, model_key=model_key
                    )
                    try:
                        out = _run_once(cpu_model, "cpu", segment)
                    except TaskCancelled:
                        raise
                    except Exception as exc3:
                        raise SeparationError(
                            f"demucs CPU 回退推理失败：{exc3}"
                        ) from exc3
        finally:
            model = None
            del mix_cpu
            empty_cache()

        if cancel_cb is not None and cancel_cb():
            raise TaskCancelled("用户取消音源分离")

        if out.shape[0] != 1:
            out = out[:1]
        if out.shape[1] != len(sources):
            raise SeparationError(f"输出源数量异常：{out.shape}")

        if progress_cb:
            progress_cb(0.94, "写入音轨")
        duration = total / sr
        raw_tracks = [
            (key, out[0, i].detach().float().cpu().numpy())
            for i, key in enumerate(sources)
        ]
        raw_tracks = _conserve_mixture_residual(data, raw_tracks)
        stems = _write_stems(
            out_base, raw_tracks, sr, duration, before_write=before_write
        )
        if progress_cb:
            progress_cb(1.0, "分离完成")
        return stems


def separate_audio(
    audio_path: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    model_key: str = "demucs_6s",
    device: str | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
    model_manager: ModelManager | None = None,
    before_write: Callable[[], None] | None = None,
) -> list[Stem]:
    """统一音源分离入口（支持 Demucs 6 轨含钢琴 / 标准 4 轨 / 高质 4 轨）。"""
    effective = model_key if model_key in ("demucs", "demucs_6s", "demucs_ft") else "demucs_6s"
    return DemucsSeparator(model_manager).separate(
        audio_path,
        out_dir,
        device=device,
        progress_cb=progress_cb,
        cancel_cb=cancel_cb,
        model_key=effective,
        before_write=before_write,
    )
