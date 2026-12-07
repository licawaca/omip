"""音源分离：BS-RoFormer（旗舰 6 轨/4 轨）+ Demucs（htdemucs / htdemucs_ft）。

- ``bs_roformer_6s``：旗舰 6 轨（含独立 piano / guitar），默认推荐。
- ``bs_roformer_4s``：旗舰 4 轨（MUSDB18 均值 9.65 dB SDR）。
- ``demucs_ft``：高质 4 轨精调 4 模型集成（经典对比）。
- ``demucs``：标准 4 轨（轻量兜底）。

显存保护：
- 空闲显存偏低或 CUDA OOM 时自动降档缩小切片 / 重叠次数，再不足自动回退 CPU。
"""

from __future__ import annotations

import gc
import hashlib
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
    gpu_autocast,
    is_gpu_device,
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
    "other": "其他伴奏",
    "vocals": "人声",
    "guitar": "吉他",
    "piano": "钢琴",
    "piano+other": "钢琴+其他伴奏",
    "instrumental": "伴奏",
    "original": "原曲直转",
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

    if non_po_share < 0.05 and piano_share >= 0.20 and other_share < 0.25:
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
    if non_po_share < 0.05 and piano_share >= 0.20 and other_share >= 0.25:
        return StemPianoDiagnosis(
            kind="piano_leaked_mixed",
            piano_share=piano_share,
            other_share=other_share,
            non_po_share=non_po_share,
            other_in_po_share=other_in_po_share,
            recommended_source="piano",
            summary=(
                "检测到「其他伴奏」轨含有较明显的弦乐/管乐等旋律，已默认选用纯净「钢琴」轨避免串音错音；"
                "若确认为纯钢琴曲且听出漏音，可在上方手动改选「钢琴+其他（防漏音）」。"
            ),
        )
    if non_po_share < 0.05:
        return StemPianoDiagnosis(
            kind="piano_empty",
            piano_share=piano_share,
            other_share=other_share,
            non_po_share=non_po_share,
            other_in_po_share=other_in_po_share,
            recommended_source="piano+other",
            summary=(
                "这首歌几乎没有人声和乐队，但大部分琴声被分进了「其他伴奏」轨，"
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

    v1.0.0 起始终开放 ``"original"``（纯钢琴独奏原曲直转无分轨失真）：
    - 未分轨：``["original"]``；
    - 6 轨分离（含 ``piano``）：``["piano", "piano+other", "original"]``（若无 ``other`` 则 ``["piano", "original"]``）；
    - 4 轨分离（不含 ``piano``）：``["other", "original"]``。
    """
    if not stems:
        return ["original"]
    keys = {s.key for s in stems}
    if "piano" in keys:
        allowed = ["piano"]
        if "other" in keys:
            allowed.append("piano+other")
        allowed.append("original")
        return allowed
    if "other" in keys:
        return ["other", "original"]
    if "instrumental" in keys:
        return ["instrumental", "original"]
    return [s.key for s in stems] + ["original"]


def recommended_transcribe_source(stems: list[Stem] | None) -> str:
    """根据当前分离结果返回最合适的默认钢琴转写音源 key；未分轨推荐原曲直转。"""
    allowed = allowed_transcribe_sources(stems)
    if not stems:
        return "original"
    if "piano" in allowed:
        diag = analyze_stems_for_piano(stems)
        if diag.kind == "solo_piano":
            return "original"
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
    "MP3 高品质音频 (*.mp3);;"
    "M4A / AAC 音频 (*.m4a);;"
    "OGG 音频 (*.ogg)"
)

#: 受支持的音轨导出扩展名 -> (soundfile format, subtype | None)。
STEM_EXPORT_FORMATS: dict[str, tuple[str, str | None]] = {
    ".wav": ("WAV", "PCM_16"),
    ".flac": ("FLAC", "PCM_16"),
    ".mp3": ("MP3", None),
    ".m4a": ("FFMPEG_AAC", None),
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
    for ext in (".flac", ".mp3", ".m4a", ".ogg", ".wav"):
        if f"*{ext}" in text:
            return ext
    return ".wav"


def _export_via_ffmpeg(src: pathlib.Path, tmp: pathlib.Path, ext: str) -> bool:
    """使用内置 ffmpeg 导出指定格式（如 320k MP3 或 256k AAC/M4A）；无 ffmpeg 时返回 False。"""
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415
    from ..config import ffmpeg_env  # noqa: PLC0415
    from .audio import _resolve_ffmpeg  # noqa: PLC0415

    ff = _resolve_ffmpeg()
    if not ff:
        return False

    if ext == ".mp3":
        codec_args = ["-c:a", "libmp3lame", "-b:a", "320k", "-f", "mp3"]
    elif ext == ".m4a":
        codec_args = ["-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", "-f", "ipod"]
    else:
        return False

    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-vn", *codec_args, str(tmp)]
    kwargs: dict = {
        "env": ffmpeg_env(),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "check": True,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.run(cmd, **kwargs)
    return tmp.is_file() and tmp.stat().st_size > 0


def export_stem(
    stem_path: str | pathlib.Path,
    dest_path: str | pathlib.Path,
) -> pathlib.Path:
    """把单条分离音轨另存为用户指定的音频文件（支持 WAV / FLAC / MP3 / M4A / OGG）。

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
        elif ext in (".m4a", ".mp3"):
            used_ffmpeg = False
            try:
                used_ffmpeg = _export_via_ffmpeg(src, tmp, ext)
            except Exception as ff_exc:
                if ext == ".m4a":
                    raise ExportError(f"FFmpeg 转换 M4A 失败：{ff_exc}") from ff_exc
                used_ffmpeg = False

            if not used_ffmpeg:
                if ext == ".m4a":
                    raise ExportError("当前系统未找到 ffmpeg，无法导出 M4A/AAC 格式，请改选 WAV / FLAC / MP3。")
                import soundfile as sf  # noqa: PLC0415

                fmt, subtype = STEM_EXPORT_FORMATS[ext]
                with sf.SoundFile(str(src), mode="r") as reader:
                    with sf.SoundFile(
                        str(tmp),
                        mode="w",
                        samplerate=int(reader.samplerate),
                        channels=int(reader.channels),
                        format=fmt,
                    ) as writer:
                        for block in reader.blocks(blocksize=65536, dtype="float32", always_2d=True):
                            writer.write(block)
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
    model_key: str = "bs_roformer_6s",
    stems: list[Stem] | None = None,
) -> str:
    """按当前分离模型或实际音轨列表，返回界面展示的大白话说明。"""
    keys = {s.key for s in (stems or [])}
    if "piano" in keys:
        diag = analyze_stems_for_piano(stems)
        if diag.kind == "solo_piano":
            return "本曲听起来几乎只有钢琴声，推荐直接使用「原曲直转（float32）」以获得最高保真度。"
        if diag.summary:
            return diag.summary
        return "已提取独立「钢琴」轨，可直接开始转写钢琴 MIDI。"
    if keys:
        if "instrumental" in keys and "other" not in keys:
            return "2 轨分离已完成（超净人声 + 伴奏），可选「伴奏」轨进一步转写或继续「原曲直转」。"
        return "4 轨分离已完成，钢琴声包含在「其他」轨里；若为纯钢琴曲也可改选「原曲直转」。"
    if model_key == "bs_roformer_hyperace_2stage":
        return "日常默认两阶段超净 6 轨：先用 HyperACE v2（11.39/17.70 dB）抽干人声，再对伴奏拆 6 轨。"
    if model_key == "bs_roformer_resurrection_2stage":
        return "难啃流行混音两阶段 6 轨：先用 Resurrection 专精抽净厚和声/强压缩伴奏，再拆 6 轨防漏琴音。"
    if model_key == "bs_roformer_sw_2stage":
        return "经典两阶段超净 6 轨：先用 ViperX-1297 抽干人声，再对伴奏拆 6 轨，流行带唱歌曲的钢琴轨更干净。"
    if model_key in ("bs_roformer_6s", "demucs_6s"):
        return "纯钢琴独奏推荐直接「原曲直转」；含人声/小提琴等伴奏可先用 BS-RoFormer 6 轨提取钢琴轨。"
    if model_key == "bs_roformer_hyperace":
        return "BS-RoFormer HyperACE v2（11.39 / 17.70 dB）：开源最强 2 轨人声/伴奏分离主力。"
    if model_key == "bs_roformer_resurrection":
        return "BS-RoFormer Resurrection：难啃流行混音伴奏专精，人声移除干脆。"
    if model_key == "bs_roformer_revive2":
        return "BS-RoFormer Revive 2：超低串音（Bleedless 极高）去人声专精。"
    if model_key == "bs_roformer_vocals":
        return "BS-RoFormer ViperX 2 轨（SDR 12.98 dB）：经典人声与伴奏分离模型。"
    if model_key in ("bs_roformer_4s", "demucs_ft"):
        return "4 轨精分离模型适合拆出伴奏/人声/鼓/贝斯；纯钢琴曲建议直接「原曲直转」。"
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
        low_vram_safe: bool = False,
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
            if is_gpu_device(device) and is_oom_error(exc):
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
            # 6G/8G 精调/6轨在 CUDA/ROCm 上开启 FP16 autocast 降显存（XPU/CPU 下保持 FP32 保 STFT 安全）
            amp_ctx = (
                gpu_autocast(run_device, dtype=torch.float16)
                if (run_device.startswith("cuda") and use_fp16)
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
        if low_vram_safe:
            eff_segment = min(float(eff_segment or 6.0), 6.0)
        out = None
        try:
            try:
                out = _run_once(model, device, eff_segment)
            except TaskCancelled:
                raise
            except Exception as exc:
                if not is_gpu_device(device) or not is_oom_error(exc):
                    raise SeparationError(f"demucs 推理失败：{exc}") from exc

                # 第 2 级兜底：GPU 下缩小切片到 3.5s 重试
                retried_smaller = False
                if eff_segment is None or eff_segment > 3.5:
                    retried_smaller = True
                    log.warning("Demucs GPU 显存不足，缩小切片到 3.5s 重试：%s", exc)
                    if progress_cb:
                        progress_cb(0.05, "显存紧张，缩小切片重试（3.5s）")
                    empty_cache()
                    try:
                        out = _run_once(model, device, 3.5)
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
            if low_vram_safe:
                self._mm.unload(model_key)
                gc.collect()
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


TWO_STAGE_SEPARATION_MAP: dict[str, tuple[str, str]] = {
    "bs_roformer_hyperace_2stage": ("bs_roformer_hyperace", "BS-RoFormer HyperACE v2"),
    "bs_roformer_resurrection_2stage": ("bs_roformer_resurrection", "BS-RoFormer Resurrection"),
    "bs_roformer_sw_2stage": ("bs_roformer_vocals", "BS-RoFormer ViperX 2 轨"),
}

_ROFORMER_SINGLE_KEYS: frozenset[str] = frozenset({
    "bs_roformer_6s",
    "bs_roformer_vocals",
    "bs_roformer_4s",
    "bs_roformer_hyperace",
    "bs_roformer_resurrection",
    "bs_roformer_revive2",
    "demucs_6s",
})


def dereverb_audio(
    audio_path: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    *,
    device: str | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
    model_manager: ModelManager | None = None,
    low_vram_safe: bool = False,
) -> pathlib.Path:
    """使用 Mel-Band RoFormer 对输入音频执行独立去混响，输出 16-bit 44.1kHz 干声 WAV（自动缓存与卸载显存）。"""
    from ..config import find_model_weight  # noqa: PLC0415

    src = pathlib.Path(audio_path)
    if not src.exists():
        raise SeparationError(f"待去混响音频不存在：{src}")
    if find_model_weight("dereverb_mel_band_roformer") is None:
        raise ModelLoadError(
            "独立「去混响」功能需要 Mel-Band RoFormer 去混响权重（dereverb_mel_band_roformer），请先前往「模型中心」下载。"
        )

    out_base = pathlib.Path(out_dir)
    out_base.mkdir(parents=True, exist_ok=True)
    try:
        st = src.stat()
        sig_src = f"{src.resolve()}|{st.st_mtime_ns}|{st.st_size}".encode("utf-8", errors="replace")
    except OSError:
        sig_src = str(src).encode("utf-8", errors="replace")
    sig = hashlib.sha1(sig_src).hexdigest()[:10]
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", src.stem).strip("._") or "audio"
    target_path = out_base / f"{safe_stem}_{sig}_dry.wav"
    if target_path.is_file() and target_path.stat().st_size > 64:
        if progress_cb:
            progress_cb(1.0, "复用已去混响干声缓存")
        return target_path

    if progress_cb:
        progress_cb(0.02, "解码音频准备去混响")
    data, sr = decode_float(src, sample_rate=44100, channels=2)
    if cancel_cb is not None and cancel_cb():
        raise TaskCancelled("用户取消去混响预处理")
    if data.shape[0] == 1:
        data = np.concatenate([data, data], axis=0)
    elif data.shape[0] > 2:
        data = data[:2]
    if int(data.shape[1]) <= 0:
        raise SeparationError(f"待去混响音频为空：{src.name}")

    sep = RoformerSeparator(model_manager)
    raw_tracks, eff_sr = sep._run_model_on_array(
        "dereverb_mel_band_roformer",
        data,
        device=device,
        progress_cb=progress_cb,
        cancel_cb=cancel_cb,
        unload_after=True,
        low_vram_safe=low_vram_safe,
    )
    t_map = dict(raw_tracks)
    dry_arr = t_map.get("noreverb")
    if dry_arr is None and raw_tracks:
        dry_arr = raw_tracks[0][1]
    if dry_arr is None:
        raise SeparationError("去混响模型未返回有效干声音轨")

    dry_arr = np.asarray(dry_arr, dtype=np.float32)
    in_rms = float(np.sqrt(np.mean(data * data))) if data.size else 0.0
    dry_rms = float(np.sqrt(np.mean(dry_arr * dry_arr))) if dry_arr.size else 0.0
    if in_rms > 1e-4 and dry_rms < in_rms * 0.25:
        log.warning(
            "去混响模型过度削弱非人声/乐器电平（dry_rms=%.5f, in_rms=%.5f），自动保留原音频：%s",
            dry_rms,
            in_rms,
            src.name,
        )
        if progress_cb:
            progress_cb(1.0, "去混响检测到乐器过度衰减，已自动保留原音频")
        return src

    peak = float(np.max(np.abs(dry_arr))) if dry_arr.size else 0.0
    if peak > 1.0:
        dry_arr = dry_arr * (1.0 / peak)

    try:
        import soundfile as sf  # noqa: PLC0415
    except Exception as exc:
        raise SeparationError(f"soundfile 不可用：{exc}") from exc

    tmp_path = out_base / f".{safe_stem}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}.dry.tmp.wav"
    try:
        sf.write(str(tmp_path), dry_arr.T, int(eff_sr or sr), subtype="PCM_16")
        os.replace(tmp_path, target_path)
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass

    if progress_cb:
        progress_cb(1.0, "去混响预处理完成")
    log.info("去混响干声已生成：%s", target_path)
    return target_path


class RoformerSeparator:
    """BS-RoFormer 6 轨 / 4 轨 / 2 轨及两阶段超净 6 轨分离器（CUDA OOM 自适应降重叠/缩切片并回退 CPU）。"""

    def __init__(self, model_manager: ModelManager | None = None):
        self._mm = model_manager or default_model_manager()

    def _run_model_on_array(
        self,
        eff_key: str,
        data: np.ndarray,
        *,
        device: str | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
        num_overlap: int | None = None,
        chunk_size: int | None = None,
        unload_after: bool = False,
        low_vram_safe: bool = False,
    ) -> tuple[list[tuple[str, np.ndarray]], int]:
        from .roformer import separate_with_roformer  # noqa: PLC0415

        eff_device, _note = resolve_device(device or "auto")
        try:
            bundle = self._mm.load_roformer(
                model_key=eff_key, device=eff_device, progress=progress_cb
            )
        except ModelLoadError as exc:
            if is_gpu_device(eff_device) and is_oom_error(exc):
                log.warning("BS-RoFormer (%s) 加载显存不足，回退 CPU：%s", eff_key, exc)
                if progress_cb:
                    progress_cb(0.04, "显存不足，已自动切换 CPU 完成分离")
                self._mm.unload(eff_key)
                empty_cache()
                eff_device = "cpu"
                bundle = self._mm.load_roformer(
                    model_key=eff_key, device="cpu", progress=progress_cb
                )
            else:
                raise

        if cancel_cb is not None and cancel_cb():
            raise TaskCancelled("用户取消音源分离")

        sr = int(bundle.sample_rate)
        raw_tracks: list[tuple[str, np.ndarray]] | None = None
        base_chunk = int(chunk_size or bundle.chunk_size)
        base_overlap = int(num_overlap or bundle.num_overlap)
        if low_vram_safe:
            base_chunk = max(132300, min(base_chunk // 2, 264600))
            base_overlap = min(base_overlap, 2)
            unload_after = True
        try:
            try:
                raw_tracks = separate_with_roformer(
                    bundle,
                    data,
                    chunk_size=base_chunk,
                    num_overlap=base_overlap,
                    progress_cb=progress_cb,
                    cancel_cb=cancel_cb,
                )
            except TaskCancelled:
                raise
            except Exception as exc:
                if not is_gpu_device(eff_device) or not is_oom_error(exc):
                    raise SeparationError(f"BS-RoFormer 推理失败：{exc}") from exc

                smaller_chunk = max(132300, min(base_chunk // 2, 264600))
                smaller_overlap = min(base_overlap, 2)
                log.warning(
                    "BS-RoFormer (%s) CUDA OOM，缩小切片至 %d（overlap=%d）重试：%s",
                    eff_key, smaller_chunk, smaller_overlap, exc,
                )
                if progress_cb:
                    progress_cb(0.05, "显存紧张，缩小切片重试分离")
                empty_cache()
                try:
                    raw_tracks = separate_with_roformer(
                        bundle,
                        data,
                        chunk_size=smaller_chunk,
                        num_overlap=smaller_overlap,
                        progress_cb=progress_cb,
                        cancel_cb=cancel_cb,
                    )
                except TaskCancelled:
                    raise
                except Exception as exc2:
                    if not is_oom_error(exc2):
                        raise SeparationError(f"BS-RoFormer 推理失败：{exc2}") from exc2
                    log.warning("BS-RoFormer (%s) CUDA 仍 OOM，自动回退 CPU：%s", eff_key, exc2)
                    if progress_cb:
                        progress_cb(0.05, "显存不足，已自动切换 CPU 完成分离")
                    bundle = None  # type: ignore[assignment]
                    self._mm.unload(eff_key)
                    empty_cache()
                    cpu_bundle = self._mm.load_roformer(
                        model_key=eff_key, device="cpu", progress=None
                    )
                    try:
                        raw_tracks = separate_with_roformer(
                            cpu_bundle,
                            data,
                            chunk_size=smaller_chunk,
                            num_overlap=smaller_overlap,
                            progress_cb=progress_cb,
                            cancel_cb=cancel_cb,
                        )
                    except TaskCancelled:
                        raise
                    except Exception as exc3:
                        raise SeparationError(
                            f"BS-RoFormer CPU 回退推理失败：{exc3}"
                        ) from exc3
        finally:
            if unload_after:
                self._mm.unload(eff_key)
                gc.collect()
            empty_cache()

        return raw_tracks or [], sr

    def separate(
        self,
        audio_path: str | pathlib.Path,
        out_dir: str | pathlib.Path,
        device: str | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
        model_key: str = "bs_roformer_6s",
        num_overlap: int | None = None,
        chunk_size: int | None = None,
        before_write: Callable[[], None] | None = None,
        low_vram_safe: bool = False,
    ) -> list[Stem]:
        src = pathlib.Path(audio_path)
        if not src.exists():
            raise SeparationError(f"音频不存在：{src}")
        out_base = pathlib.Path(out_dir)
        out_base.mkdir(parents=True, exist_ok=True)

        if model_key in TWO_STAGE_SEPARATION_MAP:
            s1_key, s1_label = TWO_STAGE_SEPARATION_MAP[model_key]
            return self.separate_two_stage(
                src,
                out_base,
                device=device,
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
                num_overlap=num_overlap,
                chunk_size=chunk_size,
                before_write=before_write,
                stage1_key=s1_key,
                stage1_label=s1_label,
                low_vram_safe=low_vram_safe,
            )

        eff_key = "bs_roformer_6s" if model_key == "demucs_6s" else model_key
        if progress_cb:
            progress_cb(0.02, "解码音频")
        data, sr = decode_float(src, sample_rate=44100, channels=2)
        if cancel_cb is not None and cancel_cb():
            raise TaskCancelled("用户取消音源分离")
        if data.shape[0] == 1:
            data = np.concatenate([data, data], axis=0)
        elif data.shape[0] > 2:
            data = data[:2]
        total = int(data.shape[1])
        if total <= 0:
            raise SeparationError(f"解码后的音频为空：{src.name}")

        raw_tracks, eff_sr = self._run_model_on_array(
            eff_key,
            data,
            device=device,
            progress_cb=progress_cb,
            cancel_cb=cancel_cb,
            num_overlap=num_overlap,
            chunk_size=chunk_size,
            unload_after=bool(low_vram_safe),
            low_vram_safe=low_vram_safe,
        )

        if progress_cb:
            progress_cb(0.95, "写入音轨")
        duration = total / max(1, eff_sr)
        stems = _write_stems(
            out_base, raw_tracks, eff_sr, duration, before_write=before_write
        )
        if progress_cb:
            progress_cb(1.0, "分离完成")
        return stems

    def separate_two_stage(
        self,
        src: pathlib.Path,
        out_base: pathlib.Path,
        *,
        device: str | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
        cancel_cb: Callable[[], bool] | None = None,
        num_overlap: int | None = None,
        chunk_size: int | None = None,
        before_write: Callable[[], None] | None = None,
        stage1_key: str = "bs_roformer_vocals",
        stage1_label: str = "BS-RoFormer ViperX 2 轨",
        low_vram_safe: bool = False,
    ) -> list[Stem]:
        """两阶段超净 6 轨：先用一阶段人声/伴奏模型抽干人声并释放显存，再由 BS-RoFormer-SW 拆 6 轨。"""
        from ..config import find_model_weight  # noqa: PLC0415

        if find_model_weight(stage1_key) is None:
            raise ModelLoadError(
                f"两阶段超净 6 轨需要 {stage1_label}（{stage1_key}），请先前往「模型中心」下载。"
            )
        if find_model_weight("bs_roformer_6s") is None:
            raise ModelLoadError(
                "两阶段超净 6 轨需要 BS-RoFormer 6 轨权重（bs_roformer_6s），请先前往「模型中心」下载。"
            )

        if progress_cb:
            progress_cb(0.02, f"解码音频（两阶段超净 6 轨 · {stage1_label}）")
        data, sr = decode_float(src, sample_rate=44100, channels=2)
        if cancel_cb is not None and cancel_cb():
            raise TaskCancelled("用户取消音源分离")
        if data.shape[0] == 1:
            data = np.concatenate([data, data], axis=0)
        elif data.shape[0] > 2:
            data = data[:2]
        total = int(data.shape[1])
        if total <= 0:
            raise SeparationError(f"解码后的音频为空：{src.name}")

        def _p1(frac: float, msg: str) -> None:
            if progress_cb:
                progress_cb(0.03 + 0.43 * max(0.0, min(1.0, float(frac))), f"[1/2 {stage1_label}] {msg}")

        stage1_tracks, sr1 = self._run_model_on_array(
            stage1_key,
            data,
            device=device,
            progress_cb=_p1,
            cancel_cb=cancel_cb,
            num_overlap=num_overlap,
            chunk_size=chunk_size,
            unload_after=True,
            low_vram_safe=low_vram_safe,
        )
        s1_map = dict(stage1_tracks)
        clean_vocals = s1_map.get("vocals")
        instrumental = s1_map.get("instrumental")
        if clean_vocals is None or instrumental is None:
            instrumental = data
            clean_vocals = np.zeros_like(data)

        def _p2(frac: float, msg: str) -> None:
            if progress_cb:
                progress_cb(0.47 + 0.46 * max(0.0, min(1.0, float(frac))), f"[2/2 伴奏拆 6 轨] {msg}")

        stage2_tracks, sr2 = self._run_model_on_array(
            "bs_roformer_6s",
            instrumental,
            device=device,
            progress_cb=_p2,
            cancel_cb=cancel_cb,
            num_overlap=num_overlap,
            chunk_size=chunk_size,
            unload_after=True,
            low_vram_safe=low_vram_safe,
        )

        # 将 6 轨中残留的极微弱 vocals 能量并入 other，换回 stage1 超净 vocals
        s2_map = dict(stage2_tracks)
        other_arr = s2_map.get("other")
        resid_vocal = s2_map.get("vocals")
        if other_arr is not None and resid_vocal is not None:
            other_arr = (other_arr + resid_vocal).astype(np.float32, copy=False)
            s2_map["other"] = other_arr
        s2_map["vocals"] = clean_vocals

        ordered_keys = ["bass", "drums", "other", "vocals", "guitar", "piano"]
        merged_tracks: list[tuple[str, np.ndarray]] = [
            (k, s2_map[k]) for k in ordered_keys if k in s2_map
        ]
        for k, arr_v in stage2_tracks:
            if k not in ordered_keys:
                merged_tracks.append((k, arr_v))
        merged_tracks = _conserve_mixture_residual(data, merged_tracks)

        if progress_cb:
            progress_cb(0.95, "写入两阶段超净 6 轨音频")
        eff_sr = sr2 or sr1 or sr
        duration = total / max(1, eff_sr)
        stems = _write_stems(
            out_base, merged_tracks, eff_sr, duration, before_write=before_write
        )
        if progress_cb:
            progress_cb(1.0, "两阶段超净 6 轨分离完成")
        return stems


def separate_audio(
    audio_path: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    model_key: str = "bs_roformer_hyperace_2stage",
    device: str | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
    model_manager: ModelManager | None = None,
    before_write: Callable[[], None] | None = None,
    dereverb: bool = False,
    dereverb_dir: str | pathlib.Path | None = None,
    low_vram_safe: bool = False,
) -> list[Stem]:
    """统一音源分离入口（支持去混响预处理、HyperACE/Resurrection/ViperX 两阶段 6 轨、BS-RoFormer 与 Demucs）。"""
    effective_audio: str | pathlib.Path = audio_path
    eff_progress = progress_cb
    if dereverb:
        pre_dir = pathlib.Path(dereverb_dir) if dereverb_dir else (pathlib.Path(out_dir) / "_dereverb")
        dry_path = dereverb_audio(
            audio_path,
            pre_dir,
            device=device,
            progress_cb=(
                (lambda f, s: progress_cb(0.28 * max(0.0, min(1.0, float(f))), f"[去混响] {s}"))
                if progress_cb
                else None
            ),
            cancel_cb=cancel_cb,
            model_manager=model_manager,
            low_vram_safe=low_vram_safe,
        )
        effective_audio = dry_path
        if progress_cb:
            eff_progress = lambda f, s: progress_cb(0.28 + 0.72 * max(0.0, min(1.0, float(f))), s)

    if model_key in TWO_STAGE_SEPARATION_MAP or model_key in _ROFORMER_SINGLE_KEYS:
        eff = "bs_roformer_6s" if model_key == "demucs_6s" else model_key
        return RoformerSeparator(model_manager).separate(
            effective_audio,
            out_dir,
            device=device,
            progress_cb=eff_progress,
            cancel_cb=cancel_cb,
            model_key=eff,
            before_write=before_write,
            low_vram_safe=low_vram_safe,
        )
    effective = model_key if model_key in ("demucs", "demucs_ft") else "demucs_ft"
    return DemucsSeparator(model_manager).separate(
        effective_audio,
        out_dir,
        device=device,
        progress_cb=eff_progress,
        cancel_cb=cancel_cb,
        model_key=effective,
        before_write=before_write,
        low_vram_safe=low_vram_safe,
    )
