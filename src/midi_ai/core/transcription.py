"""MIDI 转写模块：Transcriber 抽象 + Transkun 2.0 / Aria-AMT 钢琴双旗舰实现。

输出约定：
- ``transcribe`` 写原始模型输出到 ``out_path``，返回 ``MidiProject``。
- 后处理由任务层调用 ``postprocess.process_project`` 生成最终文件，
  原始输出保留，便于多模型对比。
"""

from __future__ import annotations

import math
import os
import pathlib
import shutil
import tempfile
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from ..exceptions import ModelLoadError, TaskCancelled, TranscriptionError
from ..logging_setup import get_logger
from .aria_amt import SAMPLE_RATE as ARIA_SAMPLE_RATE
from .aria_amt import transcribe_waveform
from .audio import decode_float
from .gpu import empty_cache, is_gpu_device, is_oom_error, resolve_device
from .midi_project import MidiProject
from .model_manager import ModelManager, default_model_manager
from .piano_engines import (
    AdtofDrumTranscriber,
    ByteDanceHrTranscriber,
    EnsembleProTranscriber,
    EnsembleUltraTranscriber,
    MuScriptorGgufTranscriber,
    MuScriptorLargeTranscriber,
    MuScriptorTranscriber,
    RmvpeVocalTranscriber,
)

log = get_logger("transcription")


def _file_size(path: pathlib.Path) -> int:
    try:
        return path.stat().st_size if path.exists() else -1
    except OSError:
        return -1


def _describe_read_failure(
    src: pathlib.Path,
    read_path: pathlib.Path,
    method: str,
    exc: Exception,
) -> str:
    """把音频读取失败拼成可直接定位的报错文本（含完整堆栈）。"""
    tb = traceback.format_exc()
    return (
        f"Transkun 读取音频失败：{exc}\n"
        f"原始音频路径：{src}\n"
        f"实际读取路径：{read_path}\n"
        f"实际读取文件是否存在：{read_path.exists()}\n"
        f"实际读取文件大小：{_file_size(read_path)} bytes\n"
        f"读取方法：{method}\n"
        f"完整异常堆栈：\n{tb}"
    )


def read_audio_for_transkun(src: pathlib.Path) -> tuple[int, np.ndarray]:
    """直接以项目内置解码管线读取原生 float32 双声道音频，返回 ``(sample_rate, (samples, 2) float32)``。

    v1.0.0 彻底移除「先转 PCM16 临时 WAV 再经 pydub 读取」的旧链路，
    消除 16-bit 量化损失并直喂高动态 float32 PCM（归一化幅度 [-1.0, 1.0]）。
    """
    method = "decode_float(原生 float32 双声道)"
    read_path = src
    try:
        log.info(
            "[transkun] 原生 float32 音频读取：source=%s exists=%s size=%s",
            src, src.exists(), _file_size(src),
        )
        data, sr = decode_float(src, sample_rate=None, channels=2)
        arr = np.ascontiguousarray(data.T, dtype=np.float32)
        log.info(
            "[transkun] float32 读取成功：fs=%s shape=%s dtype=%s min=%.6f max=%.6f",
            sr, arr.shape, arr.dtype,
            float(arr.min()) if arr.size else 0.0,
            float(arr.max()) if arr.size else 0.0,
        )
        return int(sr), arr
    except Exception as exc:
        log.error(
            "[transkun] 音频读取失败：source=%s exists=%s size=%s method=%s",
            src, src.exists(), _file_size(src), method,
            exc_info=True,
        )
        raise TranscriptionError(
            _describe_read_failure(src, read_path, method, exc)
        ) from exc


@dataclass
class TranscribeParams:
    device: str = "cuda"
    segment_size: float = 16.0
    segment_hop: float = 8.0
    discard_second_half: bool = False
    merge_incomplete: bool = True
    muscriptor_instruments: tuple[str, ...] = ("acoustic_piano",)
    gguf_variant: str = "medium"
    gguf_resume: bool = True
    # Basic Pitch (兼容旧参数字段)
    onset_threshold: float = 0.5
    frame_threshold: float = 0.3
    minimum_note_length: float = 60.0
    melodia_trick: bool = True
    midi_tempo: float = 120.0

    def describe(self) -> str:
        return (
            f"device={self.device}, segment={self.segment_size}s/"
            f"{self.segment_hop}s"
        )


ProgressCb = Callable[[float, str], None]
CancelCb = Callable[[], bool]


class Transcriber(ABC):
    """钢琴转写器统一接口。"""

    name: str = "base"
    key: str = "base"

    @abstractmethod
    def transcribe(
        self,
        audio_path: str | pathlib.Path,
        out_path: str | pathlib.Path,
        params: TranscribeParams,
        progress_cb: ProgressCb | None = None,
        cancel_cb: CancelCb | None = None,
    ) -> MidiProject:
        """把音频转写为 MIDI，写出原始结果，返回内存对象。"""


class TranskunTranscriber(Transcriber):
    name = "Transkun 2.0"
    key = "transkun"

    def __init__(self, model_manager: ModelManager | None = None):
        self._mm = model_manager or default_model_manager()

    def transcribe(
        self,
        audio_path: str | pathlib.Path,
        out_path: str | pathlib.Path,
        params: TranscribeParams,
        progress_cb: ProgressCb | None = None,
        cancel_cb: CancelCb | None = None,
    ) -> MidiProject:
        src = pathlib.Path(audio_path)
        if not src.exists():
            raise TranscriptionError(f"音频不存在：{src}")
        out = pathlib.Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        # 先在加载模型前解析真实可用设备：旧驱动下 load 完再判断会导致
        # 张量 .to("cuda") 直接崩，因此统一走探针回退。
        device, _note = resolve_device(params.device)
        try:
            model = self._mm.load_transkun(device=device, progress=progress_cb)
        except ModelLoadError as exc:
            if is_gpu_device(device) and is_oom_error(exc):
                log.warning("Transkun 加载时显存不足，自动回退 CPU：%s", exc)
                if progress_cb:
                    progress_cb(0.03, "显存不足，已自动切换 CPU 完成转写")
                self._mm.unload("transkun")
                empty_cache()
                device = "cpu"
                model = self._mm.load_transkun(device="cpu", progress=progress_cb)
            else:
                raise

        try:
            from transkun.Data import writeMidi  # noqa: PLC0415
        except Exception as exc:
            raise TranscriptionError(f"Transkun 依赖导入失败：{exc}") from exc

        if progress_cb:
            progress_cb(0.03, "读取 float32 高动态音频")
        fs, audio = read_audio_for_transkun(src)
        if audio is None or np.asarray(audio).size == 0 or fs <= 0:
            raise TranscriptionError(f"音频内容为空或采样率无效：{src.name}")
        if float(params.segment_hop) <= 0.0:
            raise TranscriptionError(f"非法分段步长：{params.segment_hop}")

        eff_hop = float(params.segment_hop)
        if not params.discard_second_half and eff_hop < float(params.segment_size) * 0.45:
            safe_hop = float(params.segment_size) * 0.5
            log.info(
                "Transkun 分段步长 %.1fs < 45%% 窗长（会触发上游重叠拼接碎音），自动恢复原生步长 %.1fs",
                eff_hop,
                safe_hop,
            )
            eff_hop = safe_hop

        if fs != model.fs:
            try:
                import soxr  # noqa: PLC0415
                audio = soxr.resample(audio, fs, model.fs)
            except Exception as exc:
                raise TranscriptionError(f"重采样失败（{fs}→{model.fs}）：{exc}") from exc

        def _run_transkun(run_model, run_device: str):
            x_dev = torch.from_numpy(audio).to(run_device)
            hop = int(run_model.hopSize)
            fs_model = int(run_model.fs)
            step = int(math.ceil(eff_hop * fs_model / hop)) * hop
            segment_size = int(math.ceil(params.segment_size * fs_model))
            pad_begin = max(0.0, params.segment_size - eff_hop)
            arr = np.asarray(audio)
            n_samples = int(arr.shape[-2]) if arr.ndim >= 2 else int(arr.shape[-1])
            padded_len = n_samples + 2 * int(math.ceil(pad_begin * fs_model))
            total_segments = max(1, math.ceil(padded_len / max(1, step)))
            log.debug("转写分段：%d 样本 → %d 段（step=%d, segment=%d）",
                      n_samples, total_segments, step, segment_size)
            counter = {"done": 0}
            inst_dict = getattr(run_model, "__dict__", {})
            had_inst_attr = "transcribeFrames" in inst_dict
            orig = run_model.transcribeFrames

            def _wrapped(*args, **kwargs):
                if cancel_cb is not None and cancel_cb():
                    raise TaskCancelled("用户取消转写")
                counter["done"] += 1
                if progress_cb:
                    frac = min(1.0, counter["done"] / total_segments)
                    progress_cb(0.05 + 0.9 * frac,
                                f"转写中 {counter['done']}/{total_segments} 段")
                return orig(*args, **kwargs)

            try:
                run_model.transcribeFrames = _wrapped  # type: ignore[method-assign]
                if progress_cb:
                    progress_cb(0.05, "开始转写")
                return run_model.transcribe(
                    x_dev,
                    stepInSecond=eff_hop,
                    segmentSizeInSecond=params.segment_size,
                    discardSecondHalf=params.discard_second_half,
                    mergeIncompleteEvent=params.merge_incomplete,
                )
            finally:
                if had_inst_attr:
                    run_model.transcribeFrames = orig  # type: ignore[method-assign]
                else:
                    try:
                        delattr(run_model, "transcribeFrames")
                    except Exception:
                        run_model.transcribeFrames = orig  # type: ignore[method-assign]
                del x_dev
                empty_cache()

        try:
            notes = _run_transkun(model, device)
        except TaskCancelled:
            raise
        except Exception as exc:
            if is_gpu_device(device) and is_oom_error(exc):
                log.warning("Transkun CUDA 显存不足，自动切换 CPU 重试：%s", exc)
                if progress_cb:
                    progress_cb(0.05, "显存不足，已自动切换 CPU 完成转写")
                model = None
                self._mm.unload("transkun")
                empty_cache()
                cpu_model = self._mm.load_transkun(device="cpu")
                try:
                    notes = _run_transkun(cpu_model, "cpu")
                except TaskCancelled:
                    raise
                except Exception as exc2:
                    raise TranscriptionError(f"Transkun CPU 回退推理失败：{exc2}") from exc2
            else:
                raise TranscriptionError(f"Transkun 推理失败：{exc}") from exc

        if cancel_cb is not None and cancel_cb():
            raise TaskCancelled("用户取消转写")
        if not notes:
            log.warning("Transkun 未识别到音符：%s", src)

        tmp_mid = out.with_name(f".{out.name}.{os.getpid()}.tmp.mid")
        try:
            pm = writeMidi(notes, resolution=960)
            pm.write(str(tmp_mid))
            os.replace(tmp_mid, out)
        except Exception as exc:
            try:
                tmp_mid.unlink(missing_ok=True)
            except OSError:
                pass
            raise TranscriptionError(f"Transkun 写出 MIDI 失败：{exc}") from exc

        project = MidiProject.from_pretty_midi(pm, source=self.key, name=out.stem)
        log.info("Transkun 完成：%s → %d 音符", src.name, project.note_count)
        if progress_cb:
            progress_cb(1.0, "转写完成")
        return project


def _mido_to_project(midi_file, source: str, name: str) -> MidiProject:
    """将 ``mido.MidiFile`` 转为 ``MidiProject``（保留钢琴音色与踏板信息）。"""
    import pretty_midi  # noqa: PLC0415

    with tempfile.TemporaryDirectory(prefix="aria_amt_midi_") as tmpdir:
        tmp_mid = pathlib.Path(tmpdir) / "decoded.mid"
        midi_file.save(str(tmp_mid))
        pm = pretty_midi.PrettyMIDI(str(tmp_mid))

    for inst in pm.instruments:
        if not inst.name or inst.name.startswith("Track "):
            inst.name = "Acoustic Grand Piano"
    return MidiProject.from_pretty_midi(pm, source=source, name=name)


class AriaAmtTranscriber(Transcriber):
    """Aria-AMT（EleutherAI）钢琴转写旗舰：对网录/混响/复杂翻弹更稳。

    特性：
    - 使用纯 PyTorch 内嵌推理模块（Apache-2.0），兼容 Python 3.12 与无 ffmpeg 环境；
    - 16 kHz 单声道输入，支持 CUDA（BF16/FP32）自动加速与显存不足回退 CPU；
    - 30 秒滑窗（10 秒步长）分段解码，完整保留力度与延音踏板（CC64）。
    """

    name = "Aria-AMT"
    key = "aria_amt"

    def __init__(self, model_manager: ModelManager | None = None):
        self._mm = model_manager or default_model_manager()

    def transcribe(
        self,
        audio_path: str | pathlib.Path,
        out_path: str | pathlib.Path,
        params: TranscribeParams,
        progress_cb: ProgressCb | None = None,
        cancel_cb: CancelCb | None = None,
    ) -> MidiProject:
        src = pathlib.Path(audio_path)
        if not src.exists():
            raise TranscriptionError(f"音频不存在：{src}")
        out = pathlib.Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        if cancel_cb is not None and cancel_cb():
            raise TaskCancelled("用户取消转写")

        if progress_cb:
            progress_cb(0.02, "解码音频（16 kHz 单声道）")
        try:
            data, _sr = decode_float(
                src, sample_rate=ARIA_SAMPLE_RATE, channels=1
            )
            audio_16k = np.asarray(
                data[0] if data.ndim == 2 else data, dtype=np.float32
            )
        except Exception as exc:
            raise TranscriptionError(f"Aria-AMT 读取音频失败：{exc}") from exc

        device, _note = resolve_device(params.device)
        try:
            model = self._mm.load_aria_amt(device=device, progress=progress_cb)
        except ModelLoadError as exc:
            if is_gpu_device(device) and is_oom_error(exc):
                log.warning("Aria-AMT 加载时显存不足，自动回退 CPU：%s", exc)
                if progress_cb:
                    progress_cb(0.05, "显存不足，已自动切换 CPU 完成转写")
                self._mm.unload("aria_amt")
                empty_cache()
                device = "cpu"
                model = self._mm.load_aria_amt(device="cpu", progress=progress_cb)
            else:
                raise

        try:
            midi_file = transcribe_waveform(
                audio_16k,
                model,
                progress_cb=progress_cb,
                cancel_cb=cancel_cb,
            )
        except TaskCancelled:
            raise
        except Exception as exc:
            if is_gpu_device(device) and is_oom_error(exc):
                log.warning("Aria-AMT CUDA 显存不足，自动切换 CPU 重试：%s", exc)
                if progress_cb:
                    progress_cb(0.08, "显存不足，已自动切换 CPU 完成转写")
                model = None
                self._mm.unload("aria_amt")
                empty_cache()
                cpu_model = self._mm.load_aria_amt(device="cpu")
                try:
                    midi_file = transcribe_waveform(
                        audio_16k,
                        cpu_model,
                        progress_cb=progress_cb,
                        cancel_cb=cancel_cb,
                    )
                except TaskCancelled:
                    raise
                except Exception as exc2:
                    raise TranscriptionError(
                        f"Aria-AMT CPU 回退推理失败：{exc2}"
                    ) from exc2
            else:
                raise TranscriptionError(f"Aria-AMT 推理失败：{exc}") from exc

        if cancel_cb is not None and cancel_cb():
            raise TaskCancelled("用户取消转写")
        if progress_cb:
            progress_cb(0.95, "整理钢琴 MIDI")
        tmp_mid = out.with_name(f".{out.name}.{os.getpid()}.tmp.mid")
        try:
            midi_file.save(str(tmp_mid))
            os.replace(tmp_mid, out)
            project = _mido_to_project(midi_file, source=self.key, name=out.stem)
        except Exception as exc:
            try:
                tmp_mid.unlink(missing_ok=True)
            except OSError:
                pass
            raise TranscriptionError(f"Aria-AMT 写出 MIDI 失败：{exc}") from exc

        log.info("Aria-AMT 完成：%s → %d 音符", src.name, project.note_count)
        if progress_cb:
            progress_cb(1.0, "转写完成")
        return project


_TRANSCRIBERS: dict[str, type[Transcriber]] = {
    EnsembleUltraTranscriber.key: EnsembleUltraTranscriber,
    EnsembleProTranscriber.key: EnsembleProTranscriber,
    TranskunTranscriber.key: TranskunTranscriber,
    AriaAmtTranscriber.key: AriaAmtTranscriber,
    ByteDanceHrTranscriber.key: ByteDanceHrTranscriber,
    MuScriptorLargeTranscriber.key: MuScriptorLargeTranscriber,
    MuScriptorTranscriber.key: MuScriptorTranscriber,
    MuScriptorGgufTranscriber.key: MuScriptorGgufTranscriber,
    RmvpeVocalTranscriber.key: RmvpeVocalTranscriber,
    AdtofDrumTranscriber.key: AdtofDrumTranscriber,
}


def get_transcriber(key: str, model_manager: ModelManager | None = None) -> Transcriber:
    cls = _TRANSCRIBERS.get(key)
    if cls is None:
        raise TranscriptionError(f"未知转写模型：{key}（可选：{list(_TRANSCRIBERS)}）")
    return cls(model_manager)


def available_transcribers() -> list[tuple[str, str]]:
    return [(k, v.name) for k, v in _TRANSCRIBERS.items()]
