"""模型管理：按需加载 / 用后释放 / 单模型显存驻留 / 设备选择。

当前管理的模型：

- ``transkun``           钢琴转写主力模型 Transkun 2.0（PyTorch GPU/CPU）
- ``aria_amt``           钢琴转写复杂翻弹旗舰 Aria-AMT（PyTorch GPU/CPU，4G+）
- ``demucs_6s``          6 轨音源分离 htdemucs_6s（含独立钢琴，默认推荐）
- ``demucs``             标准 4 轨音源分离 htdemucs（PyTorch GPU/CPU）
- ``demucs_ft``          高质 4 轨精调 htdemucs_ft（4 模型集成，6G+）

约定：
- 任务开始前按需 load；加载 GPU 模型前自动释放其他已驻留的 GPU 模型（单模型驻留，
  避免 4G/6G/8G 显卡因前序任务残余权重触发显存溢出）。
- 任务结束（成功/失败/取消）后 unload 并调用 ``torch.cuda.empty_cache()``。
- 加载失败统一抛 ``ModelLoadError``。
"""

from __future__ import annotations

import gc
import os
import pathlib
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from ..config import (
    DEMUCS_MODEL_NAME,
    aria_amt_weight_path,
    bytedance_weight_path,
    demucs_repo_dir,
    find_model_weight,
    has_hf_token,
    load_hf_token,
    mask_secret,
    muscriptor_model_dir,
    roformer_weight_and_config,
    transkun_conf_path,
    transkun_weight_path,
    weight_file_complete,
)
from ..exceptions import ModelLoadError
from ..logging_setup import get_logger
from .gpu import empty_cache, gpu_stats, reset_peak_memory, resolve_device

log = get_logger("model_manager")

_DEMUCS_META: dict[str, tuple[str, str]] = {
    "demucs": (DEMUCS_MODEL_NAME, "Demucs htdemucs"),
    "demucs_6s": ("htdemucs_6s", "Demucs htdemucs_6s"),
    "demucs_ft": ("htdemucs_ft", "Demucs htdemucs_ft"),
}


@dataclass
class ModelInfo:
    key: str
    name: str
    kind: str
    device: str
    loaded: bool = False
    detail: str = ""
    extra: dict = field(default_factory=dict)


_PROGRESS = Callable[[float, str], None]
_CPU_THREADS_CONFIGURED = False


def _apply_torch_cpu_headroom() -> None:
    """多核 CPU 下为 GUI 主线程与音频线程保留至少 2 个空闲逻辑核，防止推理占满全核卡顿。"""
    global _CPU_THREADS_CONFIGURED
    if _CPU_THREADS_CONFIGURED:
        return
    _CPU_THREADS_CONFIGURED = True
    try:
        cores = os.cpu_count() or 0
        if cores >= 4:
            target = max(1, cores - 2)
            if torch.get_num_threads() > target:
                torch.set_num_threads(target)
    except Exception:  # noqa: BLE001
        pass


class ModelManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._models: dict[str, Any] = {}
        self._info: dict[str, ModelInfo] = {}

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def is_loaded(self, key: str) -> bool:
        with self._lock:
            return key in self._models

    def get(self, key: str) -> Any:
        with self._lock:
            if key not in self._models:
                raise ModelLoadError(f"模型未加载：{key}")
            return self._models[key]

    def info(self, key: str) -> ModelInfo | None:
        with self._lock:
            return self._info.get(key)

    def snapshot(self) -> list[ModelInfo]:
        with self._lock:
            return list(self._info.values())

    @property
    def loaded_keys(self) -> list[str]:
        with self._lock:
            return list(self._models.keys())

    # ------------------------------------------------------------------
    # 加载
    # ------------------------------------------------------------------
    def _evict_gpu_models(self, keep_key: str) -> None:
        """单模型 GPU 驻留：加载新 GPU 模型前先释放其他占用 CUDA 显存的模型。"""
        with self._lock:
            others = list(self._models.keys())
        for other in others:
            if other == keep_key:
                continue
            info = self.info(other)
            if info is not None and (info.device or "").lower().startswith("cuda"):
                log.info("单模型显存驻留：加载 %s 前先释放 %s", keep_key, other)
                self.unload(other)

    def _reuse_if_loaded(self, key: str, target_device: str) -> Any | None:
        with self._lock:
            if key not in self._models:
                return None
            info = self._info.get(key)
            if info is not None and info.device != target_device:
                self.unload(key)
                return None
            return self._models[key]

    def load_transkun(
        self,
        device: str | None = None,
        progress: _PROGRESS | None = None,
    ) -> Any:
        _apply_torch_cpu_headroom()
        key = "transkun"
        device, _note = resolve_device(device or "auto")
        cached = self._reuse_if_loaded(key, device)
        if cached is not None:
            return cached
        if device.startswith("cuda"):
            self._evict_gpu_models(key)

        if progress:
            progress(0.05, "读取 Transkun 配置")
        try:
            import moduleconf  # noqa: PLC0415
            from transkun import ModelTransformer  # noqa: PLC0415
        except Exception as exc:
            raise ModelLoadError(f"Transkun 依赖导入失败：{exc}") from exc

        from ..config import weight_file_complete  # noqa: PLC0415

        weight = pathlib.Path(transkun_weight_path())
        conf_file = pathlib.Path(transkun_conf_path())
        ok_w, why_w = weight_file_complete(weight)
        if not ok_w:
            raise ModelLoadError(f"Transkun 权重缺失或不完整（{why_w}）：{weight}")
        if not conf_file.is_file():
            raise ModelLoadError(f"Transkun 配置不存在：{conf_file}")

        model = None
        ckpt = None
        state = None
        try:
            conf_manager = moduleconf.parseFromFile(str(conf_file))
            TransKun = conf_manager["Model"].module.TransKun
            conf = conf_manager["Model"].config
            if progress:
                progress(0.2, "构建 Transkun 模型")
            model = TransKun(conf=conf)
            if progress:
                progress(0.45, "加载权重")
            ckpt = torch.load(str(weight), map_location="cpu", weights_only=False)
            state = ckpt.get("best_state_dict") or ckpt.get("state_dict")
            if state is None:
                raise ModelLoadError("权重文件中没有 best_state_dict / state_dict")
            missing, unexpected = model.load_state_dict(state, strict=False)
            del ckpt, state
            ckpt = None
            state = None
            if missing:
                log.debug("Transkun 缺失键 %d 个", len(missing))
            if unexpected:
                log.debug("Transkun 多余键 %d 个", len(unexpected))
            model.to(device)
            model.eval()
            torch.set_grad_enabled(False)
        except ModelLoadError:
            model = None
            ckpt = None
            state = None
            gc.collect()
            empty_cache()
            raise
        except Exception as exc:
            model = None
            ckpt = None
            state = None
            gc.collect()
            empty_cache()
            raise ModelLoadError(f"Transkun 加载失败：{exc}") from exc

        with self._lock:
            self._models[key] = model
            self._info[key] = ModelInfo(
                key=key,
                name="Transkun 2.0",
                kind="transcription",
                device=device,
                loaded=True,
                detail=f"{weight.name} · fs={model.fs} · {len(model.targetMIDIPitch)} pitches",
                extra={"fs": model.fs, "hop": model.hopSize, "window": model.windowSize},
            )
        log.info("Transkun 已加载到 %s", device)
        return model

    def load_demucs(
        self,
        device: str | None = None,
        progress: _PROGRESS | None = None,
        model_key: str = "demucs",
    ) -> Any:
        _apply_torch_cpu_headroom()
        if model_key not in _DEMUCS_META:
            raise ModelLoadError(f"不支持的 Demucs 模型：{model_key}")
        model_name, display_name = _DEMUCS_META[model_key]
        device, _note = resolve_device(device or "auto")
        cached = self._reuse_if_loaded(model_key, device)
        if cached is not None:
            return cached
        if device.startswith("cuda"):
            self._evict_gpu_models(model_key)

        try:
            import demucs  # noqa: PLC0415
            from demucs.repo import BagOnlyRepo, LocalRepo  # noqa: PLC0415
        except Exception as exc:
            raise ModelLoadError(f"demucs 依赖导入失败：{exc}") from exc

        if progress:
            progress(0.2, f"加载 {display_name} 权重")
        # 权重已随包/本地缓存；离线模式跳过 HF 的 5 次超时重试（约 30s）
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        repo = demucs_repo_dir(model_key)
        model = None
        try:
            if find_model_weight(model_key) is None:
                raise ModelLoadError(
                    f"{display_name} 权重缺失或不完整，请先在「模型」页下载：{repo}"
                )
            if model_key == "demucs":
                local_weights = repo / f"{model_name}.th"
                log.info("demucs 使用本地权重：%s", local_weights)
                model = LocalRepo(repo).get_model(model_name)
            else:
                yaml_dir = (
                    repo
                    if (repo / f"{model_name}.yaml").is_file()
                    else (pathlib.Path(demucs.__file__).resolve().parent / "remote")
                )
                log.info(
                    "%s 使用离线仓库：weights=%s, yaml=%s",
                    display_name, repo, yaml_dir,
                )
                model = BagOnlyRepo(yaml_dir, LocalRepo(repo)).get_model(model_name)
            model.eval()
            model.to(device)
        except ModelLoadError:
            model = None
            gc.collect()
            empty_cache()
            raise
        except Exception as exc:
            model = None
            gc.collect()
            empty_cache()
            raise ModelLoadError(f"{display_name} 加载失败：{exc}") from exc

        with self._lock:
            self._models[model_key] = model
            self._info[model_key] = ModelInfo(
                key=model_key,
                name=display_name,
                kind="separation",
                device=device,
                loaded=True,
                detail=f"sources={','.join(model.sources)} · sr={model.samplerate}",
                extra={
                    "sources": list(model.sources),
                    "samplerate": model.samplerate,
                    "model_name": model_name,
                },
            )
        log.info("%s 已加载到 %s", display_name, device)
        return model

    def load_aria_amt(
        self,
        device: str | None = None,
        progress: _PROGRESS | None = None,
    ) -> Any:
        """加载 Aria-AMT 钢琴转写旗舰模型（16 kHz，safetensors 权重）。"""
        _apply_torch_cpu_headroom()
        key = "aria_amt"
        device, _note = resolve_device(device or "auto")
        cached = self._reuse_if_loaded(key, device)
        if cached is not None:
            return cached
        if device.startswith("cuda"):
            self._evict_gpu_models(key)

        if progress:
            progress(0.05, "检查 Aria-AMT 依赖与权重")
        try:
            from safetensors.torch import load_file  # noqa: PLC0415

            from .aria_amt import (  # noqa: PLC0415
                DEFAULT_MEDIUM_DOUBLE_CONFIG,
                SAMPLE_RATE,
                AmtEncoderDecoder,
                strip_compiled_prefix,
            )
        except Exception as exc:
            raise ModelLoadError(f"Aria-AMT 依赖导入失败：{exc}") from exc

        weight = pathlib.Path(aria_amt_weight_path())
        if not weight.is_file():
            raise ModelLoadError(
                f"Aria-AMT 权重不存在，请先在「模型」页下载：{weight}"
            )
        from ..config import safetensors_integrity  # noqa: PLC0415

        intact, why = safetensors_integrity(weight)
        if not intact:
            raise ModelLoadError(
                f"Aria-AMT 权重{why}，可能是上次下载中途断开。"
                "请到「模型」页点击「下载模型」，会从断点继续补齐。"
            )

        model = None
        raw_state = None
        cleaned_state = None
        try:
            if progress:
                progress(0.18, "构建 Aria-AMT 网络")
            model = AmtEncoderDecoder(DEFAULT_MEDIUM_DOUBLE_CONFIG)
            if progress:
                progress(0.45, "加载 Aria-AMT 权重")
            raw_state = load_file(str(weight), device="cpu")
            cleaned_state = strip_compiled_prefix(raw_state)
            raw_state = None
            model.load_state_dict(cleaned_state, strict=True)
            cleaned_state = None
            model.to(device)
            model.eval()
            torch.set_grad_enabled(False)
        except ModelLoadError:
            model = None
            raw_state = None
            cleaned_state = None
            gc.collect()
            empty_cache()
            raise
        except Exception as exc:
            model = None
            raw_state = None
            cleaned_state = None
            gc.collect()
            empty_cache()
            raise ModelLoadError(f"Aria-AMT 加载失败：{exc}") from exc

        with self._lock:
            self._models[key] = model
            self._info[key] = ModelInfo(
                key=key,
                name="Aria-AMT",
                kind="transcription",
                device=device,
                loaded=True,
                detail=f"{weight.name} · {SAMPLE_RATE}Hz · 钢琴旗舰",
                extra={"sample_rate": SAMPLE_RATE, "checkpoint": str(weight)},
            )
        log.info("Aria-AMT 已加载到 %s", device)
        return model

    def load_roformer(
        self,
        model_key: str = "bs_roformer_6s",
        device: str | None = None,
        progress: _PROGRESS | None = None,
    ) -> Any:
        """加载 BS-RoFormer（6 轨或 4 轨）并保持单模型 GPU 驻留。"""
        _apply_torch_cpu_headroom()
        key = "bs_roformer_6s" if model_key == "demucs_6s" else model_key
        if key not in ("bs_roformer_6s", "bs_roformer_4s"):
            raise ModelLoadError(f"不支持的 RoFormer 模型：{model_key}")
        eff_device, _note = resolve_device(device or "auto")
        cached = self._reuse_if_loaded(key, eff_device)
        if cached is not None:
            return cached
        if eff_device.startswith("cuda"):
            self._evict_gpu_models(key)

        if progress:
            progress(0.05, f"检查 {key} 权重与 YAML 配置")
        if find_model_weight(key) is None:
            raise ModelLoadError(f"{key} 权重或 YAML 配置缺失或不完整，请先在模型中心下载")

        ckpt_path, yaml_path = roformer_weight_and_config(key)
        try:
            from .roformer import load_roformer_bundle  # noqa: PLC0415

            if progress:
                progress(0.25, f"加载 {key} 模型权重")
            bundle = load_roformer_bundle(ckpt_path, yaml_path, device=eff_device)
        except ModelLoadError:
            gc.collect()
            empty_cache()
            raise
        except Exception as exc:  # noqa: BLE001
            gc.collect()
            empty_cache()
            raise ModelLoadError(f"{key} 加载失败：{exc}") from exc

        display = "BS-RoFormer 6 轨" if key == "bs_roformer_6s" else "BS-RoFormer 4 轨"
        with self._lock:
            self._models[key] = bundle
            self._info[key] = ModelInfo(
                key=key,
                name=display,
                kind="separation",
                device=eff_device,
                loaded=True,
                detail=f"sources={','.join(bundle.instruments)} · sr={bundle.sample_rate}",
                extra={
                    "sources": list(bundle.instruments),
                    "samplerate": bundle.sample_rate,
                },
            )
        log.info("%s 已加载到 %s", display, eff_device)
        return bundle

    def load_bytedance_hr(
        self,
        device: str | None = None,
        progress: _PROGRESS | None = None,
    ) -> Any:
        """加载 ByteDance High-Res 钢琴转写模型（纯 PyTorch 内嵌）。"""
        _apply_torch_cpu_headroom()
        key = "bytedance_hr"
        eff_device, _note = resolve_device(device or "auto")
        cached = self._reuse_if_loaded(key, eff_device)
        if cached is not None:
            return cached
        if eff_device.startswith("cuda"):
            self._evict_gpu_models(key)

        if progress:
            progress(0.05, "检查 ByteDance High-Res 权重")
        if find_model_weight(key) is None:
            raise ModelLoadError("ByteDance High-Res 权重缺失或不完整，请先在模型中心下载")
        weight = pathlib.Path(bytedance_weight_path())
        try:
            from .piano_engines.bytedance_hr import load_bytedance_model  # noqa: PLC0415

            if progress:
                progress(0.25, "加载 ByteDance High-Res 网络")
            model = load_bytedance_model(weight, device=eff_device)
        except ModelLoadError:
            gc.collect()
            empty_cache()
            raise
        except Exception as exc:  # noqa: BLE001
            gc.collect()
            empty_cache()
            raise ModelLoadError(f"ByteDance High-Res 加载失败：{exc}") from exc

        with self._lock:
            self._models[key] = model
            self._info[key] = ModelInfo(
                key=key,
                name="ByteDance High-Res",
                kind="transcription",
                device=eff_device,
                loaded=True,
                detail=f"{weight.name} · 16000Hz · Note+Pedal",
                extra={"checkpoint": str(weight)},
            )
        log.info("ByteDance High-Res 已加载到 %s", eff_device)
        return model

    def load_muscriptor(
        self,
        device: str | None = None,
        progress: _PROGRESS | None = None,
    ) -> Any:
        """加载 MuScriptor Medium（统一定向模型目录 + 单模型 GPU 驻留）。"""
        _apply_torch_cpu_headroom()
        key = "muscriptor_medium"
        eff_device, _note = resolve_device(device or "auto")
        cached = self._reuse_if_loaded(key, eff_device)
        if cached is not None:
            return cached
        if eff_device.startswith("cuda"):
            self._evict_gpu_models(key)

        if progress:
            progress(0.08, "检查 MuScriptor Medium 模型权重与环境")
        token = load_hf_token()
        cache_dir = muscriptor_model_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(cache_dir)
        os.environ["HF_HUB_CACHE"] = str(cache_dir)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache_dir)
        if token:
            os.environ["HF_TOKEN"] = token

        local_weights = cache_dir / "model.safetensors"
        ok_weights, _reason = weight_file_complete(local_weights)
        if not ok_weights:
            if not has_hf_token():
                raise ModelLoadError(
                    "MuScriptor Medium 尚未配置 HF 密钥并下载模型，请先前往「模型中心」完成 4 步配置密钥并下载（约 1.2 GB）。"
                )
            raise ModelLoadError(
                "MuScriptor Medium 模型权重尚未下载或文件不完整，请先前往「模型中心」点击下载（约 1.2 GB）。"
            )

        try:
            from muscriptor import TranscriptionModel  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError(
                f"MuScriptor Medium 模型权重已就绪，但缺少 muscriptor 运行包（{exc}）。请前往「模型中心 → MuScriptor Medium」点击「补装运行组件」。"
            ) from exc

        try:
            if progress:
                progress(0.3, "加载 MuScriptor Medium（约 1.2 GB）")
            try:
                model = TranscriptionModel.load_model(local_weights, device=eff_device)
            except TypeError:
                model = TranscriptionModel.load_model(local_weights)
        except Exception as exc:  # noqa: BLE001
            gc.collect()
            empty_cache()
            raise ModelLoadError(f"MuScriptor Medium 加载失败：{mask_secret(str(exc))}") from exc

        with self._lock:
            self._models[key] = model
            self._info[key] = ModelInfo(
                key=key,
                name="MuScriptor Medium",
                kind="transcription",
                device=eff_device,
                loaded=True,
                detail=f"CC BY-NC 4.0 · cache={cache_dir}",
                extra={"cache_dir": str(cache_dir)},
            )
        log.info("MuScriptor Medium 已加载到 %s", eff_device)
        return model

    # ------------------------------------------------------------------
    # 释放
    # ------------------------------------------------------------------
    def unload(self, key: str) -> None:
        with self._lock:
            model = self._models.pop(key, None)
            info = self._info.get(key)
            if info:
                info.loaded = False
        if model is None:
            return
        try:
            if hasattr(model, "decoder") and hasattr(model.decoder, "clear_cache"):
                model.decoder.clear_cache()
            if hasattr(model, "model") and hasattr(model.model, "cpu"):
                model.model.cpu()
            elif hasattr(model, "cpu"):
                model.cpu()
        except Exception:
            pass
        try:
            del model
        except Exception:
            pass
        gc.collect()
        empty_cache()
        log.info("模型已释放：%s", key)

    def unload_all(self) -> None:
        for key in self.loaded_keys:
            self.unload(key)

    def reset_device(self, key: str, device: str) -> None:
        """把已加载模型移动到另一设备（仅对 torch 模型有效）。"""
        target_device, _ = resolve_device(device or "auto")
        if target_device.startswith("cuda"):
            self._evict_gpu_models(key)
        with self._lock:
            model = self._models.get(key)
            if model is None:
                return
            info = self._info.get(key)
            prev_device = info.device if info else ""
        if hasattr(model, "to"):
            model.to(target_device)
        with self._lock:
            info = self._info.get(key)
            if info:
                info.device = target_device
        if (prev_device or "").startswith("cuda") and not target_device.startswith("cuda"):
            gc.collect()
            empty_cache()


_default_manager: ModelManager | None = None


def default_model_manager() -> ModelManager:
    global _default_manager
    if _default_manager is None:
        _default_manager = ModelManager()
    return _default_manager


def memory_snapshot() -> str:
    return gpu_stats().describe()
