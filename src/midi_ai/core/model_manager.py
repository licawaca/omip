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
import json
import os
import pathlib
import struct
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from ..config import (
    DEMUCS_MODEL_NAME,
    adtof_weight_path,
    aria_amt_weight_path,
    beat_this_weight_path,
    btc_chord_weight_path,
    bytedance_weight_path,
    demucs_repo_dir,
    find_model_weight,
    has_hf_token,
    load_hf_token,
    mask_secret,
    muscriptor_large_model_dir,
    muscriptor_model_dir,
    rmvpe_weight_path,
    roformer_weight_and_config,
    transkun_conf_path,
    transkun_weight_path,
    weight_file_complete,
)
from ..exceptions import ModelLoadError
from ..logging_setup import get_logger
from .gpu import empty_cache, gpu_bf16_supported, gpu_stats, is_gpu_device, reset_peak_memory, resolve_device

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


def _remap_muscriptor_weight_key(raw_key: str) -> str:
    """将旧版多 codebook 前缀映射为当前单流 LMModel 参数名。"""
    if raw_key.startswith(("emb.1.", "linears.1.")):
        raise ValueError(
            "Checkpoint has more than one codebook (n_q > 1); "
            "only single-stream models are supported."
        )
    if raw_key.startswith("emb.0."):
        return "emb." + raw_key[len("emb.0.") :]
    if raw_key.startswith("linears.0."):
        return "linear." + raw_key[len("linears.0.") :]
    return raw_key


_SAFETENSORS_DTYPE_MAP: dict[str, torch.dtype] = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


def _parse_safetensors_header(
    fp: Any,
) -> tuple[int, list[tuple[str, torch.dtype, tuple[int, ...], int, int]]]:
    """解析 safetensors 文件头并按数据偏移升序返回张量元信息（避免大文件 mmap）。"""
    len_bytes = fp.read(8)
    if len(len_bytes) != 8:
        raise RuntimeError("Invalid safetensors file: truncated header length")
    (header_size,) = struct.unpack("<Q", len_bytes)
    if header_size <= 0 or header_size > 100 * 1024 * 1024:
        raise RuntimeError(f"Invalid safetensors header size: {header_size}")
    raw_header = fp.read(header_size)
    if len(raw_header) != header_size:
        raise RuntimeError("Invalid safetensors file: truncated header JSON")
    header = json.loads(raw_header.decode("utf-8"))
    data_base = 8 + header_size

    entries: list[tuple[str, torch.dtype, tuple[int, ...], int, int]] = []
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        dtype_name = meta["dtype"]
        if dtype_name not in _SAFETENSORS_DTYPE_MAP:
            raise RuntimeError(f"Unsupported safetensors dtype {dtype_name!r} for {key}")
        shape = tuple(int(dim) for dim in meta["shape"])
        begin, end = (int(v) for v in meta["data_offsets"])
        if begin < 0 or end < begin:
            raise RuntimeError(f"Invalid safetensors offsets for {key}: {(begin, end)}")
        entries.append((key, _SAFETENSORS_DTYPE_MAP[dtype_name], shape, begin, end))

    entries.sort(key=lambda item: item[3])
    return data_base, entries


def _read_safetensors_tensor(
    fp: Any,
    data_base: int,
    src_dtype: torch.dtype,
    shape: tuple[int, ...],
    begin: int,
    end: int,
) -> torch.Tensor:
    """按字节范围顺序读取单个 safetensors 张量（零 mmap / 零巨型 Storage 视图）。"""
    nbytes = end - begin
    if nbytes == 0:
        return torch.empty(shape, dtype=src_dtype)
    buf = bytearray(nbytes)
    mv = memoryview(buf)
    fp.seek(data_base + begin)
    read_total = 0
    while read_total < nbytes:
        n = fp.readinto(mv[read_total:])
        if not n:
            raise EOFError(f"Unexpected EOF reading safetensors tensor slice [{begin}:{end}]")
        read_total += n
    mv.release()
    return torch.frombuffer(buf, dtype=src_dtype).reshape(shape)


def _iter_safetensors_streaming(path: pathlib.Path):
    """流式读取单个 safetensors 文件中的全部 (key, tensor)。"""
    with open(path, "rb") as fp:
        data_base, entries = _parse_safetensors_header(fp)
        for key, src_dtype, shape, begin, end in entries:
            yield key, _read_safetensors_tensor(fp, data_base, src_dtype, shape, begin, end)


def _load_muscriptor_low_vram(
    local_weights: pathlib.Path,
    eff_device: str,
    target_dtype: str | None,
    variant: str,
    tm_cls: Any,
) -> Any | None:
    """直接按目标设备/精度构建 LMModel 并纯顺序流式加载，避免 FP32 双份爆内存或大文件 mmap 闪退。"""
    if getattr(tm_cls, "__module__", "") != "muscriptor.transcription_model":
        return None

    eff_dtype_name = target_dtype if target_dtype in ("bfloat16", "float16", "float32") else "float32"
    try:
        import muscriptor.transcription_model as mtm  # noqa: PLC0415
        from muscriptor.models.lm import LMModel, TorchAutocast  # noqa: PLC0415
        from muscriptor.modules.conditioners import (  # noqa: PLC0415
            ClassConditioner,
            ConditioningProvider,
            MelSpectrogramConditioner,
        )
        from muscriptor.tokenizer.mt3 import MT3Tokenizer  # noqa: PLC0415

        torch_device = torch.device(eff_device)
        torch_dtype = getattr(torch, eff_dtype_name)
        config_json = local_weights.parent / "config.json"
        if config_json.is_file():
            cfg = mtm._resolve_config(local_weights, local_weights)
        else:
            cfg = mtm._CONFIGS.get(variant) or mtm._resolve_config(local_weights, local_weights)

        mel_cond = MelSpectrogramConditioner(
            output_dim=cfg.dim,
            device=torch_device,
            sample_rate=mtm._SAMPLE_RATE,
            n_fft=2048,
            frame_rate=100,
            n_mel_bins=512,
            log_scale=True,
            eps=1e-6,
            normalize_audio=False,
        )
        inst_cond = ClassConditioner(num_classes=1000, output_dim=cfg.dim, device=torch_device)
        ds_cond = ClassConditioner(num_classes=4, output_dim=cfg.dim, device=torch_device)
        condition_provider = ConditioningProvider(
            conditioners={
                "self_wav": mel_cond,
                "instrument_group": inst_cond,
                "dataset_name": ds_cond,
            },
            device=torch_device,
        )
        use_autocast = torch_device.type in ("cuda", "xpu") and torch_dtype != torch.float32
        autocast = TorchAutocast(
            enabled=use_autocast,
            device_type=torch_device.type if use_autocast else "cuda",
            dtype=torch_dtype,
        )
        model = LMModel(
            condition_provider=condition_provider,
            card=cfg.card,
            dim=cfg.dim,
            num_heads=cfg.num_heads,
            hidden_scale=4,
            cfg_coef=1.0,
            autocast=autocast,
            num_layers=cfg.num_layers,
            max_period=10000,
            device=torch_device,
            dtype=torch_dtype,
        )
        model.to(device=torch_device)
        model.out_norm.to(device=torch_device, dtype=torch_dtype)
        model.linear.to(device=torch_device, dtype=torch_dtype)
        model.condition_provider.to(device=torch_device, dtype=torch.float32)
        model.eval()
        tokenizer = MT3Tokenizer(
            instrument_vocabulary="MT3_FULL_PLUS",
            max_shift_steps=1001,
        )
    except (ImportError, AttributeError) as exc:
        log.warning("MuScriptor 低显存流式加载回落标准路径：%s", exc)
        return None

    target_sd = model.state_dict()
    loaded_keys: set[str] = set()
    with open(local_weights, "rb") as fp:
        data_base, entries = _parse_safetensors_header(fp)
        with torch.no_grad():
            for raw_key, src_dtype, ckpt_shape, begin, end in entries:
                mapped_key = _remap_muscriptor_weight_key(raw_key)
                if mapped_key not in target_sd:
                    raise RuntimeError(f"Unexpected MuScriptor weight key: {raw_key} -> {mapped_key}")
                dst = target_sd[mapped_key]
                if ckpt_shape != tuple(dst.shape):
                    raise RuntimeError(
                        f"MuScriptor weight shape mismatch for {mapped_key}: "
                        f"ckpt={ckpt_shape} vs model={tuple(dst.shape)}"
                    )
                tensor = _read_safetensors_tensor(fp, data_base, src_dtype, ckpt_shape, begin, end)
                dst.copy_(tensor.to(device=dst.device, dtype=dst.dtype))
                loaded_keys.add(mapped_key)
                del tensor

    missing = set(target_sd.keys()) - loaded_keys
    if missing:
        raise RuntimeError(f"Missing MuScriptor weights ({len(missing)}): {sorted(missing)[:5]}")
    return tm_cls(model=model, tokenizer=tokenizer, device=torch_device)


_ROFORMER_META: dict[str, tuple[str, str, str]] = {
    "bs_roformer_6s": ("BS-RoFormer 6 轨", "bs_roformer", "separation"),
    "bs_roformer_4s": ("BS-RoFormer 4 轨", "bs_roformer", "separation"),
    "bs_roformer_vocals": ("BS-RoFormer ViperX 2 轨", "bs_roformer", "separation"),
    "bs_roformer_hyperace": ("BS-RoFormer HyperACE v2", "bs_roformer_hyperace", "separation"),
    "bs_roformer_resurrection": ("BS-RoFormer Resurrection", "bs_roformer", "separation"),
    "bs_roformer_revive2": ("BS-RoFormer Revive 2", "bs_roformer", "separation"),
    "dereverb_mel_band_roformer": ("Mel-Band RoFormer 去混响", "mel_band_roformer", "preprocess"),
}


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
            if info is not None and is_gpu_device(info.device):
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
        if is_gpu_device(device):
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
        if is_gpu_device(device):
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
        """加载 BS-RoFormer / HyperACE / Mel-Band RoFormer 并保持单模型 GPU 驻留。"""
        _apply_torch_cpu_headroom()
        key = "bs_roformer_6s" if model_key == "demucs_6s" else model_key
        if key not in _ROFORMER_META:
            raise ModelLoadError(f"不支持的 RoFormer 模型：{model_key}")
        display, expected_arch, model_kind = _ROFORMER_META[key]
        eff_device, _note = resolve_device(device or "auto")
        cached = self._reuse_if_loaded(key, eff_device)
        if cached is not None:
            return cached
        if is_gpu_device(eff_device):
            self._evict_gpu_models(key)

        if progress:
            progress(0.05, f"检查 {display} 权重与 YAML 配置")
        if find_model_weight(key) is None:
            raise ModelLoadError(f"{display} 权重或 YAML 配置缺失或不完整，请先在模型中心下载")

        ckpt_path, yaml_path = roformer_weight_and_config(key)
        try:
            from .roformer import load_roformer_bundle  # noqa: PLC0415

            if progress:
                progress(0.25, f"加载 {display} 模型权重")
            bundle = load_roformer_bundle(
                ckpt_path, yaml_path, device=eff_device, arch=expected_arch
            )
        except ModelLoadError:
            gc.collect()
            empty_cache()
            raise
        except Exception as exc:  # noqa: BLE001
            gc.collect()
            empty_cache()
            raise ModelLoadError(f"{display} 加载失败：{exc}") from exc

        with self._lock:
            self._models[key] = bundle
            self._info[key] = ModelInfo(
                key=key,
                name=display,
                kind=model_kind,
                device=eff_device,
                loaded=True,
                detail=f"arch={bundle.arch} · sources={','.join(bundle.instruments)} · sr={bundle.sample_rate}",
                extra={
                    "arch": bundle.arch,
                    "sources": list(bundle.instruments),
                    "samplerate": bundle.sample_rate,
                },
            )
        log.info("%s (%s) 已加载到 %s", display, bundle.arch, eff_device)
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
        if is_gpu_device(eff_device):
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
        variant: str = "medium",
    ) -> Any:
        """加载 MuScriptor Medium / Large（统一定向模型目录 + CUDA BF16 省显存 + 单模型驻留）。"""
        _apply_torch_cpu_headroom()
        eff_variant = "large" if str(variant).lower() == "large" else "medium"
        key = "muscriptor_large" if eff_variant == "large" else "muscriptor_medium"
        title = "MuScriptor Large (1.4B)" if eff_variant == "large" else "MuScriptor Medium"
        size_hint = "约 5.1 GB" if eff_variant == "large" else "约 1.2 GB"

        eff_device, _note = resolve_device(device or "auto")
        cached = self._reuse_if_loaded(key, eff_device)
        if cached is not None:
            return cached
        if is_gpu_device(eff_device):
            self._evict_gpu_models(key)

        if progress:
            progress(0.08, f"检查 {title} 模型权重与环境")
        token = load_hf_token()
        cache_dir = muscriptor_large_model_dir() if eff_variant == "large" else muscriptor_model_dir()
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
                    f"{title} 尚未配置 HF 密钥并下载模型，请先前往「模型中心」完成 4 步配置密钥并下载（{size_hint}）。"
                )
            raise ModelLoadError(
                f"{title} 模型权重尚未下载或文件不完整，请先前往「模型中心」点击下载（{size_hint}）。"
            )

        try:
            from muscriptor import TranscriptionModel  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError(
                f"{title} 模型权重已就绪，但缺少 muscriptor 运行包（{exc}）。请前往「模型中心 → MuScriptor」点击「补装运行组件」。"
            ) from exc

        target_dtype: str | None = None
        if is_gpu_device(eff_device):
            target_dtype = "bfloat16" if gpu_bf16_supported(eff_device) else (
                "float16" if eff_device.startswith("cuda") else "float32"
            )

        try:
            if progress:
                progress(0.3, f"加载 {title}（{size_hint} · {target_dtype or 'float32'}）")
            model = _load_muscriptor_low_vram(
                local_weights,
                eff_device,
                target_dtype,
                eff_variant,
                TranscriptionModel,
            )
            if model is None:
                if target_dtype is not None:
                    try:
                        model = TranscriptionModel.load_model(local_weights, device=eff_device, dtype=target_dtype)
                    except TypeError:
                        model = TranscriptionModel.load_model(local_weights, device=eff_device)
                else:
                    try:
                        model = TranscriptionModel.load_model(local_weights, device=eff_device)
                    except TypeError:
                        model = TranscriptionModel.load_model(local_weights)
        except Exception as exc:  # noqa: BLE001
            gc.collect()
            empty_cache()
            raise ModelLoadError(f"{title} 加载失败：{mask_secret(str(exc))}") from exc

        with self._lock:
            self._models[key] = model
            self._info[key] = ModelInfo(
                key=key,
                name=title,
                kind="transcription",
                device=eff_device,
                loaded=True,
                detail=f"CC BY-NC 4.0 · {target_dtype or 'float32'} · cache={cache_dir}",
                extra={"cache_dir": str(cache_dir), "variant": eff_variant, "dtype": target_dtype or "float32"},
            )
        log.info("%s 已加载到 %s (%s)", title, eff_device, target_dtype or "float32")
        return model

    def load_beat_this(
        self,
        device: str | None = None,
        progress: _PROGRESS | None = None,
    ) -> Any:
        """加载 Beat This 节拍追踪模型（单模型 GPU 驻留；优先本地模型目录与 torch hub 缓存）。"""
        _apply_torch_cpu_headroom()
        key = "beat_this"
        eff_device, _note = resolve_device(device or "auto")
        cached = self._reuse_if_loaded(key, eff_device)
        if cached is not None:
            return cached
        if is_gpu_device(eff_device):
            self._evict_gpu_models(key)

        if progress:
            progress(0.1, "检查 Beat This 节拍模型权重")

        ckpt = pathlib.Path(beat_this_weight_path())
        if not ckpt.is_file():
            hub_ckpt = pathlib.Path(torch.hub.get_dir()) / "checkpoints" / "beat_this-final0.ckpt"
            if hub_ckpt.is_file():
                ckpt = hub_ckpt
            else:
                raise ModelLoadError("Beat This 本地权重尚未下载（可在模型中心下载，或自动回退 librosa 节拍分析）")

        try:
            from beat_this.inference import Audio2Beats  # noqa: PLC0415

            if progress:
                progress(0.35, "加载 Beat This 节拍网络")
            model = Audio2Beats(
                checkpoint_path=str(ckpt),
                device=eff_device,
                float16=eff_device.startswith("cuda"),
                dbn=False,
            )
        except Exception as exc:  # noqa: BLE001
            gc.collect()
            empty_cache()
            raise ModelLoadError(f"Beat This 加载失败：{exc}") from exc

        with self._lock:
            self._models[key] = model
            self._info[key] = ModelInfo(
                key=key,
                name="Beat This",
                kind="beat",
                device=eff_device,
                loaded=True,
                detail=f"{ckpt.name} · 50fps Beat+Downbeat",
                extra={"checkpoint": str(ckpt)},
            )
        log.info("Beat This 已加载到 %s", eff_device)
        return model

    def load_btc_chord(
        self,
        device: str | None = None,
        progress: _PROGRESS | None = None,
    ) -> Any:
        """加载 BTC-ISMIR19 170 类神经网络和弦识别模型。"""
        _apply_torch_cpu_headroom()
        key = "btc_chord"
        eff_device, _ = resolve_device(device or "auto")
        cached = self._reuse_if_loaded(key, eff_device)
        if cached is not None:
            return cached
        if is_gpu_device(eff_device):
            self._evict_gpu_models(key)

        if progress:
            progress(0.1, "检查 BTC 170 类和弦模型权重")
        if find_model_weight(key) is None:
            raise ModelLoadError("BTC 和弦识别权重缺失或不完整，请先在模型中心下载")
        weight = pathlib.Path(btc_chord_weight_path())
        try:
            from .chord_btc import load_btc_chord_model  # noqa: PLC0415

            bundle = load_btc_chord_model(weight, device=eff_device)
        except ModelLoadError:
            gc.collect()
            empty_cache()
            raise
        except Exception as exc:  # noqa: BLE001
            gc.collect()
            empty_cache()
            raise ModelLoadError(f"BTC 和弦模型加载失败：{exc}") from exc

        with self._lock:
            self._models[key] = bundle
            self._info[key] = ModelInfo(
                key=key,
                name="BTC 和弦识别 (170类)",
                kind="chord",
                device=eff_device,
                loaded=True,
                detail=f"{weight.name} · 170-chord vocab",
                extra={"checkpoint": str(weight)},
            )
        log.info("BTC 和弦模型已加载到 %s", eff_device)
        return bundle

    def load_rmvpe(
        self,
        device: str | None = None,
        progress: _PROGRESS | None = None,
    ) -> Any:
        """加载 RMVPE 人声主旋律专精模型。"""
        _apply_torch_cpu_headroom()
        key = "vocal_rmvpe"
        eff_device, _ = resolve_device(device or "auto")
        cached = self._reuse_if_loaded(key, eff_device)
        if cached is not None:
            return cached
        if is_gpu_device(eff_device):
            self._evict_gpu_models(key)

        if progress:
            progress(0.1, "检查 RMVPE 人声 F0 模型权重")
        if find_model_weight(key) is None:
            raise ModelLoadError("RMVPE 人声主旋律权重缺失或不完整，请先在模型中心下载")
        weight = pathlib.Path(rmvpe_weight_path())
        try:
            from .piano_engines.vocal_rmvpe import load_rmvpe_model  # noqa: PLC0415

            bundle = load_rmvpe_model(weight, device=eff_device)
        except ModelLoadError:
            gc.collect()
            empty_cache()
            raise
        except Exception as exc:  # noqa: BLE001
            gc.collect()
            empty_cache()
            raise ModelLoadError(f"RMVPE 加载失败：{exc}") from exc

        with self._lock:
            self._models[key] = bundle
            self._info[key] = ModelInfo(
                key=key,
                name="RMVPE 人声主旋律",
                kind="transcription",
                device=eff_device,
                loaded=True,
                detail=f"{weight.name} · 16000Hz E2E DeepUnet",
                extra={"checkpoint": str(weight)},
            )
        log.info("RMVPE 已加载到 %s", eff_device)
        return bundle

    def load_adtof(
        self,
        device: str | None = None,
        progress: _PROGRESS | None = None,
    ) -> Any:
        """加载 ADTOF Frame-RNN 鼓组专精模型。"""
        _apply_torch_cpu_headroom()
        key = "drum_adtof"
        eff_device, _ = resolve_device(device or "auto")
        cached = self._reuse_if_loaded(key, eff_device)
        if cached is not None:
            return cached
        if is_gpu_device(eff_device):
            self._evict_gpu_models(key)

        if progress:
            progress(0.1, "检查 ADTOF 鼓组模型权重")
        if find_model_weight(key) is None:
            raise ModelLoadError("ADTOF 鼓组权重缺失或不完整，请先在模型中心下载")
        weight = pathlib.Path(adtof_weight_path())
        try:
            from .piano_engines.drum_adtof import load_adtof_model  # noqa: PLC0415

            bundle = load_adtof_model(weight, device=eff_device)
        except ModelLoadError:
            gc.collect()
            empty_cache()
            raise
        except Exception as exc:  # noqa: BLE001
            gc.collect()
            empty_cache()
            raise ModelLoadError(f"ADTOF 加载失败：{exc}") from exc

        with self._lock:
            self._models[key] = bundle
            self._info[key] = ModelInfo(
                key=key,
                name="ADTOF 鼓组专精",
                kind="transcription",
                device=eff_device,
                loaded=True,
                detail=f"{weight.name} · 5-class GM Drums",
                extra={"checkpoint": str(weight)},
            )
        log.info("ADTOF 已加载到 %s", eff_device)
        return bundle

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
        if is_gpu_device(target_device):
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
        if is_gpu_device(prev_device) and not is_gpu_device(target_device):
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
