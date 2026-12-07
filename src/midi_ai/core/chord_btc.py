"""BTC-ISMIR19 170 类大词表神经网络和弦识别（纯 PyTorch + librosa 内嵌实现，MIT）。

参考上游开源实现（jayg996/BTC-ISMIR19 & puar-playground/btc-chord，MIT）：
- 支持 ``btc_model_large_voca.pt``（170 类和弦：三和弦 / 七和弦 / 挂留 / 增减 / 半减等）；
- 体积约 12 MB、显存 < 0.2 GB，CPU 即可秒级完成整曲识别；
- 不可用或未下载时由上层自动回退至模板匹配。
"""

from __future__ import annotations

import math
import pathlib
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..exceptions import ModelLoadError
from ..logging_setup import get_logger
from .audio import decode_float
from .midi_project import ChordEvent

log = get_logger("chord_btc")

_MODEL_CFG = dict(
    feature_size=144,
    timestep=108,
    input_dropout=0.2,
    layer_dropout=0.2,
    attention_dropout=0.2,
    relu_dropout=0.2,
    num_layers=8,
    num_heads=4,
    hidden_size=128,
    total_key_depth=128,
    total_value_depth=128,
    filter_size=128,
    loss="ce",
    probs_out=False,
)

_FEATURE_CFG = dict(
    song_hz=22050,
    inst_len=10.0,
    n_bins=144,
    bins_per_octave=24,
    hop_length=2048,
)
_TIMESTEP = 108

_ROOT_LIST = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_QUALITY_LIST = [
    "min", "maj", "dim", "aug", "min6", "maj6", "min7",
    "minmaj7", "maj7", "7", "dim7", "hdim7", "sus2", "sus4",
]
_FRIENDLY_QUALITY_MAP = {
    "": "",
    "maj": "",
    "min": "m",
    "dim": "dim",
    "aug": "aug",
    "min6": "m6",
    "maj6": "6",
    "min7": "m7",
    "minmaj7": "m(maj7)",
    "maj7": "maj7",
    "7": "7",
    "dim7": "dim7",
    "hdim7": "m7b5",
    "sus2": "sus2",
    "sus4": "sus4",
}


def build_idx_to_chord_170() -> dict[int, str]:
    """构建 BTC 170 类大词表索引映射（168 组 root×quality + ``X`` + ``N``）。"""
    mapping: dict[int, str] = {169: "N", 168: "X"}
    for i in range(168):
        root = _ROOT_LIST[i // 14]
        quality = _QUALITY_LIST[i % 14]
        mapping[i] = root if (i % 14) == 1 else f"{root}:{quality}"
    return mapping


def format_btc_chord_symbol(harte: str) -> tuple[str, str, str] | None:
    """将 BTC 输出的 Harte 记号转为友好和弦符号，返回 ``(symbol, root, quality)``；休止/未知返回 ``None``。"""
    raw = str(harte or "").strip()
    if not raw or raw in ("N", "X"):
        return None
    if ":" in raw:
        root, qual_raw = raw.split(":", 1)
    else:
        root, qual_raw = raw, "maj"
    root = root.strip()
    qual_raw = qual_raw.strip()
    friendly_qual = _FRIENDLY_QUALITY_MAP.get(qual_raw, qual_raw)
    symbol = f"{root}{friendly_qual}"
    return symbol, root, friendly_qual


def _gen_bias_mask(max_length: int) -> torch.Tensor:
    np_mask = np.triu(np.full([max_length, max_length], -np.inf, dtype=np.float32), 1)
    return torch.from_numpy(np_mask).unsqueeze(0).unsqueeze(1)


def _gen_timing_signal(
    length: int,
    channels: int,
    min_timescale: float = 1.0,
    max_timescale: float = 1.0e4,
) -> torch.Tensor:
    position = np.arange(length)
    num_timescales = channels // 2
    log_timescale_increment = math.log(float(max_timescale) / float(min_timescale)) / max(
        1.0, float(num_timescales) - 1.0
    )
    inv_timescales = min_timescale * np.exp(
        np.arange(num_timescales).astype(float) * -log_timescale_increment
    )
    scaled_time = np.expand_dims(position, 1) * np.expand_dims(inv_timescales, 0)
    signal = np.concatenate([np.sin(scaled_time), np.cos(scaled_time)], axis=1)
    signal = np.pad(signal, [[0, 0], [0, channels % 2]], "constant", constant_values=[0.0, 0.0])
    signal = signal.reshape([1, length, channels]).astype(np.float32)
    return torch.from_numpy(signal)


class LayerNorm(nn.Module):
    def __init__(self, features: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(features))
        self.beta = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta


class OutputLayer(nn.Module):
    def __init__(self, hidden_size: int, output_size: int, probs_out: bool = False) -> None:
        super().__init__()
        self.output_size = output_size
        self.output_projection = nn.Linear(hidden_size, output_size)
        self.probs_out = probs_out
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=int(hidden_size / 2),
            batch_first=True,
            bidirectional=True,
        )
        self.hidden_size = hidden_size


class SoftmaxOutputLayer(OutputLayer):
    def forward(self, hidden: torch.Tensor) -> Any:
        logits = self.output_projection(hidden)
        probs = F.softmax(logits, -1)
        _topk, indices = torch.topk(probs, 2)
        predictions = indices[:, :, 0]
        second = indices[:, :, 1]
        if self.probs_out:
            return logits
        return predictions, second


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        input_depth: int,
        total_key_depth: int,
        total_value_depth: int,
        output_depth: int,
        num_heads: int,
        bias_mask: torch.Tensor | None = None,
        dropout: float = 0.0,
        attention_map: bool = False,
    ) -> None:
        super().__init__()
        self.attention_map = attention_map
        self.num_heads = num_heads
        self.query_scale = (total_key_depth // num_heads) ** -0.5
        self.bias_mask = bias_mask

        self.query_linear = nn.Linear(input_depth, total_key_depth, bias=False)
        self.key_linear = nn.Linear(input_depth, total_key_depth, bias=False)
        self.value_linear = nn.Linear(input_depth, total_value_depth, bias=False)
        self.output_linear = nn.Linear(total_value_depth, output_depth, bias=False)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, seq, _d = x.shape
        return x.view(b, seq, self.num_heads, x.shape[2] // self.num_heads).permute(0, 2, 1, 3)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, _h, seq, d = x.shape
        return x.permute(0, 2, 1, 3).contiguous().view(b, seq, d * self.num_heads)

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> Any:
        queries = self._split_heads(self.query_linear(queries))
        keys = self._split_heads(self.key_linear(keys))
        values = self._split_heads(self.value_linear(values))
        queries = queries * self.query_scale
        logits = torch.matmul(queries, keys.permute(0, 1, 3, 2))
        if self.bias_mask is not None:
            logits = logits + self.bias_mask[:, :, : logits.shape[-2], : logits.shape[-1]].to(
                device=logits.device, dtype=logits.dtype
            )
        weights = F.softmax(logits, dim=-1)
        weights = self.dropout(weights)
        contexts = self._merge_heads(torch.matmul(weights, values))
        outputs = self.output_linear(contexts)
        if self.attention_map:
            return outputs, weights
        return outputs


class Conv(nn.Module):
    def __init__(self, input_size: int, output_size: int, kernel_size: int, pad_type: str) -> None:
        super().__init__()
        padding = (
            (kernel_size - 1, 0)
            if pad_type == "left"
            else (kernel_size // 2, (kernel_size - 1) // 2)
        )
        self.pad = nn.ConstantPad1d(padding, 0)
        self.conv = nn.Conv1d(input_size, output_size, kernel_size=kernel_size, padding=0)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.pad(inputs.permute(0, 2, 1))
        return self.conv(x).permute(0, 2, 1)


class PositionwiseFeedForward(nn.Module):
    def __init__(
        self,
        input_depth: int,
        filter_size: int,
        output_depth: int,
        layer_config: str = "ll",
        padding: str = "left",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        sizes = (
            [(input_depth, filter_size)]
            + [(filter_size, filter_size)] * (len(layer_config) - 2)
            + [(filter_size, output_depth)]
        )
        for lc, s in zip(list(layer_config), sizes):
            if lc == "l":
                layers.append(nn.Linear(*s))
            elif lc == "c":
                layers.append(Conv(*s, kernel_size=3, pad_type=padding))
            else:
                raise ValueError(f"Unknown layer type {lc}")
        self.layers = nn.ModuleList(layers)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs
        for layer in self.layers:
            x = self.dropout(self.relu(layer(x)))
        return x


class self_attention_block(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        total_key_depth: int,
        total_value_depth: int,
        filter_size: int,
        num_heads: int,
        bias_mask: torch.Tensor | None = None,
        layer_dropout: float = 0.0,
        attention_dropout: float = 0.0,
        relu_dropout: float = 0.0,
        attention_map: bool = False,
    ) -> None:
        super().__init__()
        self.attention_map = attention_map
        self.multi_head_attention = MultiHeadAttention(
            hidden_size,
            total_key_depth,
            total_value_depth,
            hidden_size,
            num_heads,
            bias_mask,
            attention_dropout,
            attention_map,
        )
        self.positionwise_convolution = PositionwiseFeedForward(
            hidden_size, filter_size, hidden_size, layer_config="cc", padding="both", dropout=relu_dropout
        )
        self.dropout = nn.Dropout(layer_dropout)
        self.layer_norm_mha = LayerNorm(hidden_size)
        self.layer_norm_ffn = LayerNorm(hidden_size)

    def forward(self, inputs: torch.Tensor) -> Any:
        x_norm = self.layer_norm_mha(inputs)
        if self.attention_map:
            y, weights = self.multi_head_attention(x_norm, x_norm, x_norm)
        else:
            y = self.multi_head_attention(x_norm, x_norm, x_norm)
            weights = None
        x = self.dropout(inputs + y)
        y = self.dropout(x + self.positionwise_convolution(self.layer_norm_ffn(x)))
        if self.attention_map:
            return y, weights
        return y


class bi_directional_self_attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        total_key_depth: int,
        total_value_depth: int,
        filter_size: int,
        num_heads: int,
        max_length: int,
        layer_dropout: float = 0.0,
        attention_dropout: float = 0.0,
        relu_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.attn_block = self_attention_block(
            hidden_size,
            total_key_depth or hidden_size,
            total_value_depth or hidden_size,
            filter_size,
            num_heads,
            _gen_bias_mask(max_length),
            layer_dropout,
            attention_dropout,
            relu_dropout,
            True,
        )
        self.backward_attn_block = self_attention_block(
            hidden_size,
            total_key_depth or hidden_size,
            total_value_depth or hidden_size,
            filter_size,
            num_heads,
            torch.transpose(_gen_bias_mask(max_length), dim0=2, dim1=3),
            layer_dropout,
            attention_dropout,
            relu_dropout,
            True,
        )
        self.linear = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, inputs: tuple[torch.Tensor, list[Any]]) -> tuple[torch.Tensor, list[Any]]:
        x, w_list = inputs
        enc_out, weights = self.attn_block(x)
        rev_out, rev_weights = self.backward_attn_block(x)
        y = self.linear(torch.cat((enc_out, rev_out), dim=2))
        w_list.append(weights)
        w_list.append(rev_weights)
        return y, w_list


class bi_directional_self_attention_layers(nn.Module):
    def __init__(
        self,
        embedding_size: int,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        total_key_depth: int,
        total_value_depth: int,
        filter_size: int,
        max_length: int = 100,
        input_dropout: float = 0.0,
        layer_dropout: float = 0.0,
        attention_dropout: float = 0.0,
        relu_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.timing_signal = _gen_timing_signal(max_length, hidden_size)
        self.embedding_proj = nn.Linear(embedding_size, hidden_size, bias=False)
        self.self_attn_layers = nn.Sequential(
            *[
                bi_directional_self_attention(
                    hidden_size,
                    total_key_depth or hidden_size,
                    total_value_depth or hidden_size,
                    filter_size,
                    num_heads,
                    max_length,
                    layer_dropout,
                    attention_dropout,
                    relu_dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.layer_norm = LayerNorm(hidden_size)
        self.input_dropout = nn.Dropout(input_dropout)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, list[Any]]:
        x = self.embedding_proj(self.input_dropout(inputs))
        x = x + self.timing_signal[:, : inputs.shape[1], :].to(device=x.device, dtype=x.dtype)
        y, w_list = self.self_attn_layers((x, []))
        return self.layer_norm(y), w_list


class BTC_model(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.timestep = int(config["timestep"])
        self.probs_out = bool(config["probs_out"])
        self.self_attn_layers = bi_directional_self_attention_layers(
            config["feature_size"],
            config["hidden_size"],
            config["num_layers"],
            config["num_heads"],
            config["total_key_depth"],
            config["total_value_depth"],
            config["filter_size"],
            config["timestep"],
            config["input_dropout"],
            config["layer_dropout"],
            config["attention_dropout"],
            config["relu_dropout"],
        )
        self.output_layer = SoftmaxOutputLayer(
            hidden_size=config["hidden_size"],
            output_size=config["num_chords"],
            probs_out=self.probs_out,
        )

    @torch.inference_mode()
    def predict_frames(self, x: torch.Tensor) -> torch.Tensor:
        self_attn_output, _ = self.self_attn_layers(x)
        pred, _ = self.output_layer(self_attn_output)
        return pred


class BtcChordBundle:
    """已加载的 BTC-ISMIR19 模型及其标准化统计量。"""

    def __init__(
        self,
        model: BTC_model,
        mean: Any,
        std: Any,
        idx_to_chord: dict[int, str],
        device: str,
    ) -> None:
        self.model = model
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.idx_to_chord = idx_to_chord
        self.device = device


def load_btc_chord_model(weight_path: str | pathlib.Path, device: str = "cpu") -> BtcChordBundle:
    """加载 ``btc_model_large_voca.pt``（170 类）或测试权重文件。"""
    p = pathlib.Path(weight_path)
    if not p.is_file():
        raise ModelLoadError(f"BTC 和弦模型权重不存在：{p}")
    try:
        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        mean = ckpt.get("mean", 0.0) if isinstance(ckpt, dict) else 0.0
        std = ckpt.get("std", 1.0) if isinstance(ckpt, dict) else 1.0
        model_cfg = dict(_MODEL_CFG, num_chords=170)
        model = BTC_model(model_cfg)
        model.load_state_dict(sd, strict=True)
        model.to(device)
        model.eval()
        return BtcChordBundle(
            model=model,
            mean=mean,
            std=std,
            idx_to_chord=build_idx_to_chord_170(),
            device=device,
        )
    except Exception as exc:  # noqa: BLE001
        raise ModelLoadError(f"BTC 和弦模型加载失败：{exc}") from exc


def extract_btc_cqt_features(wav_22k_mono: np.ndarray) -> np.ndarray:
    """按 BTC 官方 10 秒分段窗口计算 log-CQT 特征矩阵 ``(144, T)``。"""
    import librosa  # noqa: PLC0415

    wav = np.asarray(wav_22k_mono, dtype=np.float32).reshape(-1)
    sr = _FEATURE_CFG["song_hz"]
    win = int(sr * _FEATURE_CFG["inst_len"])
    n_bins = _FEATURE_CFG["n_bins"]
    bins_per_oct = _FEATURE_CFG["bins_per_octave"]
    hop = _FEATURE_CFG["hop_length"]

    def _cqt(y: np.ndarray) -> np.ndarray:
        return librosa.cqt(y, sr=sr, n_bins=n_bins, bins_per_octave=bins_per_oct, hop_length=hop)

    feat: np.ndarray | None = None
    cur = 0
    while len(wav) > cur + win:
        tmp = _cqt(wav[cur : cur + win])
        feat = tmp if feat is None else np.concatenate((feat, tmp), axis=1)
        cur += win
    tail = wav[cur:]
    if tail.size > 0 or feat is None:
        if tail.size < 64:
            tail = np.pad(tail, (0, 64 - tail.size))
        tmp = _cqt(tail)
        feat = tmp if feat is None else np.concatenate((feat, tmp), axis=1)
    return np.log(np.abs(feat) + 1e-6).astype(np.float32, copy=False)


def detect_chords_btc(
    audio_path: str | pathlib.Path,
    *,
    model_manager: Any = None,
    device: str = "auto",
) -> list[ChordEvent]:
    """使用 BTC-ISMIR19 170 类神经网络识别音频和弦进行（自动忽略休止/碎片段并合并连续相同和弦）。"""
    from .gpu import resolve_device  # noqa: PLC0415
    from .model_manager import default_model_manager  # noqa: PLC0415

    mm = model_manager or default_model_manager()
    eff_device, _ = resolve_device(device or "auto")
    bundle: BtcChordBundle = mm.load_btc_chord(device=eff_device)

    wav, _sr = decode_float(pathlib.Path(audio_path), sample_rate=_FEATURE_CFG["song_hz"], channels=1)
    mono = wav[0] if wav.ndim > 1 else wav
    if mono.size == 0:
        return []

    feat = extract_btc_cqt_features(mono).T  # (T, 144)
    std_safe = np.where(np.abs(bundle.std) < 1e-6, 1.0, bundle.std)
    feat = ((feat - bundle.mean) / std_safe).astype(np.float32, copy=False)

    n = _TIMESTEP
    time_unit = float(_FEATURE_CFG["inst_len"]) / float(n)
    rem = feat.shape[0] % n
    num_pad = (n - rem) if rem != 0 else 0
    valid_frames = feat.shape[0]
    if num_pad > 0:
        feat = np.pad(feat, ((0, num_pad), (0, 0)), mode="constant", constant_values=0.0)
    num_instance = feat.shape[0] // n
    if num_instance == 0:
        return []

    x = torch.from_numpy(feat).to(device=bundle.device, dtype=torch.float32)
    chunks = x.view(num_instance, n, _MODEL_CFG["feature_size"])
    preds = bundle.model.predict_frames(chunks).detach().cpu().numpy().reshape(-1)[:valid_frames]

    raw_events: list[ChordEvent] = []
    if preds.size == 0:
        return raw_events

    prev_idx = int(preds[0])
    seg_start = 0.0
    for i in range(1, preds.size):
        cur_idx = int(preds[i])
        if cur_idx != prev_idx:
            seg_end = i * time_unit
            parsed = format_btc_chord_symbol(bundle.idx_to_chord.get(prev_idx, "N"))
            if parsed is not None and (seg_end - seg_start) >= 0.18:
                sym, root, qual = parsed
                raw_events.append(
                    ChordEvent(start=round(seg_start, 4), end=round(seg_end, 4), symbol=sym, root=root, quality=qual)
                )
            seg_start = seg_end
            prev_idx = cur_idx

    last_end = preds.size * time_unit
    parsed = format_btc_chord_symbol(bundle.idx_to_chord.get(prev_idx, "N"))
    if parsed is not None and (last_end - seg_start) >= 0.18:
        sym, root, qual = parsed
        raw_events.append(
            ChordEvent(start=round(seg_start, 4), end=round(last_end, 4), symbol=sym, root=root, quality=qual)
        )

    merged: list[ChordEvent] = []
    for ch in raw_events:
        if merged and merged[-1].symbol == ch.symbol and (ch.start - merged[-1].end) <= 0.22:
            merged[-1] = ChordEvent(
                start=merged[-1].start,
                end=max(merged[-1].end, ch.end),
                symbol=ch.symbol,
                root=ch.root,
                quality=ch.quality,
            )
        else:
            merged.append(ch)
    return merged
