"""Aria-AMT Seq2Seq 推理网络定义（适配自 EleutherAI/aria-amt，Apache-2.0）。

网络结构、层名与权重张量形状与官方 ``piano-medium-double-1.0.safetensors``
100% 严格一致，同时移除了上游硬编码的 ``.cuda()``，原生支持 CUDA 与 CPU。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class ModelConfig:
    n_mels: int
    n_audio_ctx: int
    n_audio_state: int
    n_audio_head: int
    n_audio_layer: int
    n_text_ctx: int
    n_text_state: int
    n_text_head: int
    n_text_layer: int
    n_vocab: int = 3419


#: 与 EleutherAI/aria-amt ``config/models/medium-double.json`` 完全一致
DEFAULT_MEDIUM_DOUBLE_CONFIG = ModelConfig(
    n_mels=512,
    n_audio_ctx=1500,
    n_audio_state=768,
    n_audio_head=12,
    n_audio_layer=6,
    n_text_ctx=4096,
    n_text_state=768,
    n_text_head=12,
    n_text_layer=6,
    n_vocab=3419,
)


def strip_compiled_prefix(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """去除 ``torch.compile`` 保存权重时附加的 ``_orig_mod.`` 前缀。"""
    cleaned: dict[str, Tensor] = {}
    for key, val in state_dict.items():
        if key.startswith("_orig_mod."):
            cleaned[key[len("_orig_mod.") :]] = val
        else:
            cleaned[key] = val
    return cleaned


class KVCache(nn.Module):
    def __init__(
        self,
        max_batch_size: int,
        max_seq_length: int,
        n_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.dtype = dtype
        self.cache_shape = (max_batch_size, n_heads, max_seq_length, head_dim)
        self.register_buffer(
            "k_cache",
            torch.zeros(self.cache_shape, dtype=dtype, device=device),
            persistent=False,
        )
        self.register_buffer(
            "v_cache",
            torch.zeros(self.cache_shape, dtype=dtype, device=device),
            persistent=False,
        )

    def update(self, input_pos: Tensor, k_val: Tensor, v_val: Tensor) -> tuple[Tensor, Tensor]:
        if input_pos.numel() > 0:
            self.k_cache[:, :, input_pos] = k_val.to(self.k_cache.dtype)
            self.v_cache[:, :, input_pos] = v_val.to(self.v_cache.dtype)
        return self.k_cache, self.v_cache


def sinusoids(length: int, channels: int, max_timescale: float = 10000.0) -> Tensor:
    if channels % 2 != 0:
        raise ValueError(f"sinusoids 通道数必须为偶数，收到 {channels}")
    log_timescale_increment = math.log(max_timescale) / (channels // 2 - 1)
    inv_timescales = torch.exp(
        -log_timescale_increment * torch.arange(channels // 2)
    )
    scaled_time = torch.arange(length).view(-1, 1) * inv_timescales.view(1, -1)
    return torch.cat([scaled_time.sin(), scaled_time.cos()], dim=1)


class EncoderAttention(nn.Module):
    def __init__(self, n_state: int, n_head: int) -> None:
        super().__init__()
        if n_state % n_head != 0:
            raise ValueError("n_head 必须整除 n_state")
        self.n_head = n_head
        self.d_head = n_state // n_head
        self.query = nn.Linear(n_state, n_state, bias=False)
        self.key = nn.Linear(n_state, n_state, bias=False)
        self.value = nn.Linear(n_state, n_state, bias=False)
        self.out = nn.Linear(n_state, n_state, bias=False)

    def forward(self, xa: Tensor) -> Tensor:
        q = self.query(xa)
        k = self.key(xa)
        v = self.value(xa)
        batch_size, seq_len, _ = q.shape
        q = q.view(batch_size, seq_len, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_head, self.d_head).transpose(1, 2)
        wv = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        wv = wv.transpose(1, 2).reshape(batch_size, seq_len, self.n_head * self.d_head)
        return self.out(wv)


class CrossAttention(nn.Module):
    def __init__(self, n_state: int, n_head: int) -> None:
        super().__init__()
        if n_state % n_head != 0:
            raise ValueError("n_head 必须整除 n_state")
        self.n_head = n_head
        self.d_head = n_state // n_head
        self.query = nn.Linear(n_state, n_state, bias=False)
        self.key = nn.Linear(n_state, n_state, bias=False)
        self.value = nn.Linear(n_state, n_state, bias=False)
        self.out = nn.Linear(n_state, n_state, bias=False)
        self.kv_cache: KVCache | None = None

    def get_kv(self, xa: Tensor, xa_input_pos: Tensor) -> tuple[Tensor, Tensor]:
        if self.kv_cache is None:
            raise RuntimeError("CrossAttention kv_cache 尚未初始化")
        if xa_input_pos.numel() > 0:
            k = self.key(xa[:, xa_input_pos])
            v = self.value(xa[:, xa_input_pos])
            batch_size, src_len, _ = k.shape
            k = k.view(batch_size, src_len, self.n_head, self.d_head).transpose(1, 2)
            v = v.view(batch_size, src_len, self.n_head, self.d_head).transpose(1, 2)
            return self.kv_cache.update(xa_input_pos, k, v)
        return self.kv_cache.k_cache, self.kv_cache.v_cache

    def forward(self, x: Tensor, xa: Tensor, xa_input_pos: Tensor) -> Tensor:
        q = self.query(x)
        batch_size, tgt_len, _ = q.shape
        q = q.view(batch_size, tgt_len, self.n_head, self.d_head).transpose(1, 2)
        k, v = self.get_kv(xa, xa_input_pos)
        if q.dtype != k.dtype:
            q = q.to(k.dtype)
        wv = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        wv = wv.transpose(1, 2).reshape(batch_size, tgt_len, self.n_head * self.d_head)
        return self.out(wv.to(self.out.weight.dtype))


class CausalSelfAttention(nn.Module):
    def __init__(self, n_state: int, n_head: int) -> None:
        super().__init__()
        if n_state % n_head != 0:
            raise ValueError("n_head 必须整除 n_state")
        self.n_state = n_state
        self.n_head = n_head
        self.d_head = n_state // n_head
        self.out = nn.Linear(n_state, n_state, bias=False)
        self.kv_cache: KVCache | None = None
        self.combined_qkv = nn.Linear(n_state, 3 * n_state, bias=False)
        self._register_load_state_dict_pre_hook(self.combined_qkv_hook)

    def combined_qkv_hook(self, state_dict, prefix, *args) -> None:
        q_key = prefix + "query.weight"
        if q_key in state_dict:
            wq = state_dict.pop(q_key)
            wk = state_dict.pop(prefix + "key.weight")
            wv = state_dict.pop(prefix + "value.weight")
            state_dict[prefix + "combined_qkv.weight"] = torch.cat([wq, wk, wv], dim=0)

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
        input_pos: Tensor | None = None,
    ) -> Tensor:
        if self.kv_cache is None or input_pos is None:
            raise RuntimeError("CausalSelfAttention kv_cache 尚未初始化")
        q, k, v = self.combined_qkv(x).split(
            [self.n_state, self.n_state, self.n_state], dim=-1
        )
        batch_size, tgt_len, _ = q.shape
        q = q.view(batch_size, tgt_len, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(batch_size, tgt_len, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(batch_size, tgt_len, self.n_head, self.d_head).transpose(1, 2)
        k, v = self.kv_cache.update(input_pos, k, v)
        if q.dtype != k.dtype:
            q = q.to(k.dtype)
        wv = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        wv = wv.transpose(1, 2).reshape(batch_size, tgt_len, self.n_head * self.d_head)
        return self.out(wv.to(self.out.weight.dtype))


class EncoderAttentionBlock(nn.Module):
    def __init__(self, n_state: int, n_head: int) -> None:
        super().__init__()
        self.attn = EncoderAttention(n_state, n_head)
        self.attn_ln = nn.LayerNorm(n_state)
        n_mlp = n_state * 4
        self.mlp = nn.Sequential(
            nn.Linear(n_state, n_mlp, bias=False),
            nn.GELU(),
            nn.Linear(n_mlp, n_state, bias=False),
        )
        self.mlp_ln = nn.LayerNorm(n_state)

    def forward(self, xa: Tensor) -> Tensor:
        xa = xa + self.attn(self.attn_ln(xa))
        xa = xa + self.mlp(self.mlp_ln(xa))
        return xa


class DecoderAttentionBlock(nn.Module):
    def __init__(self, n_state: int, n_head: int, cross_attention: bool = True) -> None:
        super().__init__()
        self.attn = CausalSelfAttention(n_state, n_head)
        self.attn_ln = nn.LayerNorm(n_state)
        self.cross_attn = CrossAttention(n_state, n_head) if cross_attention else None
        self.cross_attn_ln = nn.LayerNorm(n_state) if cross_attention else None
        n_mlp = n_state * 4
        self.mlp = nn.Sequential(
            nn.Linear(n_state, n_mlp, bias=False),
            nn.GELU(),
            nn.Linear(n_mlp, n_state, bias=False),
        )
        self.mlp_ln = nn.LayerNorm(n_state)

    def forward(
        self,
        x: Tensor,
        xa: Tensor,
        mask: Tensor | None = None,
        x_input_pos: Tensor | None = None,
        xa_input_pos: Tensor | None = None,
    ) -> Tensor:
        x = x + self.attn(self.attn_ln(x), mask=mask, input_pos=x_input_pos)
        if self.cross_attn is not None and self.cross_attn_ln is not None:
            x = x + self.cross_attn(self.cross_attn_ln(x), xa, xa_input_pos)
        x = x + self.mlp(self.mlp_ln(x))
        return x


class AudioEncoder(nn.Module):
    def __init__(
        self, n_mels: int, n_ctx: int, n_state: int, n_head: int, n_layer: int
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, n_state, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(n_state, n_state, kernel_size=3, stride=2, padding=1)
        self.register_buffer("positional_embedding", sinusoids(n_ctx, n_state))
        self.blocks = nn.ModuleList(
            [EncoderAttentionBlock(n_state, n_head) for _ in range(n_layer)]
        )
        self.ln_post = nn.LayerNorm(n_state)

    def forward(self, xa: Tensor) -> Tensor:
        xa = F.gelu(self.conv1(xa))
        xa = F.gelu(self.conv2(xa))
        xa = xa.permute(0, 2, 1)
        if xa.shape[1:] != self.positional_embedding.shape:
            raise ValueError(
                f"音频特征形状不匹配：{tuple(xa.shape[1:])} != {tuple(self.positional_embedding.shape)}"
            )
        xa = (xa + self.positional_embedding).to(xa.dtype)
        for block in self.blocks:
            xa = block(xa)
        return self.ln_post(xa)


class TextDecoder(nn.Module):
    def __init__(
        self, n_vocab: int, n_ctx: int, n_state: int, n_head: int, n_layer: int
    ) -> None:
        super().__init__()
        self.n_head = n_head
        self.n_state = n_state
        self.token_embedding = nn.Embedding(n_vocab, n_state)
        self.positional_embedding = nn.Parameter(torch.empty(n_ctx, n_state))
        self.blocks = nn.ModuleList(
            [
                DecoderAttentionBlock(n_state, n_head, cross_attention=True)
                for _ in range(n_layer)
            ]
        )
        self.ln = nn.LayerNorm(n_state)
        self.output = nn.Linear(n_state, n_vocab, bias=False)
        self.register_buffer("causal_mask", None, persistent=False)

    def forward(
        self,
        x: Tensor,
        xa: Tensor,
        x_input_pos: Tensor,
        xa_input_pos: Tensor,
    ) -> Tensor:
        if self.causal_mask is None:
            raise RuntimeError("TextDecoder causal_mask 尚未初始化，请先调用 setup_cache")
        mask = self.causal_mask[None, None, x_input_pos]
        x = self.token_embedding(x) + self.positional_embedding[x_input_pos]
        for block in self.blocks:
            x = block(
                x=x,
                xa=xa,
                mask=mask,
                x_input_pos=x_input_pos,
                xa_input_pos=xa_input_pos,
            )
        x = self.ln(x)
        return self.output(x)

    def setup_cache(
        self,
        batch_size: int = 1,
        max_seq_len: int = 4096,
        max_audio_len: int = 1500,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        target = torch.device(device) if device is not None else self.token_embedding.weight.device
        self.causal_mask = torch.tril(
            torch.ones(max_seq_len, max_seq_len, dtype=torch.bool, device=target)
        )
        head_dim = self.n_state // self.n_head
        for block in self.blocks:
            block.attn.kv_cache = KVCache(
                max_batch_size=batch_size,
                max_seq_length=max_seq_len,
                n_heads=self.n_head,
                head_dim=head_dim,
                dtype=dtype,
                device=target,
            )
            if block.cross_attn is not None:
                block.cross_attn.kv_cache = KVCache(
                    max_batch_size=batch_size,
                    max_seq_length=max_audio_len,
                    n_heads=self.n_head,
                    head_dim=head_dim,
                    dtype=dtype,
                    device=target,
                )

    def clear_cache(self) -> None:
        self.causal_mask = None
        for block in self.blocks:
            block.attn.kv_cache = None
            if block.cross_attn is not None:
                block.cross_attn.kv_cache = None


class AmtEncoderDecoder(nn.Module):
    def __init__(self, dims: ModelConfig = DEFAULT_MEDIUM_DOUBLE_CONFIG) -> None:
        super().__init__()
        self.dims = dims
        self.encoder = AudioEncoder(
            dims.n_mels,
            dims.n_audio_ctx,
            dims.n_audio_state,
            dims.n_audio_head,
            dims.n_audio_layer,
        )
        self.decoder = TextDecoder(
            dims.n_vocab,
            dims.n_text_ctx,
            dims.n_text_state,
            dims.n_text_head,
            dims.n_text_layer,
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device
