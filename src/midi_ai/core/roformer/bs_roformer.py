"""纯 PyTorch 内嵌 BS-RoFormer 模型定义（适配自 lucidrains/BS-RoFormer，MIT）。

关键工程适配：
- 剥离 ``beartype`` 运行时装饰器依赖；
- 使用 PyTorch 2.x 原生 ``F.scaled_dot_product_attention``，不依赖额外 FlashAttention 编译；
- ``torch.stft`` / ``torch.istft`` 与复数视图运算严格置于 ``torch.autocast("cuda", enabled=False)``
  + ``float32`` 保护内，避免半精度推理下 cuFFT / 复数算子精度崩坏或异常；
- 参数名与 ZFTurbo / lucidrains 官方 ``BSRoformer`` checkpoint 完全对齐。
"""

from __future__ import annotations

from functools import partial
from typing import Any

import torch
import torch.nn.functional as F
from einops import pack, rearrange, unpack
from rotary_embedding_torch import RotaryEmbedding
from torch import Tensor, nn
from torch.nn import Module, ModuleList


def _exists(val: Any) -> bool:
    return val is not None


def _default(val: Any, d: Any) -> Any:
    return val if _exists(val) else d


def _pack_one(t: Tensor, pattern: str) -> tuple[Tensor, Any]:
    return pack([t], pattern)


def _unpack_one(t: Tensor, ps: Any, pattern: str) -> Tensor:
    return unpack(t, ps, pattern)[0]


class RMSNorm(Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class FeedForward(Module):
    def __init__(self, dim: int, mult: int | float = 4, dropout: float = 0.0) -> None:
        super().__init__()
        dim_inner = int(dim * mult)
        self.net = nn.Sequential(
            RMSNorm(dim),
            nn.Linear(dim, dim_inner),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_inner, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class Attend(Module):
    def __init__(self, dropout: float = 0.0, flash: bool = False) -> None:
        super().__init__()
        self.dropout = float(dropout)
        self.flash = bool(flash)

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        dropout_p = self.dropout if self.training else 0.0
        if self.flash and hasattr(F, "scaled_dot_product_attention"):
            return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        scale = q.shape[-1] ** -0.5
        sim = torch.einsum("b h i d, b h j d -> b h i j", q, k) * scale
        attn = sim.softmax(dim=-1)
        if dropout_p > 0.0:
            attn = F.dropout(attn, p=dropout_p)
        return torch.einsum("b h i j, b h j d -> b h i d", attn, v)


class Attention(Module):
    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        rotary_embed: RotaryEmbedding | None = None,
        flash: bool = True,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5
        dim_inner = heads * dim_head

        self.rotary_embed = rotary_embed
        self.attend = Attend(flash=flash, dropout=dropout)

        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, dim_inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)

        self.to_out = nn.Sequential(
            nn.Linear(dim_inner, dim, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x)
        q, k, v = rearrange(self.to_qkv(x), "b n (qkv h d) -> qkv b h n d", qkv=3, h=self.heads)

        if self.rotary_embed is not None:
            q = self.rotary_embed.rotate_queries_or_keys(q)
            k = self.rotary_embed.rotate_queries_or_keys(k)

        out = self.attend(q, k, v)
        gates = self.to_gates(x)
        out = out * rearrange(gates, "b n h -> b h n 1").sigmoid()
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class LinearAttention(Module):
    def __init__(
        self,
        dim: int,
        dim_head: int = 32,
        heads: int = 8,
        scale: int = 8,
        flash: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        dim_inner = dim_head * heads
        self.norm = RMSNorm(dim)
        self.heads = heads
        self.scale = scale
        self.to_qkv = nn.Linear(dim, dim_inner * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(dim_inner, dim, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x)
        q, k, v = rearrange(self.to_qkv(x), "b n (qkv h d) -> qkv b h n d", qkv=3, h=self.heads)
        q = q.softmax(dim=-1)
        k = k.softmax(dim=-2)
        context = torch.einsum("b h n d, b h n e -> b h d e", k, v)
        out = torch.einsum("b h n d, b h d e -> b h n e", q, context)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class Transformer(Module):
    def __init__(
        self,
        *,
        dim: int,
        depth: int,
        dim_head: int = 64,
        heads: int = 8,
        attn_dropout: float = 0.0,
        ff_dropout: float = 0.0,
        ff_mult: int | float = 4,
        norm_output: bool = True,
        rotary_embed: RotaryEmbedding | None = None,
        flash_attn: bool = True,
        linear_attn: bool = False,
    ) -> None:
        super().__init__()
        self.layers = ModuleList([])
        for _ in range(depth):
            if linear_attn:
                attn: Module = LinearAttention(dim=dim, dim_head=dim_head, heads=heads, dropout=attn_dropout, flash=flash_attn)
            else:
                attn = Attention(
                    dim=dim,
                    dim_head=dim_head,
                    heads=heads,
                    dropout=attn_dropout,
                    rotary_embed=rotary_embed,
                    flash=flash_attn,
                )
            self.layers.append(
                ModuleList([
                    attn,
                    FeedForward(dim=dim, mult=ff_mult, dropout=ff_dropout),
                ])
            )
        self.norm = RMSNorm(dim) if norm_output else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class BandSplit(Module):
    def __init__(self, dim: int, dim_inputs: tuple[int, ...]) -> None:
        super().__init__()
        self.dim_inputs = dim_inputs
        self.to_features = ModuleList([])
        for dim_in in dim_inputs:
            self.to_features.append(
                nn.Sequential(
                    RMSNorm(dim_in),
                    nn.Linear(dim_in, dim),
                )
            )

    def forward(self, x: Tensor) -> Tensor:
        xs = x.split(self.dim_inputs, dim=-1)
        outs = [to_feat(band_x) for band_x, to_feat in zip(xs, self.to_features)]
        return torch.stack(outs, dim=-2)


def _mlp(dim_in: int, dim_out: int, dim_hidden: int | None = None, depth: int = 1, activation: type[Module] = nn.Tanh) -> nn.Sequential:
    dim_hidden = _default(dim_hidden, dim_in)
    net: list[Module] = []
    # ZFTurbo / lucidrains 约定：depth 表示 Linear 总层数（含输出层），隐藏层数为 depth - 1
    dims = (dim_in, *((dim_hidden,) * max(0, depth - 1)), dim_out)
    for idx, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        is_last = idx == len(dims) - 2
        net.append(nn.Linear(d_in, d_out))
        if not is_last:
            net.append(activation())
    return nn.Sequential(*net)


class MaskEstimator(Module):
    def __init__(self, dim: int, dim_inputs: tuple[int, ...], depth: int, mlp_expansion_factor: int = 4) -> None:
        super().__init__()
        self.dim_inputs = dim_inputs
        self.to_freqs = ModuleList([])
        dim_hidden = dim * mlp_expansion_factor

        for dim_in in dim_inputs:
            mlp = nn.Sequential(
                _mlp(dim, dim_in * 2, dim_hidden=dim_hidden, depth=depth),
                nn.GLU(dim=-1),
            )
            self.to_freqs.append(mlp)

    def forward(self, x: Tensor) -> Tensor:
        x_bands = x.unbind(dim=-2)
        outs = [to_freq(band_x) for band_x, to_freq in zip(x_bands, self.to_freqs)]
        return torch.cat(outs, dim=-1)


DEFAULT_FREQS_PER_BANDS = (
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    12, 12, 12, 12, 12, 12, 12, 12,
    24, 24, 24, 24, 24, 24, 24, 24,
    48, 48, 48, 48, 48, 48, 48, 48,
    128, 129,
)


class BSRoformer(Module):
    """Band-Split RoPE Transformer（单模型多声部复数掩码分离）。"""

    def __init__(
        self,
        dim: int,
        *,
        depth: int,
        stereo: bool = False,
        num_stems: int = 1,
        time_transformer_depth: int = 2,
        freq_transformer_depth: int = 2,
        linear_transformer_depth: int = 0,
        freqs_per_bands: tuple[int, ...] = DEFAULT_FREQS_PER_BANDS,
        dim_head: int = 64,
        heads: int = 8,
        attn_dropout: float = 0.0,
        ff_dropout: float = 0.0,
        flash_attn: bool = True,
        stft_n_fft: int = 2048,
        stft_hop_length: int = 512,
        stft_win_length: int = 2048,
        stft_normalized: bool = False,
        mask_estimator_depth: int = 2,
        multi_stft_resolution_loss_weight: float = 1.0,
        multi_stft_resolutions_window_sizes: tuple[int, ...] = (4096, 2048, 1024, 512, 256),
        multi_stft_hop_size: int = 147,
        multi_stft_normalized: bool = False,
        mlp_expansion_factor: int = 4,
        skip_connection: bool = False,
    ) -> None:
        super().__init__()
        self.stereo = stereo
        self.audio_channels = 2 if stereo else 1
        self.num_stems = num_stems
        self.skip_connection = bool(skip_connection)

        self.layers = ModuleList([])
        transformer_kwargs = dict(
            dim=dim,
            heads=heads,
            dim_head=dim_head,
            attn_dropout=attn_dropout,
            ff_dropout=ff_dropout,
            flash_attn=flash_attn,
            norm_output=False,
        )
        time_rotary_embed = RotaryEmbedding(dim=dim_head)
        freq_rotary_embed = RotaryEmbedding(dim=dim_head)

        for _ in range(depth):
            tran_modules: list[Module] = []
            if linear_transformer_depth > 0:
                tran_modules.append(
                    Transformer(depth=linear_transformer_depth, linear_attn=True, **transformer_kwargs)
                )
            tran_modules.append(
                Transformer(depth=time_transformer_depth, rotary_embed=time_rotary_embed, **transformer_kwargs)
            )
            tran_modules.append(
                Transformer(depth=freq_transformer_depth, rotary_embed=freq_rotary_embed, **transformer_kwargs)
            )
            self.layers.append(ModuleList(tran_modules))

        self.final_norm = RMSNorm(dim)

        self.stft_n_fft = int(stft_n_fft)
        self.stft_hop_length = int(stft_hop_length)
        self.stft_win_length = int(stft_win_length)
        self.stft_normalized = bool(stft_normalized)

        self.stft_kwargs = dict(
            n_fft=self.stft_n_fft,
            hop_length=self.stft_hop_length,
            win_length=self.stft_win_length,
            normalized=self.stft_normalized,
        )

        # 验证 STFT 频率点数与 freqs_per_bands 之和一致
        probe_win = torch.hann_window(self.stft_win_length)
        probe_stft = torch.stft(
            torch.zeros(1, 2048), **self.stft_kwargs, window=probe_win, return_complex=True
        )
        freqs = probe_stft.shape[1]
        if len(freqs_per_bands) <= 1 or sum(freqs_per_bands) != freqs:
            raise ValueError(
                f"freqs_per_bands 之和 ({sum(freqs_per_bands)}) 必须等于 STFT 频率点数 ({freqs})"
            )

        freqs_per_bands_with_complex = tuple(2 * f * self.audio_channels for f in freqs_per_bands)
        self.band_split = BandSplit(dim=dim, dim_inputs=freqs_per_bands_with_complex)

        self.mask_estimators = ModuleList([
            MaskEstimator(
                dim=dim,
                dim_inputs=freqs_per_bands_with_complex,
                depth=mask_estimator_depth,
                mlp_expansion_factor=mlp_expansion_factor,
            )
            for _ in range(num_stems)
        ])

        self.multi_stft_resolution_loss_weight = multi_stft_resolution_loss_weight
        self.multi_stft_resolutions_window_sizes = multi_stft_resolutions_window_sizes
        self.multi_stft_n_fft = stft_n_fft
        self.multi_stft_window_fn = partial(torch.hann_window, device="cpu")
        self.multi_stft_kwargs = dict(
            hop_length=multi_stft_hop_size,
            normalized=multi_stft_normalized,
        )

    def forward(self, raw_audio: Tensor) -> Tensor:
        """输入 ``(B, C, L)`` 或 ``(B, L)`` float32 波形，返回 ``(B, num_stems, C, L)``。"""
        if raw_audio.ndim == 2:
            raw_audio = rearrange(raw_audio, "b t -> b 1 t")

        channels = raw_audio.shape[1]
        if self.stereo and channels == 1:
            raw_audio = raw_audio.repeat(1, 2, 1)
        elif not self.stereo and channels == 2:
            raw_audio = raw_audio.mean(dim=1, keepdim=True)

        batch, channels, audio_len = raw_audio.shape
        device = raw_audio.device

        # STFT 严格在 float32 + autocast disabled 下执行
        autocast_disabled = torch.autocast("cuda", enabled=False) if device.type == "cuda" else _null_ctx()
        with autocast_disabled:
            raw_f32 = raw_audio.float()
            raw_packed, batch_audio_ps = _pack_one(raw_f32, "* t")
            window = torch.hann_window(self.stft_win_length, device=device, dtype=torch.float32)
            stft_repr = torch.stft(
                raw_packed,
                **self.stft_kwargs,
                window=window,
                return_complex=True,
            )
            stft_repr = torch.view_as_real(stft_repr)
            stft_repr = _unpack_one(stft_repr, batch_audio_ps, "* f t c")
            stft_repr = rearrange(stft_repr, "b s f t c -> b (f s) t c")
            x = rearrange(stft_repr, "b f t c -> b t (f c)")

        x = self.band_split(x)
        store = x if self.skip_connection else None

        for transformer_block in self.layers:
            if len(transformer_block) == 3:
                linear_transformer, time_transformer, freq_transformer = transformer_block
                x, ft_ps = _pack_one(x, "b * d")
                x = linear_transformer(x)
                x = _unpack_one(x, ft_ps, "b * d")
            else:
                time_transformer, freq_transformer = transformer_block

            x = rearrange(x, "b t f d -> b f t d")
            x, ps = _pack_one(x, "* t d")
            x = time_transformer(x)
            x = _unpack_one(x, ps, "* t d")

            x = rearrange(x, "b f t d -> b t f d")
            x, ps = _pack_one(x, "* f d")
            x = freq_transformer(x)
            x = _unpack_one(x, ps, "* f d")

        if store is not None:
            x = x + store
        x = self.final_norm(x)

        num_stems = len(self.mask_estimators)
        masks = torch.stack([fn(x) for fn in self.mask_estimators], dim=1)
        masks = rearrange(masks, "b n t (f c) -> b n f t c", c=2)

        # 复数掩码乘法 + iSTFT 严格在 float32 + autocast disabled 下执行
        with autocast_disabled:
            stft_f32 = rearrange(stft_repr, "b f t c -> b 1 f t c").float()
            stft_complex = torch.view_as_complex(stft_f32.contiguous())
            masks_complex = torch.view_as_complex(masks.float().contiguous())
            out_complex = stft_complex * masks_complex
            out_complex = rearrange(out_complex, "b n (f s) t -> (b n s) f t", s=self.audio_channels)
            recon = torch.istft(
                out_complex,
                **self.stft_kwargs,
                window=window,
                length=audio_len,
                return_complex=False,
            )
            recon = rearrange(recon, "(b n s) t -> b n s t", b=batch, n=num_stems, s=self.audio_channels)
        return recon


class _null_ctx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: object) -> None:
        return None


def build_bs_roformer_from_config(cfg: dict[str, Any]) -> BSRoformer:
    """根据 YAML 配置字典实例化 ``BSRoformer``（自动忽略无用训练字段）。"""
    m = cfg.get("model", {}) if isinstance(cfg.get("model"), dict) else {}
    freqs = m.get("freqs_per_bands", DEFAULT_FREQS_PER_BANDS)
    freqs_tuple = tuple(int(v) for v in freqs)
    return BSRoformer(
        dim=int(m.get("dim", 384)),
        depth=int(m.get("depth", 12)),
        stereo=bool(m.get("stereo", True)),
        num_stems=int(m.get("num_stems", 4)),
        time_transformer_depth=int(m.get("time_transformer_depth", 1)),
        freq_transformer_depth=int(m.get("freq_transformer_depth", 1)),
        linear_transformer_depth=int(m.get("linear_transformer_depth", 0)),
        freqs_per_bands=freqs_tuple,
        dim_head=int(m.get("dim_head", 64)),
        heads=int(m.get("heads", 8)),
        attn_dropout=float(m.get("attn_dropout", 0.0)),
        ff_dropout=float(m.get("ff_dropout", 0.0)),
        flash_attn=bool(m.get("flash_attn", True)),
        stft_n_fft=int(m.get("stft_n_fft", 2048)),
        stft_hop_length=int(m.get("stft_hop_length", 441)),
        stft_win_length=int(m.get("stft_win_length", 2048)),
        stft_normalized=bool(m.get("stft_normalized", False)),
        mask_estimator_depth=int(m.get("mask_estimator_depth", 2)),
        mlp_expansion_factor=int(m.get("mlp_expansion_factor", 4)),
        skip_connection=bool(m.get("skip_connection", False)),
    )
