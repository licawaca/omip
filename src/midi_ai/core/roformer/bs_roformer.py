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
from einops.layers.torch import Rearrange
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


def _autopad(k: int | tuple[int, int] | list[int], p: int | tuple[int, int] | list[int] | None = None):
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(Module):
    def __init__(
        self,
        c1: int,
        c2: int,
        k: int | tuple[int, int] = 1,
        s: int | tuple[int, int] = 1,
        p: int | tuple[int, int] | None = None,
        g: int = 1,
        act: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, _autopad(k, p), groups=g, bias=False)
        self.bn = nn.InstanceNorm2d(c2, affine=True, eps=1e-8)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.bn(self.conv(x)))


class DSConv(Module):
    def __init__(
        self,
        c1: int,
        c2: int,
        k: int | tuple[int, int] = 3,
        s: int | tuple[int, int] = 1,
        p: int | tuple[int, int] | None = None,
        act: bool = True,
    ) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(c1, c1, k, s, _autopad(k, p), groups=c1, bias=False)
        self.pwconv = nn.Conv2d(c1, c2, 1, 1, 0, bias=False)
        self.bn = nn.InstanceNorm2d(c2, affine=True, eps=1e-8)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.bn(self.pwconv(self.dwconv(x))))


class DS_Bottleneck(Module):
    def __init__(self, c1: int, c2: int, k: int = 3, shortcut: bool = True) -> None:
        super().__init__()
        c_ = c1
        self.dsconv1 = DSConv(c1, c_, k=3, s=1)
        self.dsconv2 = DSConv(c_, c2, k=k, s=1)
        self.shortcut = shortcut and c1 == c2

    def forward(self, x: Tensor) -> Tensor:
        out = self.dsconv2(self.dsconv1(x))
        return x + out if self.shortcut else out


class DS_C3k(Module):
    def __init__(self, c1: int, c2: int, n: int = 1, k: int = 3, e: float = 0.5) -> None:
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1, 1)
        self.m = nn.Sequential(*[DS_Bottleneck(c_, c_, k=k, shortcut=True) for _ in range(n)])

    def forward(self, x: Tensor) -> Tensor:
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))


class DS_C3k2(Module):
    def __init__(self, c1: int, c2: int, n: int = 1, k: int = 3, e: float = 0.5) -> None:
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.m = DS_C3k(c_, c_, n=n, k=k, e=1.0)
        self.cv2 = Conv(c_, c2, 1, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.cv2(self.m(self.cv1(x)))


class AdaptiveHyperedgeGeneration(Module):
    def __init__(self, in_channels: int, num_hyperedges: int, num_heads: int = 8) -> None:
        super().__init__()
        self.num_hyperedges = num_hyperedges
        self.num_heads = num_heads
        self.head_dim = in_channels // num_heads

        self.global_proto = nn.Parameter(torch.randn(num_hyperedges, in_channels))
        self.context_mapper = nn.Linear(2 * in_channels, num_hyperedges * in_channels, bias=False)
        self.query_proj = nn.Linear(in_channels, in_channels, bias=False)
        self.scale = self.head_dim ** -0.5

    def forward(self, x: Tensor) -> Tensor:
        B, N, C = x.shape
        x_perm = x.permute(0, 2, 1)
        f_avg = F.adaptive_avg_pool1d(x_perm, 1).squeeze(-1)
        f_max = F.adaptive_max_pool1d(x_perm, 1).squeeze(-1)
        f_ctx = torch.cat((f_avg, f_max), dim=1)

        delta_p = self.context_mapper(f_ctx).view(B, self.num_hyperedges, C)
        proto = self.global_proto.unsqueeze(0) + delta_p

        z = self.query_proj(x).view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        proto = proto.view(B, self.num_hyperedges, self.num_heads, self.head_dim).permute(0, 2, 3, 1)
        sim = (z @ proto) * self.scale
        s_bar = sim.mean(dim=1)
        return F.softmax(s_bar.permute(0, 2, 1), dim=-1)


class HypergraphConvolution(Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.W_e = nn.Linear(in_channels, in_channels, bias=False)
        self.W_v = nn.Linear(in_channels, out_channels, bias=False)
        self.act = nn.SiLU()

    def forward(self, x: Tensor, A: Tensor) -> Tensor:
        f_m = self.act(self.W_e(torch.bmm(A, x)))
        x_out = self.act(self.W_v(torch.bmm(A.transpose(1, 2), f_m)))
        return x + x_out


class AdaptiveHypergraphComputation(Module):
    def __init__(self, in_channels: int, out_channels: int, num_hyperedges: int = 8, num_heads: int = 8) -> None:
        super().__init__()
        self.adaptive_hyperedge_gen = AdaptiveHyperedgeGeneration(in_channels, num_hyperedges, num_heads)
        self.hypergraph_conv = HypergraphConvolution(in_channels, out_channels)

    def forward(self, x: Tensor) -> Tensor:
        B, _C, H, W = x.shape
        x_flat = x.flatten(2).permute(0, 2, 1)
        A = self.adaptive_hyperedge_gen(x_flat)
        x_out_flat = self.hypergraph_conv(x_flat, A)
        return x_out_flat.permute(0, 2, 1).view(B, -1, H, W)


class C3AH(Module):
    def __init__(self, c1: int, c2: int, num_hyperedges: int = 8, num_heads: int = 8, e: float = 0.5) -> None:
        super().__init__()
        c_ = int(c1 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.ahc = AdaptiveHypergraphComputation(c_, c_, num_hyperedges, num_heads)
        self.cv3 = Conv(2 * c_, c2, 1, 1)

    def forward(self, x: Tensor) -> Tensor:
        x_lateral = self.cv1(x)
        x_ahc = self.ahc(self.cv2(x))
        return self.cv3(torch.cat((x_ahc, x_lateral), dim=1))


class HyperACE(Module):
    def __init__(
        self,
        in_channels: list[int],
        out_channels: int,
        num_hyperedges: int = 8,
        num_heads: int = 8,
        k: int = 2,
        l: int = 1,
        c_h: float = 0.5,
        c_l: float = 0.25,
    ) -> None:
        super().__init__()
        c2, c3, c4, c5 = in_channels
        c_mid = c4
        self.fuse_conv = Conv(c2 + c3 + c4 + c5, c_mid, 1, 1)
        self.c_h = int(c_mid * c_h)
        self.c_l = int(c_mid * c_l)
        self.c_s = c_mid - self.c_h - self.c_l
        if self.c_s <= 0:
            raise ValueError("HyperACE channel split error")

        self.high_order_branch = ModuleList(
            [C3AH(self.c_h, self.c_h, num_hyperedges, num_heads, e=1.0) for _ in range(k)]
        )
        self.high_order_fuse = Conv(self.c_h * k, self.c_h, 1, 1)
        self.low_order_branch = nn.Sequential(
            *[DS_C3k(self.c_l, self.c_l, n=1, k=3, e=1.0) for _ in range(l)]
        )
        self.final_fuse = Conv(self.c_h + self.c_l + self.c_s, out_channels, 1, 1)

    def forward(self, x: list[Tensor]) -> Tensor:
        B2, B3, B4, B5 = x
        _, _, H4, W4 = B4.shape
        B2_resized = F.interpolate(B2, size=(H4, W4), mode="bilinear", align_corners=False)
        B3_resized = F.interpolate(B3, size=(H4, W4), mode="bilinear", align_corners=False)
        B5_resized = F.interpolate(B5, size=(H4, W4), mode="bilinear", align_corners=False)
        x_b = self.fuse_conv(torch.cat((B2_resized, B3_resized, B4, B5_resized), dim=1))
        x_h, x_l, x_s = torch.split(x_b, [self.c_h, self.c_l, self.c_s], dim=1)
        x_h_outs = [m(x_h) for m in self.high_order_branch]
        x_h_fused = self.high_order_fuse(torch.cat(x_h_outs, dim=1))
        x_l_out = self.low_order_branch(x_l)
        return self.final_fuse(torch.cat((x_h_fused, x_l_out, x_s), dim=1))


class GatedFusion(Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, in_channels, 1, 1))

    def forward(self, f_in: Tensor, h: Tensor) -> Tensor:
        if f_in.shape[1] != h.shape[1]:
            raise ValueError(f"Channel mismatch: f_in={f_in.shape}, h={h.shape}")
        return f_in + self.gamma * h


class Backbone(Module):
    def __init__(self, in_channels: int = 256, base_channels: int = 64, base_depth: int = 3) -> None:
        super().__init__()
        c2 = base_channels
        c3 = 256
        c4 = 384
        c5 = 512
        c6 = 768

        self.stem = DSConv(in_channels, c2, k=3, s=(2, 1), p=1)
        self.p2 = nn.Sequential(DSConv(c2, c3, k=3, s=(2, 1), p=1), DS_C3k2(c3, c3, n=base_depth))
        self.p3 = nn.Sequential(DSConv(c3, c4, k=3, s=(2, 1), p=1), DS_C3k2(c4, c4, n=base_depth * 2))
        self.p4 = nn.Sequential(DSConv(c4, c5, k=3, s=2, p=1), DS_C3k2(c5, c5, n=base_depth * 2))
        self.p5 = nn.Sequential(DSConv(c5, c6, k=3, s=2, p=1), DS_C3k2(c6, c6, n=base_depth))
        self.out_channels = [c3, c4, c5, c6]

    def forward(self, x: Tensor) -> list[Tensor]:
        x = self.stem(x)
        x2 = self.p2(x)
        x3 = self.p3(x2)
        x4 = self.p4(x3)
        x5 = self.p5(x4)
        return [x2, x3, x4, x5]


class Decoder(Module):
    def __init__(self, encoder_channels: list[int], hyperace_out_c: int, decoder_channels: list[int]) -> None:
        super().__init__()
        c_p2, c_p3, c_p4, c_p5 = encoder_channels
        c_d2, c_d3, c_d4, c_d5 = decoder_channels

        self.h_to_d5 = Conv(hyperace_out_c, c_d5, 1, 1)
        self.h_to_d4 = Conv(hyperace_out_c, c_d4, 1, 1)
        self.h_to_d3 = Conv(hyperace_out_c, c_d3, 1, 1)
        self.h_to_d2 = Conv(hyperace_out_c, c_d2, 1, 1)

        self.fusion_d5 = GatedFusion(c_d5)
        self.fusion_d4 = GatedFusion(c_d4)
        self.fusion_d3 = GatedFusion(c_d3)
        self.fusion_d2 = GatedFusion(c_d2)

        self.skip_p5 = Conv(c_p5, c_d5, 1, 1)
        self.skip_p4 = Conv(c_p4, c_d4, 1, 1)
        self.skip_p3 = Conv(c_p3, c_d3, 1, 1)
        self.skip_p2 = Conv(c_p2, c_d2, 1, 1)

        self.up_d5 = DS_C3k2(c_d5, c_d4, n=1)
        self.up_d4 = DS_C3k2(c_d4, c_d3, n=1)
        self.up_d3 = DS_C3k2(c_d3, c_d2, n=1)
        self.final_d2 = DS_C3k2(c_d2, c_d2, n=1)

    def forward(self, enc_feats: list[Tensor], h_ace: Tensor) -> Tensor:
        p2, p3, p4, p5 = enc_feats
        d5 = self.skip_p5(p5)
        h_d5 = self.h_to_d5(F.interpolate(h_ace, size=d5.shape[2:], mode="bilinear"))
        d5 = self.fusion_d5(d5, h_d5)

        d5_up = F.interpolate(d5, size=p4.shape[2:], mode="bilinear")
        d4 = self.up_d5(d5_up) + self.skip_p4(p4)
        h_d4 = self.h_to_d4(F.interpolate(h_ace, size=d4.shape[2:], mode="bilinear"))
        d4 = self.fusion_d4(d4, h_d4)

        d4_up = F.interpolate(d4, size=p3.shape[2:], mode="bilinear")
        d3 = self.up_d4(d4_up) + self.skip_p3(p3)
        h_d3 = self.h_to_d3(F.interpolate(h_ace, size=d3.shape[2:], mode="bilinear"))
        d3 = self.fusion_d3(d3, h_d3)

        d3_up = F.interpolate(d3, size=p2.shape[2:], mode="bilinear")
        d2 = self.up_d3(d3_up) + self.skip_p2(p2)
        h_d2 = self.h_to_d2(F.interpolate(h_ace, size=d2.shape[2:], mode="bilinear"))
        d2 = self.fusion_d2(d2, h_d2)
        return self.final_d2(d2)


class TFC_TDF(Module):
    def __init__(self, in_c: int, c: int, l: int, f: int, bn: int = 4) -> None:
        super().__init__()
        self.blocks = ModuleList()
        for _ in range(l):
            block = Module()
            block.tfc1 = nn.Sequential(
                nn.InstanceNorm2d(in_c, affine=True, eps=1e-8),
                nn.SiLU(),
                nn.Conv2d(in_c, c, 3, 1, 1, bias=False),
            )
            block.tdf = nn.Sequential(
                nn.InstanceNorm2d(c, affine=True, eps=1e-8),
                nn.SiLU(),
                nn.Linear(f, f // bn, bias=False),
                nn.InstanceNorm2d(c, affine=True, eps=1e-8),
                nn.SiLU(),
                nn.Linear(f // bn, f, bias=False),
            )
            block.tfc2 = nn.Sequential(
                nn.InstanceNorm2d(c, affine=True, eps=1e-8),
                nn.SiLU(),
                nn.Conv2d(c, c, 3, 1, 1, bias=False),
            )
            block.shortcut = nn.Conv2d(in_c, c, 1, 1, 0, bias=False)
            self.blocks.append(block)
            in_c = c

    def forward(self, x: Tensor) -> Tensor:
        for block in self.blocks:
            s = block.shortcut(x)
            x = block.tfc1(x)
            x = x + block.tdf(x)
            x = block.tfc2(x)
            x = x + s
        return x


class FreqPixelShuffle(Module):
    def __init__(self, in_channels: int, out_channels: int, scale: int, f: int) -> None:
        super().__init__()
        self.scale = scale
        self.conv = DSConv(in_channels, out_channels * scale)
        self.out_conv = TFC_TDF(out_channels, out_channels, 2, f)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv(x)
        B, C_r, H, W = x.shape
        out_c = C_r // self.scale
        x = x.view(B, out_c, self.scale, H, W)
        x = x.permute(0, 1, 3, 4, 2).contiguous().view(B, out_c, H, W * self.scale)
        return self.out_conv(x)


class ProgressiveUpsampleHead(Module):
    def __init__(self, in_channels: int, out_channels: int, target_bins: int = 1025, in_bands: int = 62) -> None:
        super().__init__()
        self.target_bins = target_bins
        c = in_channels
        self.block1 = FreqPixelShuffle(c, c // 2, scale=2, f=in_bands * 2)
        self.block2 = FreqPixelShuffle(c // 2, c // 4, scale=2, f=in_bands * 4)
        self.block3 = FreqPixelShuffle(c // 4, c // 8, scale=2, f=in_bands * 8)
        self.block4 = FreqPixelShuffle(c // 8, c // 16, scale=2, f=in_bands * 16)
        self.final_conv = nn.Conv2d(c // 16, out_channels, kernel_size=3, stride=1, padding=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        if x.shape[-1] != self.target_bins:
            x = F.interpolate(x, size=(x.shape[2], self.target_bins), mode="bilinear", align_corners=False)
        return self.final_conv(x)


class SegmModel(Module):
    def __init__(
        self,
        in_bands: int = 62,
        in_dim: int = 256,
        out_bins: int = 1025,
        out_channels: int = 4,
        base_channels: int = 64,
        base_depth: int = 2,
        num_hyperedges: int = 32,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.backbone = Backbone(in_channels=in_dim, base_channels=base_channels, base_depth=base_depth)
        enc_channels = self.backbone.out_channels
        c2, c3, c4, c5 = enc_channels
        self.hyperace = HyperACE(enc_channels, c4, num_hyperedges, num_heads, k=2, l=1)
        decoder_channels = [c2, c3, c4, c5]
        self.decoder = Decoder(enc_channels, c4, decoder_channels)
        self.upsample_head = ProgressiveUpsampleHead(
            in_channels=decoder_channels[0],
            out_channels=out_channels,
            target_bins=out_bins,
            in_bands=in_bands,
        )

    def forward(self, x: Tensor) -> Tensor:
        H = x.shape[2]
        enc_feats = self.backbone(x)
        h_ace_feats = self.hyperace(enc_feats)
        dec_feat = self.decoder(enc_feats, h_ace_feats)
        feat_time_restored = F.interpolate(dec_feat, size=(H, dec_feat.shape[-1]), mode="bilinear", align_corners=False)
        return self.upsample_head(feat_time_restored)


class HyperACEMaskEstimator(Module):
    """HyperACE v2 扩展掩码估计头：保留逐频带 GLU MLP，并叠加超图语义分割分支。"""

    def __init__(
        self,
        dim: int,
        dim_inputs: tuple[int, ...],
        depth: int,
        mlp_expansion_factor: int = 4,
        audio_channels: int = 2,
    ) -> None:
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

        out_channels = max(2, 2 * int(audio_channels))
        self.segm = SegmModel(
            in_bands=len(dim_inputs),
            in_dim=dim,
            out_bins=sum(dim_inputs) // out_channels,
            out_channels=out_channels,
        )

    def forward(self, x: Tensor) -> Tensor:
        y = rearrange(x, "b t f c -> b c t f")
        y = self.segm(y)
        y = rearrange(y, "b c t f -> b t (f c)")

        x_bands = x.unbind(dim=-2)
        outs = [to_freq(band_x) for band_x, to_freq in zip(x_bands, self.to_freqs)]
        return torch.cat(outs, dim=-1) + y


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
        use_hyperace: bool = False,
    ) -> None:
        super().__init__()
        self.stereo = stereo
        self.audio_channels = 2 if stereo else 1
        self.num_stems = num_stems
        self.skip_connection = bool(skip_connection)
        self.use_hyperace = bool(use_hyperace)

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
            (
                HyperACEMaskEstimator(
                    dim=dim,
                    dim_inputs=freqs_per_bands_with_complex,
                    depth=mask_estimator_depth,
                    mlp_expansion_factor=mlp_expansion_factor,
                    audio_channels=self.audio_channels,
                )
                if self.use_hyperace
                else MaskEstimator(
                    dim=dim,
                    dim_inputs=freqs_per_bands_with_complex,
                    depth=mask_estimator_depth,
                    mlp_expansion_factor=mlp_expansion_factor,
                )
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

        # STFT 严格在 float32 + autocast disabled 下执行（兼容 CUDA/ROCm/Intel XPU）
        from ..gpu import gpu_autocast_disabled  # noqa: PLC0415

        autocast_disabled = gpu_autocast_disabled(device)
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


def build_bs_roformer_from_config(
    cfg: dict[str, Any],
    *,
    use_hyperace: bool = False,
) -> BSRoformer:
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
        use_hyperace=bool(use_hyperace),
    )
