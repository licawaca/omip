"""纯 PyTorch 内嵌 Mel-Band RoFormer 模型定义（适配自 ZFTurbo/MSST mel_band_roformer.py，MIT）。

关键工程适配：
- 剥离 ``@beartype`` 与可选 ``PoPE`` 依赖；
- 使用 PyTorch 2.x 原生 ``F.scaled_dot_product_attention``，复用 ``bs_roformer`` 基础积木；
- MaskEstimator 中 ``_mel_mlp`` 严格对齐上游 ``dims = (dim_in, *((dim_hidden,) * depth), dim_out)``；
- Transformer 严格保持 ``norm_output=True`` 且不额外建立 ``final_norm``；
- ``torch.stft`` / 复数掩码 ``scatter_add_`` / ``torch.istft`` 全部置于 ``float32`` + ``autocast(enabled=False)`` 保护内。
"""

from __future__ import annotations

from typing import Any

import torch
from einops import rearrange, reduce, repeat
from librosa import filters as librosa_filters
from rotary_embedding_torch import RotaryEmbedding
from torch import Tensor, nn
from torch.nn import Module, ModuleList

from .bs_roformer import (
    BandSplit,
    Transformer,
    _default,
    _null_ctx,
    _pack_one,
    _unpack_one,
)


def _mel_mlp(
    dim_in: int,
    dim_out: int,
    dim_hidden: int | None = None,
    depth: int = 1,
    activation: type[Module] = nn.Tanh,
) -> nn.Sequential:
    """MelBandRoformer 上游约定：``depth`` 即隐藏层数量（总 Linear 层数为 ``depth + 1``）。"""
    dim_hidden = _default(dim_hidden, dim_in)
    net: list[Module] = []
    dims = (dim_in, *((dim_hidden,) * max(0, depth)), dim_out)
    for idx, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        is_last = idx == len(dims) - 2
        net.append(nn.Linear(d_in, d_out))
        if not is_last:
            net.append(activation())
    return nn.Sequential(*net)


class MelMaskEstimator(Module):
    def __init__(self, dim: int, dim_inputs: tuple[int, ...], depth: int, mlp_expansion_factor: int = 4) -> None:
        super().__init__()
        self.dim_inputs = dim_inputs
        self.to_freqs = ModuleList([])
        dim_hidden = dim * mlp_expansion_factor

        for dim_in in dim_inputs:
            mlp = nn.Sequential(
                _mel_mlp(dim, dim_in * 2, dim_hidden=dim_hidden, depth=depth),
                nn.GLU(dim=-1),
            )
            self.to_freqs.append(mlp)

    def forward(self, x: Tensor) -> Tensor:
        x_bands = x.unbind(dim=-2)
        outs = [to_freq(band_x) for band_x, to_freq in zip(x_bands, self.to_freqs)]
        return torch.cat(outs, dim=-1)


class MelBandRoformer(Module):
    """Mel-Band RoPE Transformer（支持去混响 ``dereverb_mel_band_roformer`` 等 Mel 频带权重）。"""

    def __init__(
        self,
        dim: int,
        *,
        depth: int,
        stereo: bool = True,
        num_stems: int = 1,
        time_transformer_depth: int = 1,
        freq_transformer_depth: int = 1,
        linear_transformer_depth: int = 0,
        num_bands: int = 60,
        dim_head: int = 64,
        heads: int = 8,
        attn_dropout: float = 0.0,
        ff_dropout: float = 0.0,
        flash_attn: bool = True,
        sample_rate: int = 44100,
        stft_n_fft: int = 2048,
        stft_hop_length: int = 441,
        stft_win_length: int = 2048,
        stft_normalized: bool = False,
        zero_dc: bool = True,
        mask_estimator_depth: int = 2,
        mlp_expansion_factor: int = 4,
        skip_connection: bool = False,
    ) -> None:
        super().__init__()
        self.stereo = bool(stereo)
        self.audio_channels = 2 if self.stereo else 1
        self.num_stems = int(num_stems)
        self.skip_connection = bool(skip_connection)
        self.zero_dc = bool(zero_dc)

        self.layers = ModuleList([])
        transformer_kwargs = dict(
            dim=dim,
            heads=heads,
            dim_head=dim_head,
            attn_dropout=attn_dropout,
            ff_dropout=ff_dropout,
            flash_attn=flash_attn,
            norm_output=True,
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

        probe_stft = torch.stft(
            torch.zeros(1, max(2048, self.stft_n_fft)),
            **self.stft_kwargs,
            window=torch.ones(self.stft_win_length),
            return_complex=True,
        )
        freqs = int(probe_stft.shape[1])

        mel_filter_bank_np = librosa_filters.mel(
            sr=int(sample_rate),
            n_fft=self.stft_n_fft,
            n_mels=int(num_bands),
        )
        mel_filter_bank = torch.from_numpy(mel_filter_bank_np)
        mel_filter_bank[0, 0] = 1.0
        mel_filter_bank[-1, -1] = 1.0

        freqs_per_band = mel_filter_bank > 0
        if not bool(freqs_per_band.any(dim=0).all()):
            # 兜底覆盖极端采样率/FFT 组合下未命中的孤立频点
            missing_bins = ~freqs_per_band.any(dim=0)
            freqs_per_band[-1, missing_bins] = True

        repeated_freq_indices = repeat(torch.arange(freqs), "f -> b f", b=int(num_bands))
        freq_indices = repeated_freq_indices[freqs_per_band]
        if self.stereo:
            freq_indices = repeat(freq_indices, "f -> f s", s=2)
            freq_indices = freq_indices * 2 + torch.arange(2)
            freq_indices = rearrange(freq_indices, "f s -> (f s)")

        self.register_buffer("freq_indices", freq_indices, persistent=False)
        self.register_buffer("freqs_per_band", freqs_per_band, persistent=False)

        num_freqs_per_band = reduce(freqs_per_band, "b f -> b", "sum")
        num_bands_per_freq = reduce(freqs_per_band, "b f -> f", "sum")
        self.register_buffer("num_freqs_per_band", num_freqs_per_band, persistent=False)
        self.register_buffer("num_bands_per_freq", num_bands_per_freq, persistent=False)

        freqs_per_bands_with_complex = tuple(
            2 * int(f) * self.audio_channels for f in num_freqs_per_band.tolist()
        )
        self.band_split = BandSplit(dim=dim, dim_inputs=freqs_per_bands_with_complex)
        self.mask_estimators = ModuleList([
            MelMaskEstimator(
                dim=dim,
                dim_inputs=freqs_per_bands_with_complex,
                depth=int(mask_estimator_depth),
                mlp_expansion_factor=int(mlp_expansion_factor),
            )
            for _ in range(self.num_stems)
        ])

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

            batch_arange = torch.arange(batch, device=device)[..., None]
            x = stft_repr[batch_arange, self.freq_indices]
            x = rearrange(x, "b f t c -> b t (f c)")

        x = self.band_split(x)
        store: list[Tensor | None] = [None] * len(self.layers)
        for i, transformer_block in enumerate(self.layers):
            if len(transformer_block) == 3:
                linear_transformer, time_transformer, freq_transformer = transformer_block
                x, ft_ps = _pack_one(x, "b * d")
                x = linear_transformer(x)
                x = _unpack_one(x, ft_ps, "b * d")
            else:
                time_transformer, freq_transformer = transformer_block

            if self.skip_connection:
                for j in range(i):
                    prev = store[j]
                    if prev is not None:
                        x = x + prev

            x = rearrange(x, "b t f d -> b f t d")
            x, ps = _pack_one(x, "* t d")
            x = time_transformer(x)
            x = _unpack_one(x, ps, "* t d")

            x = rearrange(x, "b f t d -> b t f d")
            x, ps = _pack_one(x, "* f d")
            x = freq_transformer(x)
            x = _unpack_one(x, ps, "* f d")

            if self.skip_connection:
                store[i] = x

        num_stems = len(self.mask_estimators)
        masks = torch.stack([fn(x) for fn in self.mask_estimators], dim=1)
        masks = rearrange(masks, "b n t (f c) -> b n f t c", c=2)

        with autocast_disabled:
            stft_f32 = rearrange(stft_repr, "b f t c -> b 1 f t c").float()
            stft_complex = torch.view_as_complex(stft_f32.contiguous())
            masks_complex = torch.view_as_complex(masks.float().contiguous()).type(stft_complex.dtype)

            scatter_indices = repeat(
                self.freq_indices,
                "f -> b n f t",
                b=batch,
                n=num_stems,
                t=stft_complex.shape[-1],
            )
            stft_expanded = repeat(stft_complex, "b 1 ... -> b n ...", n=num_stems)
            masks_summed = torch.zeros_like(stft_expanded).scatter_add_(2, scatter_indices, masks_complex)
            denom = repeat(self.num_bands_per_freq.float(), "f -> (f r) 1", r=channels)
            masks_averaged = masks_summed / denom.clamp(min=1e-8)

            out_complex = stft_complex * masks_averaged
            out_complex = rearrange(out_complex, "b n (f s) t -> (b n s) f t", s=self.audio_channels)
            if self.zero_dc:
                out_complex[:, 0] = 0.0
            recon = torch.istft(
                out_complex,
                **self.stft_kwargs,
                window=window,
                length=audio_len,
                return_complex=False,
            )
            recon = rearrange(recon, "(b n s) t -> b n s t", b=batch, n=num_stems, s=self.audio_channels)
        return recon


def build_mel_band_roformer_from_config(cfg: dict[str, Any]) -> MelBandRoformer:
    """根据 YAML 配置字典实例化 ``MelBandRoformer``。"""
    m = cfg.get("model", {}) if isinstance(cfg.get("model"), dict) else {}
    audio_cfg = cfg.get("audio", {}) if isinstance(cfg.get("audio"), dict) else {}
    return MelBandRoformer(
        dim=int(m.get("dim", 384)),
        depth=int(m.get("depth", 6)),
        stereo=bool(m.get("stereo", True)),
        num_stems=int(m.get("num_stems", 1)),
        time_transformer_depth=int(m.get("time_transformer_depth", 1)),
        freq_transformer_depth=int(m.get("freq_transformer_depth", 1)),
        linear_transformer_depth=int(m.get("linear_transformer_depth", 0)),
        num_bands=int(m.get("num_bands", 60)),
        dim_head=int(m.get("dim_head", 64)),
        heads=int(m.get("heads", 8)),
        attn_dropout=float(m.get("attn_dropout", 0.0)),
        ff_dropout=float(m.get("ff_dropout", 0.0)),
        flash_attn=bool(m.get("flash_attn", True)),
        sample_rate=int(m.get("sample_rate", audio_cfg.get("sample_rate", 44100))),
        stft_n_fft=int(m.get("stft_n_fft", audio_cfg.get("n_fft", 2048))),
        stft_hop_length=int(m.get("stft_hop_length", audio_cfg.get("hop_length", 441))),
        stft_win_length=int(m.get("stft_win_length", 2048)),
        stft_normalized=bool(m.get("stft_normalized", False)),
        zero_dc=bool(m.get("zero_dc", True)),
        mask_estimator_depth=int(m.get("mask_estimator_depth", 2)),
        mlp_expansion_factor=int(m.get("mlp_expansion_factor", 4)),
        skip_connection=bool(m.get("skip_connection", False)),
    )
