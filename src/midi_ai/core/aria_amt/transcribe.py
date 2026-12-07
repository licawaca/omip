"""Aria-AMT 进程内单曲转写推理管线（兼容 CUDA BF16/FP32 与 CPU FP32）。

适配自 EleutherAI/aria-amt ``amt/inference/transcribe.py``（Apache-2.0），
移除了多进程队列、日志文件落盘与强制 CUDA 假设，增加实时进度回调与取消检查。
"""

from __future__ import annotations

import copy
import random
from contextlib import nullcontext
from typing import Callable

import mido
import numpy as np
import torch

from ...exceptions import TaskCancelled
from ...logging_setup import get_logger
from .audio import AriaAudioTransform, SAMPLE_RATE, STRIDE_FACTOR, slice_audio_segments
from .model import AmtEncoderDecoder
from .tokenizer import AmtTokenizer, Token

log = get_logger("aria_amt")

MAX_BLOCK_LEN = 4096
LEN_MS = 30000
CHUNK_LEN_MS = LEN_MS // STRIDE_FACTOR  # 10000 ms

ProgressCb = Callable[[float, str], None]
CancelCb = Callable[[], bool]


def _recalculate_tok_ids(
    logits: torch.Tensor,
    tok_ids: torch.Tensor,
    *,
    vel_range: tuple[int, int] = (392, 417),
    onset_range: tuple[int, int] = (418, 3418),
    interval_start_id: int | None = None,
    interval_end_id: int | None = None,
) -> torch.Tensor:
    """对力度与起止时刻 token 分别做各自连续区间内的邻域 ±2 期望平滑（绝不跨越 token 类型边界）。"""
    probs = torch.softmax(logits.float(), dim=-1)
    vocab_size = probs.size(1)
    col_indices = torch.arange(vocab_size, device=probs.device).unsqueeze(0)

    if interval_start_id is not None and interval_end_id is not None and (
        (interval_start_id, interval_end_id) != (392, 3418)
    ):
        ranges = ((interval_start_id, interval_end_id),)
    else:
        ranges = (vel_range, onset_range)

    tok_ids_expanded = tok_ids.unsqueeze(1)
    beam_mask = (col_indices <= tok_ids_expanded + 2) & (col_indices >= tok_ids_expanded - 2)

    valid_interval = torch.zeros_like(probs, dtype=torch.bool)
    in_any_interval = torch.zeros_like(tok_ids, dtype=torch.bool)
    for lo, hi in ranges:
        in_rng_tok = (tok_ids >= lo) & (tok_ids <= hi)
        in_any_interval |= in_rng_tok
        rng_cols = (col_indices >= lo) & (col_indices <= hi)
        valid_interval |= in_rng_tok.unsqueeze(1) & rng_cols

    tok_id_mask = torch.zeros_like(probs, dtype=torch.bool)
    tok_id_mask.scatter_(1, tok_ids_expanded, True)

    combined_mask = (valid_interval & beam_mask) | tok_id_mask
    masked_probs = probs.masked_fill(~combined_mask, 0.0)
    weighted = masked_probs * col_indices.float()
    expected = (weighted.sum(dim=1) / (masked_probs.sum(dim=1) + 1e-9)).round().to(torch.long)
    return torch.where(in_any_interval, expected, tok_ids)


def _update_seq_end_idxs_(
    next_tok_ids: torch.Tensor,
    seq: torch.Tensor,
    eos_idxs: torch.Tensor,
    prefix_lens: torch.Tensor,
    idx: int,
    *,
    eos_id: int,
    onset_20s_id: int,
) -> None:
    eos_mask = (next_tok_ids == eos_id) & (eos_idxs > idx)
    eos_idxs[eos_mask] = idx

    offset_mask = (next_tok_ids >= onset_20s_id) & (eos_idxs > idx)
    eos_idxs[offset_mask] = max(0, idx - 2)

    insert_mask = (prefix_lens <= idx) & (eos_idxs >= idx)
    seq[insert_mask, idx] = next_tok_ids[insert_mask]


def _shift_onset(seq: list[Token], shift_ms: int) -> list[Token]:
    res: list[Token] = []
    for tok in seq:
        if isinstance(tok, tuple) and len(tok) == 2 and tok[0] == "onset":
            res.append(("onset", int(tok[1]) + shift_ms))
        else:
            res.append(tok)
    return res


def _truncate_seq(
    seq: list[Token],
    start_ms: int,
    end_ms: int,
    tokenizer: AmtTokenizer,
) -> list[Token]:
    if start_ms == end_ms:
        _mid_dict, unclosed_notes = tokenizer.detokenize(
            seq, start_ms, return_unclosed_notes=True
        )
        random.shuffle(unclosed_notes)
        return [("prev", p) for p in unclosed_notes] + [tokenizer.bos_tok]

    mid_dict = tokenizer.detokenize(seq, LEN_MS)
    if not mid_dict.note_msgs:
        return [tokenizer.bos_tok]
    res = tokenizer.tokenize(mid_dict, start_ms, end_ms - 1)
    if res and res[-1] == tokenizer.eos_tok:
        res.pop()
    return res


def _get_silent_intervals(wav: torch.Tensor) -> list[tuple[int, int]]:
    frame_len = 2048
    hop_len = 512
    min_window_s = 5
    min_window_steps = (SAMPLE_RATE // hop_len) * min_window_s + 1
    ms_per_hop = int((hop_len * 1e3) / SAMPLE_RATE)

    arr = np.asarray(wav.detach().cpu().numpy(), dtype=np.float32).reshape(-1)
    if arr.size == 0 or float(np.max(np.abs(arr))) <= 1e-7:
        return [(0, LEN_MS)]

    # 纯 NumPy 居中分帧计算每帧均方功率（等价 librosa.effects._signal_to_frame_nonsilent），
    # 避免推理阶段再导入 librosa / numba 抢锁。
    pad = frame_len // 2
    padded = np.pad(arr, (pad, pad), mode="constant")
    if padded.size < frame_len:
        return [(0, LEN_MS)]
    frames = np.lib.stride_tricks.sliding_window_view(padded, frame_len)[::hop_len]
    mse = np.mean(np.square(frames, dtype=np.float32), axis=1, dtype=np.float64)
    ref_pow = float(np.max(mse))
    if ref_pow <= 1e-14:
        return [(0, LEN_MS)]
    amin = 1e-12
    abs_db = 10.0 * np.log10(np.maximum(mse, amin))
    rel_db = abs_db - 10.0 * np.log10(max(ref_pow, amin))
    # 双重静音判定：仅当帧能量同时低于窗口相对峰值 -52 dB 且绝对电平低于 -62 dBFS 时判为静音，
    # 防止强弱高动态段落中真实 ppp 弱音被当成静音删除。
    is_silent = (rel_db <= -52.0) & (abs_db <= -62.0)
    non_silent = ~is_silent

    non_silent = np.concatenate(([True], non_silent, [True]))
    edges = np.diff(non_silent.astype(int))
    starts = np.where(edges == -1)[0]
    ends = np.where(edges == 1)[0]
    lengths = ends - starts
    valid = lengths > min_window_steps
    return [
        (int(start * ms_per_hop), int((end - 1) * ms_per_hop))
        for start, end, ok in zip(starts, ends, valid)
        if ok
    ]


def _process_silent_intervals(
    seq: list[Token],
    intervals: list[tuple[int, int]],
    tokenizer: AmtTokenizer,
    *,
    prefix_len: int = 0,
) -> tuple[list[Token], int]:
    if not intervals:
        return seq, prefix_len

    def adjust_onset(onset: int) -> tuple[int, bool]:
        for start, end in intervals:
            if start <= onset <= end:
                return start, True
        return onset, False

    res: list[Token] = []
    new_prefix_len = 0
    active_notes: dict[int | str, bool] = {pitch: False for pitch in range(128)}
    active_notes["pedal"] = False

    for idx_tok, (tok_1, tok_2, tok_3) in enumerate(
        zip(
            seq,
            seq[1:] + [tokenizer.pad_tok],
            seq[2:] + [tokenizer.pad_tok, tokenizer.pad_tok],
        )
    ):
        if idx_tok == prefix_len:
            new_prefix_len = len(res)
        if not isinstance(tok_1, tuple):
            res.append(tok_1)
            continue
        if tok_1[0] == "prev":
            res.append(tok_1)
            active_notes[tok_1[1]] = True
            continue
        if tok_1[0] in {"onset", "vel"}:
            continue

        if tok_1[0] == "pedal":
            note_type = "on" if tok_1[1] == 1 else "off"
            note_val: int | str = "pedal"
        elif tok_1[0] in {"on", "off"}:
            note_type = str(tok_1[0])
            note_val = int(tok_1[1])
        else:
            continue

        if note_type == "on":
            if not isinstance(tok_2, tuple) or tok_2[0] != "onset":
                continue
            if note_val != "pedal" and (not isinstance(tok_3, tuple) or tok_3[0] != "vel"):
                continue
            if active_notes.get(note_val, False):
                continue
            onset = int(tok_2[1])
            _adj, in_silent = adjust_onset(onset)
            if in_silent:
                continue
            active_notes[note_val] = True
            res.append(tok_1)
            res.append(tok_2)
            if note_val != "pedal":
                res.append(tok_3)
        elif note_type == "off":
            if not isinstance(tok_2, tuple) or tok_2[0] != "onset":
                continue
            if not active_notes.get(note_val, False):
                continue
            offset = int(tok_2[1])
            offset_adj, _in_sil = adjust_onset(offset)
            res.append(tok_1)
            res.append(("onset", tokenizer._quantize_onset(offset_adj)))
            active_notes[note_val] = False

    if prefix_len >= len(seq):
        new_prefix_len = len(res)
    return res, new_prefix_len


def _decode_single_segment_with_status(
    audio_seg: torch.Tensor,
    prefix: list[Token],
    model: AmtEncoderDecoder,
    audio_transform: AriaAudioTransform,
    tokenizer: AmtTokenizer,
    *,
    device: torch.device,
    cache_dtype: torch.dtype,
    max_tokens: int = MAX_BLOCK_LEN,
    cancel_cb: CancelCb | None = None,
) -> tuple[list[Token], bool]:
    from ..gpu import gpu_autocast, gpu_bf16_supported, is_gpu_device  # noqa: PLC0415

    use_bf16 = is_gpu_device(device) and cache_dtype == torch.bfloat16
    autocast_ctx = (
        gpu_autocast(device, dtype=torch.bfloat16) if use_bf16 else nullcontext()
    )

    with torch.inference_mode(), autocast_ctx:
        # 每次编码前重置 KV Cache，保证跨片段零残留
        model.decoder.setup_cache(
            batch_size=1,
            max_seq_len=max_tokens,
            max_audio_len=model.dims.n_audio_ctx,
            dtype=cache_dtype,
            device=device,
        )

        wav_batch = audio_seg.unsqueeze(0).to(device=device, dtype=torch.float32)
        log_mels = audio_transform.log_mel(wav_batch)
        if use_bf16:
            log_mels = log_mels.to(torch.bfloat16)
        audio_features = model.encoder(log_mels)

        prefix_len = min(len(prefix), max_tokens - 1)
        prefix_lens = torch.tensor([prefix_len], dtype=torch.int, device=device)
        padded_prefix = tokenizer.trunc_seq(prefix[:prefix_len], max_tokens)
        seq = torch.tensor(
            [tokenizer.encode(padded_prefix)], dtype=torch.long, device=device
        )
        eos_idxs = torch.tensor([max_tokens], dtype=torch.int, device=device)

        empty_xa_pos = torch.empty((0,), device=device, dtype=torch.long)
        full_xa_pos = torch.arange(
            0, audio_features.shape[1], device=device, dtype=torch.long
        )
        for idx in range(prefix_len, max_tokens - 1):
            if cancel_cb is not None and (idx & 15) == 0 and cancel_cb():
                raise TaskCancelled("用户取消转写")

            if idx == prefix_len:
                logits = model.decoder(
                    x=seq[:, :idx],
                    xa=audio_features,
                    x_input_pos=torch.arange(0, idx, device=device, dtype=torch.long),
                    xa_input_pos=full_xa_pos,
                )[:, -1]
            else:
                step_ctx = (
                    torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
                    if device.type == "cuda"
                    else nullcontext()
                )
                with step_ctx:
                    logits = model.decoder(
                        x=seq[:, idx - 1 : idx],
                        xa=audio_features,
                        x_input_pos=torch.tensor([idx - 1], device=device, dtype=torch.long),
                        xa_input_pos=empty_xa_pos,
                    )[:, -1]

            if torch.isnan(logits).any():
                raise RuntimeError("Aria-AMT 推理输出包含 NaN")

            logits = logits.float()
            logits[:, tokenizer.pedal_off_id] *= 1.05
            next_tok_ids = torch.argmax(logits, dim=-1)
            vel_range = (
                int(tokenizer.tok_to_id[("vel", 0)]),
                int(tokenizer.tok_to_id[("vel", 125)]),
            )
            onset_range = (
                int(tokenizer.tok_to_id[("onset", 0)]),
                int(tokenizer.interval_end_id),
            )
            next_tok_ids = _recalculate_tok_ids(
                logits=logits,
                tok_ids=next_tok_ids,
                vel_range=vel_range,
                onset_range=onset_range,
            )
            _update_seq_end_idxs_(
                next_tok_ids=next_tok_ids,
                seq=seq,
                eos_idxs=eos_idxs,
                prefix_lens=prefix_lens,
                idx=idx,
                eos_id=tokenizer.eos_id,
                onset_20s_id=tokenizer.onset_20s_id,
            )

            if int(eos_idxs[0].item()) <= idx:
                break

        eos_at = int(eos_idxs[0].item())
        hit_limit = eos_at >= max_tokens
        end_pos = max_tokens - 1 if hit_limit else min(eos_at + 1, max_tokens)
        return tokenizer.decode(seq[0, :end_pos].tolist()), hit_limit


def _decode_single_segment(
    audio_seg: torch.Tensor,
    prefix: list[Token],
    model: AmtEncoderDecoder,
    audio_transform: AriaAudioTransform,
    tokenizer: AmtTokenizer,
    *,
    device: torch.device,
    cache_dtype: torch.dtype,
    max_tokens: int = MAX_BLOCK_LEN,
    cancel_cb: CancelCb | None = None,
) -> list[Token]:
    tokens, _hit_limit = _decode_single_segment_with_status(
        audio_seg,
        prefix,
        model,
        audio_transform,
        tokenizer,
        device=device,
        cache_dtype=cache_dtype,
        max_tokens=max_tokens,
        cancel_cb=cancel_cb,
    )
    return tokens


def _normalize_mono_tensor(wav: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(wav, np.ndarray):
        arr = np.asarray(wav, dtype=np.float32)
        if arr.ndim > 2:
            raise ValueError(f"不支持超过 2 维的音频数组：{arr.shape}")
        if arr.ndim == 2:
            axis = 0 if (arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]) else 1
            arr = arr.mean(axis=axis)
        return torch.from_numpy(np.ascontiguousarray(arr))
    tensor = wav.detach().to(dtype=torch.float32, device="cpu")
    if tensor.ndim > 2:
        raise ValueError(f"不支持超过 2 维的音频张量：{tuple(tensor.shape)}")
    if tensor.ndim == 2:
        dim = 0 if (tensor.shape[0] <= 8 and tensor.shape[1] > tensor.shape[0]) else -1
        tensor = tensor.mean(dim=dim)
    return tensor.contiguous()


def _find_safe_cutoff_ms(
    seq: list[Token],
    *,
    min_ms: int = 2000,
    max_ms: int = 15000,
) -> int:
    """在撞 MAX_BLOCK_LEN 上限时寻找最后一个安全的完整事件时间点（ms）。"""
    onsets: list[int] = []
    closed_onsets: list[int] = []
    for idx_t, tok in enumerate(seq):
        if not isinstance(tok, tuple) or len(tok) != 2:
            continue
        if tok[0] == "onset":
            t_ms = int(tok[1])
            if min_ms <= t_ms <= max_ms:
                onsets.append(t_ms)
                prev_tok = seq[idx_t - 1] if idx_t > 0 else None
                if isinstance(prev_tok, tuple) and prev_tok[0] in ("off", "pedal"):
                    closed_onsets.append(t_ms)
    if closed_onsets:
        return closed_onsets[-1]
    if len(onsets) >= 2:
        return onsets[-2]
    if onsets:
        return onsets[-1]
    return max(min_ms, min(max_ms, 10000))


def _filter_tokens_before_ms(tokens: list[Token], limit_ms: int, tokenizer: AmtTokenizer) -> list[Token]:
    """仅保留完整且时间戳严格小于 limit_ms 的事件 token（用于撞上限安全回退）。"""
    out: list[Token] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if not isinstance(tok, tuple):
            if tok not in (tokenizer.bos_tok, tokenizer.eos_tok, tokenizer.pad_tok):
                out.append(tok)
            i += 1
            continue
        kind = tok[0]
        if kind == "prev":
            out.append(tok)
            i += 1
            continue
        if kind in ("on", "off", "pedal"):
            if i + 1 < n and isinstance(tokens[i + 1], tuple) and tokens[i + 1][0] == "onset":
                t_ms = int(tokens[i + 1][1])
                if kind == "on":
                    if t_ms >= limit_ms:
                        break
                    if i + 2 < n and isinstance(tokens[i + 2], tuple) and tokens[i + 2][0] == "vel":
                        out.extend((tok, tokens[i + 1], tokens[i + 2]))
                        i += 3
                        continue
                    break
                if t_ms > limit_ms:
                    break
                out.extend((tok, tokens[i + 1]))
                i += 2
                continue
            break
        i += 1
    return out


def _empty_piano_midi() -> mido.MidiFile:
    mid = mido.MidiFile(type=0, ticks_per_beat=500)
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    track.append(mido.Message("program_change", program=0, channel=0, time=0))
    track.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(track)
    return mid


def transcribe_waveform(
    wav: np.ndarray | torch.Tensor,
    model: AmtEncoderDecoder,
    *,
    tokenizer: AmtTokenizer | None = None,
    audio_transform: AriaAudioTransform | None = None,
    progress_cb: ProgressCb | None = None,
    cancel_cb: CancelCb | None = None,
    max_tokens_per_chunk: int = MAX_BLOCK_LEN,
) -> mido.MidiFile:
    """将 16 kHz 单声道波形转写为 mido.MidiFile（物理键长 + CC64 延音踏板）。"""
    from .audio import N_SAMPLES  # noqa: PLC0415

    tok = tokenizer or AmtTokenizer()
    device = model.device
    transform = (audio_transform or AriaAudioTransform()).to(device)
    transform.eval()

    from ..gpu import gpu_bf16_supported, is_gpu_device  # noqa: PLC0415

    if is_gpu_device(device) and gpu_bf16_supported(device):
        cache_dtype = torch.bfloat16
    else:
        cache_dtype = torch.float32

    mono = _normalize_mono_tensor(wav)
    total_samples = int(mono.shape[0])
    if total_samples == 0:
        return _empty_piano_midi()
    audio_len_ms = max(1, int(round(total_samples * 1000.0 / SAMPLE_RATE)))

    seq: list[Token] = [tok.bos_tok]
    concat_seq: list[Token] = [tok.bos_tok]
    cursor_ms = 0
    prev_carried_ms = 0
    max_iters = max(16, (audio_len_ms // 1000) + 32)

    try:
        for seg_idx in range(max_iters):
            if cancel_cb is not None and cancel_cb():
                raise TaskCancelled("用户取消转写")
            cursor_samples = int(round(cursor_ms * SAMPLE_RATE / 1000.0))
            if cursor_samples >= total_samples:
                break

            if progress_cb is not None:
                frac = min(1.0, cursor_ms / max(1, audio_len_ms))
                progress_cb(
                    0.08 + 0.84 * frac,
                    f"Aria-AMT 转写中 {cursor_ms / 1000:.0f}s / {audio_len_ms / 1000:.0f}s",
                )

            curr_seg = mono[cursor_samples : cursor_samples + N_SAMPLES]
            if curr_seg.shape[0] < N_SAMPLES:
                curr_seg = torch.nn.functional.pad(
                    curr_seg, (0, N_SAMPLES - int(curr_seg.shape[0])), value=0.0
                )

            init_idx = len(seq)
            silent_intervals = _get_silent_intervals(curr_seg)
            input_seq = copy.deepcopy(seq)

            seq, hit_limit = _decode_single_segment_with_status(
                curr_seg,
                seq,
                model,
                transform,
                tok,
                device=device,
                cache_dtype=cache_dtype,
                max_tokens=max_tokens_per_chunk,
                cancel_cb=cancel_cb,
            )

            seq_adj, new_init_idx = _process_silent_intervals(
                seq, silent_intervals, tok, prefix_len=init_idx
            )
            eff_init_idx = init_idx
            if len(seq_adj) < len(seq) - 15:
                log.debug(
                    "Aria-AMT 第 %d 段静音区间裁剪：%d -> %d tokens",
                    seg_idx,
                    len(seq),
                    len(seq_adj),
                )
                seq = seq_adj
                eff_init_idx = new_init_idx

            while seq and seq[-1] in (tok.eos_tok, tok.pad_tok):
                seq = seq[:-1]

            remaining_ms = (total_samples - cursor_samples) * 1000.0 / SAMPLE_RATE
            if hit_limit:
                # 动态推进游标：仅提交最后一个安全完整时间点之前的 token，清空历史 prefix 防止反复撞 4096 上限
                safe_ms = _find_safe_cutoff_ms(
                    seq,
                    min_ms=max(2000, prev_carried_ms + 500),
                    max_ms=15000,
                )
                log.warning(
                    "Aria-AMT 第 %d 段触及 %d token 上限（cursor=%dms），动态截断推进至 +%dms",
                    seg_idx,
                    max_tokens_per_chunk,
                    cursor_ms,
                    safe_ms,
                )
                tail_tokens = _filter_tokens_before_ms(seq[eff_init_idx:], safe_ms, tok)
                concat_seq += _shift_onset(tail_tokens, cursor_ms)
                try:
                    safe_seq = [tok.bos_tok] + _filter_tokens_before_ms(seq, safe_ms, tok)
                    next_seq = _truncate_seq(safe_seq, safe_ms, safe_ms, tok)
                except Exception:  # noqa: BLE001
                    next_seq = [tok.bos_tok]
                max_prefix = max(16, max_tokens_per_chunk // 4)
                if len(next_seq) > max_prefix:
                    next_seq = [tok.bos_tok]
                seq = [tok.bos_tok] if not next_seq else next_seq
                cursor_ms += safe_ms
                prev_carried_ms = 0
                continue

            tail_tokens = [
                t for t in seq[eff_init_idx:] if t not in (tok.eos_tok, tok.pad_tok)
            ]
            concat_seq += _shift_onset(tail_tokens, cursor_ms)

            if remaining_ms <= (LEN_MS - CHUNK_LEN_MS):
                break

            try:
                next_seq = _truncate_seq(seq, CHUNK_LEN_MS, LEN_MS - CHUNK_LEN_MS, tok)
            except Exception as exc:  # noqa: BLE001
                log.debug("Aria-AMT 第 %d 段衔接恢复：%s", seg_idx, exc)
                try:
                    next_seq = _truncate_seq(input_seq, CHUNK_LEN_MS - 2, CHUNK_LEN_MS, tok)
                except Exception:  # noqa: BLE001
                    next_seq = [tok.bos_tok]

            seq = [tok.bos_tok] if len(next_seq) <= 1 else next_seq
            cursor_ms += CHUNK_LEN_MS
            prev_carried_ms = CHUNK_LEN_MS
    finally:
        model.decoder.clear_cache()

    last_onset = 0
    for item in reversed(concat_seq):
        if isinstance(item, tuple) and len(item) == 2 and item[0] == "onset":
            last_onset = int(item[1])
            break

    has_note_on = any(isinstance(t, tuple) and t[0] == "on" for t in concat_seq)
    if len(concat_seq) < 4 or not has_note_on:
        return _empty_piano_midi()

    len_ms = max(last_onset, audio_len_ms, 1)
    mid_dict = tok.detokenize(concat_seq, len_ms=len_ms)
    mid_dict.remove_redundant_pedals()
    # 默认不调用 resolve_pedal()：保持物理键长与真实 CC64 延音踏板事件分离输出
    return mid_dict.to_midi()
