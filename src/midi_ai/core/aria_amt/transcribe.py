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
    interval_start_id: int,
    interval_end_id: int,
) -> torch.Tensor:
    """对力度与起止时刻 token 做邻域 ±2 期望平滑（与上游逻辑一致，不限定 CUDA）。"""
    probs = torch.softmax(logits.float(), dim=-1)
    vocab_size = probs.size(1)
    col_indices = torch.arange(vocab_size, device=probs.device).unsqueeze(0)
    interval_mask = (col_indices >= interval_start_id) & (col_indices <= interval_end_id)

    tok_ids_expanded = tok_ids.unsqueeze(1)
    beam_mask = (col_indices <= tok_ids_expanded + 2) & (col_indices >= tok_ids_expanded - 2)

    tok_id_mask = torch.zeros_like(probs, dtype=torch.bool)
    tok_id_mask.scatter_(1, tok_ids_expanded, True)

    combined_mask = (interval_mask & beam_mask) | tok_id_mask
    probs = probs.masked_fill(~combined_mask, 0.0)

    weighted = probs * col_indices.float()
    expected = weighted.sum(dim=1) / (probs.sum(dim=1) + 1e-9)
    return expected.round().to(torch.long)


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
    from librosa.effects import _signal_to_frame_nonsilent  # noqa: PLC0415

    frame_len = 2048
    hop_len = 512
    min_window_s = 5
    min_window_steps = (SAMPLE_RATE // hop_len) * min_window_s + 1
    ms_per_hop = int((hop_len * 1e3) / SAMPLE_RATE)

    arr = wav.detach().cpu().numpy()
    if float(np.max(np.abs(arr))) <= 1e-7:
        return [(0, LEN_MS)]

    non_silent = _signal_to_frame_nonsilent(
        arr,
        frame_length=frame_len,
        hop_length=hop_len,
        top_db=45,
        ref=np.max,
    )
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
) -> list[Token]:
    if not intervals:
        return seq

    def adjust_onset(onset: int) -> int:
        for start, end in intervals:
            if start <= onset <= end:
                return start
        return onset

    res: list[Token] = []
    active_notes: dict[int | str, bool] = {pitch: False for pitch in range(128)}
    active_notes["pedal"] = False

    for tok_1, tok_2, tok_3 in zip(
        seq,
        seq[1:] + [tokenizer.pad_tok],
        seq[2:] + [tokenizer.pad_tok, tokenizer.pad_tok],
    ):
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
            if not isinstance(tok_2, tuple):
                continue
            if note_val != "pedal" and not isinstance(tok_3, tuple):
                continue
            if active_notes.get(note_val, False):
                continue
            onset = int(tok_2[1])
            if onset != adjust_onset(onset):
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
            offset_adj = adjust_onset(offset)
            res.append(tok_1)
            res.append(("onset", tokenizer._quantize_onset(offset_adj)))
            active_notes[note_val] = False

    return res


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
    use_bf16 = device.type == "cuda" and cache_dtype == torch.bfloat16
    autocast_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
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
            next_tok_ids = _recalculate_tok_ids(
                logits=logits,
                tok_ids=next_tok_ids,
                interval_start_id=tokenizer.interval_start_id,
                interval_end_id=tokenizer.interval_end_id,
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

        end_pos = min(int(eos_idxs[0].item()) + 1, max_tokens)
        return tokenizer.decode(seq[0, :end_pos].tolist())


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
    """将 16 kHz 单声道波形转写为 mido.MidiFile。"""
    tok = tokenizer or AmtTokenizer()
    device = model.device
    transform = (audio_transform or AriaAudioTransform()).to(device)
    transform.eval()

    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        cache_dtype = torch.bfloat16
    else:
        cache_dtype = torch.float32

    segments = slice_audio_segments(wav, stride_factor=STRIDE_FACTOR, pad_last=True)
    if not segments:
        return _empty_piano_midi()

    seq: list[Token] = [tok.bos_tok]
    concat_seq: list[Token] = [tok.bos_tok]
    total_segs = len(segments)

    try:
        for seg_idx, curr_seg in enumerate(segments):
            if cancel_cb is not None and cancel_cb():
                raise TaskCancelled("用户取消转写")
            if progress_cb is not None:
                frac = seg_idx / max(1, total_segs)
                progress_cb(
                    0.08 + 0.84 * frac,
                    f"Aria-AMT 转写中 {seg_idx + 1}/{total_segs} 段",
                )

            init_idx = len(seq)
            silent_intervals = _get_silent_intervals(curr_seg)
            input_seq = copy.deepcopy(seq)

            seq = _decode_single_segment(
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

            seq_adj = _process_silent_intervals(seq, silent_intervals, tok)
            if len(seq_adj) < len(seq) - 15:
                log.debug(
                    "Aria-AMT 第 %d 段静音区间裁剪：%d -> %d tokens",
                    seg_idx,
                    len(seq),
                    len(seq_adj),
                )
                seq = seq_adj

            try:
                next_seq = _truncate_seq(seq, CHUNK_LEN_MS, LEN_MS - CHUNK_LEN_MS, tok)
            except Exception as exc:  # noqa: BLE001
                log.debug("Aria-AMT 第 %d 段衔接恢复：%s", seg_idx, exc)
                try:
                    seq = _truncate_seq(input_seq, CHUNK_LEN_MS - 2, CHUNK_LEN_MS, tok)
                except Exception:  # noqa: BLE001
                    seq = [tok.bos_tok]
            else:
                if seq and seq[-1] == tok.eos_tok:
                    seq = seq[:-1]
                concat_seq += _shift_onset(seq[init_idx:], seg_idx * CHUNK_LEN_MS)
                seq = [tok.bos_tok] if len(next_seq) <= 1 else next_seq
    finally:
        model.decoder.clear_cache()

    last_onset = 0
    for item in reversed(concat_seq):
        if isinstance(item, tuple) and len(item) == 2 and item[0] == "onset":
            last_onset = int(item[1])
            break

    if len(concat_seq) < 4 or last_onset <= 0:
        return _empty_piano_midi()

    mid_dict = tok.detokenize(concat_seq, len_ms=last_onset)
    mid_dict.remove_redundant_pedals()
    return mid_dict.to_midi()
