"""Aria-AMT 词表与序列编解码（适配自 EleutherAI/aria-amt，Apache-2.0）。

词表 ID 严格与上游 ``piano-medium-double-1.0.safetensors`` 对齐（共 3419 项）：
- ``0..4``：特殊符号 ``<S>``, ``<E>``, ``<P>``, ``<U>``, ``<D>``
- ``5..132``：``("prev", 0..127)``
- ``133..260``：``("on", 0..127)``
- ``261..388``：``("off", 0..127)``
- ``389..391``：``("pedal", 0)``, ``("pedal", 1)``, ``("prev", "pedal")``
- ``392..417``：``("vel", 0..125, step=5)``（26 项）
- ``418..3418``：``("onset", 0..30000, step=10)``（3001 项）
"""

from __future__ import annotations

import copy
import random
from typing import Any

from .midi_dict import MidiDict, get_duration_ms

Token = tuple[Any, ...] | str


class AmtTokenizer:
    """Aria-AMT 专用钢琴事件词表编解码器。"""

    def __init__(self) -> None:
        self.name = "amt"
        self.bos_tok: str = "<S>"
        self.eos_tok: str = "<E>"
        self.pad_tok: str = "<P>"
        self.unk_tok: str = "<U>"
        self.dim_tok: str = "<D>"
        self.special_tokens: list[str] = [
            self.bos_tok,
            self.eos_tok,
            self.pad_tok,
            self.unk_tok,
            self.dim_tok,
        ]

        # 与 EleutherAI/aria-amt config/config.json 完全一致
        self.time_step: int = 10
        self.num_steps: int = 3000
        self.onset_time_quantizations: list[int] = [
            i * self.time_step for i in range(self.num_steps + 1)
        ]
        self.max_onset: int = self.onset_time_quantizations[-1]

        self.default_velocity: int = 60
        self.velocity_step: int = 5
        self.velocity_quantizations: list[int] = [
            i * self.velocity_step
            for i in range(int(127 / self.velocity_step) + 1)
        ]
        self.max_velocity: int = self.velocity_quantizations[-1]

        self.prev_tokens: list[Token] = [("prev", i) for i in range(128)]
        self.note_on_tokens: list[Token] = [("on", i) for i in range(128)]
        self.note_off_tokens: list[Token] = [("off", i) for i in range(128)]
        self.pedal_tokens: list[Token] = [
            ("pedal", 0),
            ("pedal", 1),
            ("prev", "pedal"),
        ]
        self.velocity_tokens: list[Token] = [
            ("vel", i) for i in self.velocity_quantizations
        ]
        self.onset_tokens: list[Token] = [
            ("onset", i) for i in self.onset_time_quantizations
        ]

        vocab_list: list[Token] = (
            list(self.special_tokens)
            + self.prev_tokens
            + self.note_on_tokens
            + self.note_off_tokens
            + self.pedal_tokens
            + self.velocity_tokens
            + self.onset_tokens
        )
        self.vocab: tuple[Token, ...] = tuple(vocab_list)
        self.tok_to_id: dict[Token, int] = {
            tok: idx for idx, tok in enumerate(self.vocab)
        }
        self.id_to_tok: dict[int, Token] = {
            idx: tok for idx, tok in enumerate(self.vocab)
        }
        self.vocab_size: int = len(self.vocab)
        self.bos_id: int = self.tok_to_id[self.bos_tok]
        self.eos_id: int = self.tok_to_id[self.eos_tok]
        self.pad_id: int = self.tok_to_id[self.pad_tok]
        self.unk_id: int = self.tok_to_id[self.unk_tok]
        self.pedal_off_id: int = self.tok_to_id[("pedal", 0)]
        self.interval_start_id: int = self.tok_to_id[self.velocity_tokens[0]]
        self.interval_end_id: int = self.tok_to_id[self.onset_tokens[-1]]
        self.onset_20s_id: int = self.tok_to_id[("onset", 20000)]

    @staticmethod
    def _find_closest_int(n: int, sorted_list: list[int]) -> int:
        left, right = 0, len(sorted_list) - 1
        closest = sorted_list[0]
        while left <= right:
            mid = (left + right) // 2
            if abs(sorted_list[mid] - n) < abs(closest - n):
                closest = sorted_list[mid]
            if sorted_list[mid] < n:
                left = mid + 1
            else:
                right = mid - 1
        return closest

    def _quantize_onset(self, time_ms: int) -> int:
        return self._find_closest_int(int(time_ms), self.onset_time_quantizations)

    def _quantize_velocity(self, velocity: int) -> int:
        q = self._find_closest_int(int(velocity), self.velocity_quantizations)
        if q == 0 and velocity != 0:
            return self.velocity_step
        return q

    def encode(self, tokens: list[Token]) -> list[int]:
        return [self.tok_to_id.get(tok, self.unk_id) for tok in tokens]

    def decode(self, ids: list[int]) -> list[Token]:
        return [self.id_to_tok.get(int(i), self.unk_tok) for i in ids]

    def trunc_seq(self, seq: list[Token], seq_len: int) -> list[Token]:
        out = list(seq)
        if len(out) < seq_len:
            out.extend([self.pad_tok] * (seq_len - len(out)))
        return out[:seq_len]

    def tokenize(
        self,
        midi_dict: MidiDict,
        start_ms: int,
        end_ms: int,
        max_pedal_len_ms: int | None = None,
    ) -> list[Token]:
        """将 [start_ms, end_ms] 时间窗内的 MidiDict 编码为 token 序列。"""
        if end_ms - start_ms > self.max_onset:
            raise ValueError(f"时间窗超过上限：{start_ms}..{end_ms}")

        if not midi_dict.pedal_resolved:
            midi_dict.resolve_pedal()
        pedal_intervals = midi_dict._build_pedal_intervals().get(0, [])

        last_msg_ms = -1
        on_off_notes: list[tuple[str, int, int, int | None]] = []
        prev_toks: list[int | str] = []

        for msg in midi_dict.note_msgs:
            pitch = int(msg["data"]["pitch"])
            velocity = int(msg["data"]["velocity"])
            start_tick = int(msg["data"]["start"])
            end_tick = int(msg["data"]["end"])

            note_start_ms = get_duration_ms(
                0, start_tick, midi_dict.tempo_msgs, midi_dict.ticks_per_beat
            )
            note_end_ms = get_duration_ms(
                0, end_tick, midi_dict.tempo_msgs, midi_dict.ticks_per_beat
            )
            if note_end_ms > last_msg_ms:
                last_msg_ms = note_end_ms
            if note_start_ms >= note_end_ms:
                continue

            rel_start_q = self._quantize_onset(note_start_ms - start_ms)
            rel_end_q = self._quantize_onset(note_end_ms - start_ms)
            vel_q = self._quantize_velocity(velocity)

            if note_end_ms <= start_ms or note_start_ms >= end_ms:
                continue
            if note_start_ms < start_ms:
                if pitch not in prev_toks:
                    prev_toks.append(pitch)
                if note_end_ms < end_ms:
                    on_off_notes.append(("off", pitch, rel_end_q, None))
            else:
                if rel_start_q == rel_end_q:
                    continue
                ev_on = ("on", pitch, rel_start_q, vel_q)
                if ev_on in on_off_notes:
                    continue
                on_off_notes.append(ev_on)
                if note_end_ms < end_ms:
                    on_off_notes.append(("off", pitch, rel_end_q, None))

        on_off_pedal: list[tuple[str, int, int, int | None]] = []
        for pedal_on_tick, pedal_off_tick in pedal_intervals:
            pedal_on_ms = get_duration_ms(
                0, pedal_on_tick, midi_dict.tempo_msgs, midi_dict.ticks_per_beat
            )
            pedal_off_ms = get_duration_ms(
                0, pedal_off_tick, midi_dict.tempo_msgs, midi_dict.ticks_per_beat
            )
            if max_pedal_len_ms is not None:
                pedal_off_ms = min(pedal_off_ms, pedal_on_ms + max_pedal_len_ms)

            rel_on_q = self._quantize_onset(pedal_on_ms - start_ms)
            rel_off_q = self._quantize_onset(pedal_off_ms - start_ms)

            if pedal_off_ms <= start_ms or pedal_on_ms >= end_ms:
                continue
            if pedal_on_ms < start_ms <= pedal_off_ms:
                if "pedal" not in prev_toks:
                    prev_toks.append("pedal")
            else:
                on_off_pedal.append(("pedal", 1, rel_on_q, None))

            if start_ms < pedal_off_ms < end_ms:
                on_off_pedal.append(("pedal", 0, rel_off_q, None))

        combined = on_off_notes + on_off_pedal
        combined.sort(
            key=lambda x: (
                x[2],
                0 if x[0] == "pedal" else 1 if x[0] == "off" else 2,
            )
        )
        random.shuffle(prev_toks)

        tokenized_seq: list[Token] = []
        for ev_type, val, onset, vel in combined:
            if ev_type == "on":
                tokenized_seq.append(("on", val))
                tokenized_seq.append(("onset", onset))
                tokenized_seq.append(("vel", vel))
            elif ev_type == "off":
                tokenized_seq.append(("off", val))
                tokenized_seq.append(("onset", onset))
            elif ev_type == "pedal":
                tokenized_seq.append(("pedal", val))
                tokenized_seq.append(("onset", onset))

        prefix: list[Token] = [("prev", p) for p in prev_toks]
        if last_msg_ms < end_ms:
            return prefix + [self.bos_tok] + tokenized_seq + [self.eos_tok]
        return prefix + [self.bos_tok] + tokenized_seq

    def detokenize(
        self,
        tokenized_seq: list[Token],
        len_ms: int,
        return_unclosed_notes: bool = False,
    ) -> MidiDict | tuple[MidiDict, list[int]]:
        """将 Aria-AMT token 序列还原为 MidiDict（1 tick = 1 ms）。"""
        if len_ms <= 0:
            raise ValueError("len_ms 必须为正整数")
        ticks_per_beat = 500
        tempo = 500000

        seq = copy.deepcopy(tokenized_seq)
        if self.eos_tok in seq:
            seq = seq[: seq.index(self.eos_tok)]
        if self.pad_tok in seq:
            seq = seq[: seq.index(self.pad_tok)]

        pedal_msgs: list[dict[str, Any]] = []
        note_msgs: list[dict[str, Any]] = []
        tempo_msgs = [{"type": "tempo", "data": tempo, "tick": 0}]
        instrument_msgs = [
            {"type": "instrument", "data": 0, "tick": 0, "channel": 0}
        ]

        notes_to_close: dict[int, tuple[int, int]] = {}
        bos_idx = -1
        for idx, tok in enumerate(seq):
            if tok == self.bos_tok:
                bos_idx = idx
                break
            if isinstance(tok, tuple) and tok[0] == "prev":
                if tok[1] == "pedal":
                    pedal_msgs.append(
                        {"type": "pedal", "data": 1, "tick": 0, "channel": 0}
                    )
                elif isinstance(tok[1], int):
                    notes_to_close[tok[1]] = (0, self.default_velocity)
            else:
                raise ValueError(f"非法前缀 token（位置 {idx}）：{tok}")

        if bos_idx < 0:
            midi_dict = MidiDict([], tempo_msgs, pedal_msgs, instrument_msgs, [], ticks_per_beat)
            return (midi_dict, []) if return_unclosed_notes else midi_dict

        body = seq[bos_idx + 1 :]
        for tok_1, tok_2, tok_3 in zip(
            body,
            body[1:] + [(None, None)],
            body[2:] + [(None, None), (None, None)],
        ):
            if not isinstance(tok_1, tuple) or len(tok_1) != 2:
                continue
            tok_1_type, tok_1_data = tok_1
            tok_2_type, tok_2_data = (
                tok_2 if isinstance(tok_2, tuple) and len(tok_2) == 2 else (None, None)
            )
            tok_3_type, tok_3_data = (
                tok_3 if isinstance(tok_3, tuple) and len(tok_3) == 2 else (None, None)
            )

            if tok_1_type == "prev":
                continue
            if tok_1_type == "pedal":
                if tok_2_type != "onset":
                    continue
                pedal_msgs.append(
                    {
                        "type": "pedal",
                        "data": int(tok_1_data),
                        "tick": int(tok_2_data),
                        "channel": 0,
                    }
                )
            elif tok_1_type == "on":
                if tok_2_type != "onset":
                    continue
                pitch_i = int(tok_1_data)
                start_i = int(tok_2_data)
                vel_i = int(tok_3_data) if tok_3_type == "vel" else 64
                prev_open = notes_to_close.pop(pitch_i, None)
                if prev_open is not None:
                    p_start, p_vel = prev_open
                    if start_i > p_start:
                        p_end = min(start_i, p_start + 5000)
                        note_msgs.append(
                            {
                                "type": "note",
                                "data": {
                                    "pitch": pitch_i,
                                    "start": p_start,
                                    "end": p_end,
                                    "velocity": p_vel,
                                },
                                "tick": p_start,
                                "channel": 0,
                            }
                        )
                notes_to_close[pitch_i] = (start_i, vel_i)
            elif tok_1_type == "off":
                if tok_2_type != "onset":
                    continue
                pending = notes_to_close.pop(int(tok_1_data), None)
                if pending is None:
                    continue
                start_tick, velocity = pending
                end_tick = int(tok_2_data)
                if end_tick - start_tick > 5000:
                    end_tick = start_tick + 5000
                if end_tick > start_tick:
                    note_msgs.append(
                        {
                            "type": "note",
                            "data": {
                                "pitch": int(tok_1_data),
                                "start": start_tick,
                                "end": end_tick,
                                "velocity": velocity,
                            },
                            "tick": start_tick,
                            "channel": 0,
                        }
                    )

        for pitch, (start_tick, velocity) in notes_to_close.items():
            end_tick = min(len_ms, start_tick + 5000)
            if end_tick > start_tick:
                note_msgs.append(
                    {
                        "type": "note",
                        "data": {
                            "pitch": pitch,
                            "start": start_tick,
                            "end": end_tick,
                            "velocity": velocity,
                        },
                        "tick": start_tick,
                        "channel": 0,
                    }
                )

        midi_dict = MidiDict(
            meta_msgs=[],
            tempo_msgs=tempo_msgs,
            pedal_msgs=pedal_msgs,
            instrument_msgs=instrument_msgs,
            note_msgs=note_msgs,
            ticks_per_beat=ticks_per_beat,
            metadata={},
        )
        if return_unclosed_notes:
            return midi_dict, list(notes_to_close.keys())
        return midi_dict
