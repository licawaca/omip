"""轻量 MidiDict 实现（适配自 EleutherAI/aria-utils，Apache-2.0）。

仅保留 Aria-AMT 推理与分块拼接所需的最小集合：
``MidiDict``、``get_duration_ms``、``resolve_pedal``、``resolve_overlaps``、
``remove_redundant_pedals`` 与 ``dict_to_midi``。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import mido
from mido import tick2second


def get_duration_ms(
    start_tick: int,
    end_tick: int,
    tempo_msgs: list[dict[str, Any]],
    ticks_per_beat: int,
) -> int:
    """计算 start_tick 到 end_tick 之间经过的毫秒数。"""
    idx = 0
    for next_idx, msg in enumerate(tempo_msgs):
        if msg["tick"] > start_tick:
            break
        idx = next_idx

    duration = 0.0
    curr_tick = start_tick
    curr_tempo = tempo_msgs[idx]["data"]

    for curr_msg, next_msg in zip(tempo_msgs[idx:], tempo_msgs[idx + 1 :]):
        curr_tempo = curr_msg["data"]
        if end_tick < next_msg["tick"]:
            delta_tick = end_tick - curr_tick
        else:
            delta_tick = next_msg["tick"] - curr_tick
        duration += tick2second(
            tick=delta_tick,
            tempo=curr_tempo,
            ticks_per_beat=ticks_per_beat,
        )
        if end_tick < next_msg["tick"]:
            break
        curr_tick = next_msg["tick"]

    if end_tick > tempo_msgs[-1]["tick"]:
        curr_tempo = tempo_msgs[-1]["data"]
        delta_tick = end_tick - curr_tick
        duration += tick2second(
            tick=delta_tick,
            tempo=curr_tempo,
            ticks_per_beat=ticks_per_beat,
        )

    return round(duration * 1e3)


class MidiDict:
    """Aria-AMT 内部使用的符号化 MIDI 容器（含延音踏板区间解析）。"""

    def __init__(
        self,
        meta_msgs: list[dict[str, Any]],
        tempo_msgs: list[dict[str, Any]],
        pedal_msgs: list[dict[str, Any]],
        instrument_msgs: list[dict[str, Any]],
        note_msgs: list[dict[str, Any]],
        ticks_per_beat: int,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.meta_msgs = list(meta_msgs)
        self.tempo_msgs = list(tempo_msgs) or [
            {"type": "tempo", "data": 500000, "tick": 0}
        ]
        self.pedal_msgs = list(pedal_msgs)
        self.instrument_msgs = list(instrument_msgs) or [
            {"type": "instrument", "data": 0, "tick": 0, "channel": 0}
        ]
        self.note_msgs = sorted(note_msgs, key=lambda msg: msg["tick"])
        self.ticks_per_beat = int(ticks_per_beat)
        self.metadata = dict(metadata or {})
        self.pedal_resolved = False

    def get_msg_dict(self) -> dict[str, Any]:
        return {
            "meta_msgs": self.meta_msgs,
            "tempo_msgs": self.tempo_msgs,
            "pedal_msgs": self.pedal_msgs,
            "instrument_msgs": self.instrument_msgs,
            "note_msgs": self.note_msgs,
            "ticks_per_beat": self.ticks_per_beat,
            "metadata": self.metadata,
        }

    def _build_pedal_intervals(self) -> dict[int, list[list[int]]]:
        """构建各通道的延音踏板按下区间 [start_tick, end_tick]。"""
        self.pedal_msgs.sort(key=lambda msg: msg["tick"])
        channel_to_pedal_intervals: dict[int, list[list[int]]] = defaultdict(list)
        pedal_status: dict[int, int] = {}

        for pedal_msg in self.pedal_msgs:
            tick = pedal_msg["tick"]
            channel = pedal_msg["channel"]
            data = pedal_msg["data"]
            if data == 1 and pedal_status.get(channel) is None:
                pedal_status[channel] = tick
            elif data == 0 and pedal_status.get(channel) is not None:
                start_tick = pedal_status.pop(channel)
                channel_to_pedal_intervals[channel].append([start_tick, tick])

        if pedal_status and self.note_msgs:
            final_tick = max(m["data"]["end"] for m in self.note_msgs)
            for channel, start_tick in pedal_status.items():
                if final_tick > start_tick:
                    channel_to_pedal_intervals[channel].append(
                        [start_tick, final_tick]
                    )

        return channel_to_pedal_intervals

    def resolve_overlaps(self) -> "MidiDict":
        """消除同通道同音高音符重叠，先折叠同起点重复音符防止零时长。"""
        note_msgs_c: dict[int, dict[int, list[dict[str, Any]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for msg in self.note_msgs:
            note_msgs_c[msg["channel"]][msg["data"]["pitch"]].append(msg)

        msg_ids_to_remove: set[int] = set()
        for msgs_by_pitch in note_msgs_c.values():
            for msgs in msgs_by_pitch.values():
                msgs.sort(key=lambda m: (m["data"]["start"], m["data"]["end"]))
                deduped: list[dict[str, Any]] = []
                for msg in msgs:
                    if (
                        deduped
                        and deduped[-1]["data"]["start"] == msg["data"]["start"]
                    ):
                        prev_data = deduped[-1]["data"]
                        msg_data = msg["data"]
                        if msg_data["end"] > prev_data["end"]:
                            prev_data["end"] = msg_data["end"]
                            prev_data["velocity"] = msg_data["velocity"]
                        elif msg_data["end"] == prev_data["end"]:
                            prev_data["velocity"] = max(
                                prev_data["velocity"], msg_data["velocity"]
                            )
                        msg_ids_to_remove.add(id(msg))
                        continue
                    deduped.append(msg)

                prev_msg = None
                for msg in deduped:
                    if (
                        prev_msg is not None
                        and prev_msg["data"]["end"] > msg["data"]["start"]
                    ):
                        prev_msg["data"]["end"] = msg["data"]["start"]
                    prev_msg = msg

        self.note_msgs = [
            msg
            for msg in self.note_msgs
            if id(msg) not in msg_ids_to_remove
            and msg["data"]["end"] > msg["data"]["start"]
        ]
        return self

    def resolve_pedal(self) -> "MidiDict":
        """按延音踏板区间延长音符尾音并消除重叠。"""
        note_msgs_c: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for msg in self.note_msgs:
            note_msgs_c[msg["channel"]].append(msg)

        channel_to_pedal_intervals = self._build_pedal_intervals()
        for channel, msgs in note_msgs_c.items():
            intervals = channel_to_pedal_intervals[channel]
            if not intervals:
                continue
            for msg in msgs:
                note_end_tick = msg["data"]["end"]
                for pedal_start, pedal_end in intervals:
                    if pedal_start < note_end_tick < pedal_end:
                        msg["data"]["end"] = pedal_end
                        break

        self.resolve_overlaps()
        self.pedal_resolved = True
        return self

    def remove_redundant_pedals(self) -> "MidiDict":
        """删除未影响任何音符的冗余踏板开关对。"""
        self.pedal_msgs.sort(key=lambda m: (int(m["tick"]), int(m["data"])))

        def _is_pedal_useful(
            pedal_start_tick: int,
            pedal_end_tick: int,
            note_msgs: list[dict[str, Any]],
        ) -> bool:
            for msg in note_msgs:
                note_start = msg["data"]["start"]
                if note_start > pedal_end_tick:
                    break
                note_end = msg["data"]["end"]
                if pedal_start_tick < note_end <= pedal_end_tick:
                    return True
            return False

        def _process_channel_pedals(channel: int) -> None:
            to_remove: set[int] = set()
            pedal_down_tick: int | None = None
            pedal_down_idx: int | None = None
            note_msgs = [m for m in self.note_msgs if m["channel"] == channel]

            if not note_msgs:
                self.pedal_msgs = [
                    m for m in self.pedal_msgs if m["channel"] != channel
                ]
                return

            last_ch_idx = max(
                i for i, m in enumerate(self.pedal_msgs) if m["channel"] == channel
            )
            for idx, msg in enumerate(self.pedal_msgs):
                if msg["channel"] != channel:
                    continue
                val = msg["data"]
                tick = msg["tick"]
                if idx == last_ch_idx and val == 1:
                    to_remove.add(idx)
                if pedal_down_tick is None:
                    if val == 1:
                        pedal_down_tick = tick
                        pedal_down_idx = idx
                    else:
                        to_remove.add(idx)
                    continue
                if val == 1:
                    to_remove.add(idx)
                    continue
                if not _is_pedal_useful(pedal_down_tick, tick, note_msgs):
                    if pedal_down_idx is not None:
                        to_remove.add(pedal_down_idx)
                    to_remove.add(idx)
                pedal_down_tick = None
                pedal_down_idx = None

            self.pedal_msgs = [
                m for i, m in enumerate(self.pedal_msgs) if i not in to_remove
            ]

        for ch in {m["channel"] for m in self.pedal_msgs}:
            _process_channel_pedals(ch)
        return self

    def to_midi(self) -> mido.MidiFile:
        return dict_to_midi(self.resolve_overlaps().get_msg_dict())


def dict_to_midi(mid_data: dict[str, Any]) -> mido.MidiFile:
    """将 MidiDict 字典转换为标准 type-0 mido.MidiFile。"""
    ticks_per_beat = int(mid_data["ticks_per_beat"])
    raw_msgs: list[Any] = []
    end_msgs: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)

    for tempo_msg in mid_data["tempo_msgs"]:
        raw_msgs.append(
            mido.MetaMessage(
                "set_tempo",
                tempo=int(tempo_msg["data"]),
                time=max(0, int(tempo_msg["tick"])),
            )
        )

    for pedal_msg in mid_data["pedal_msgs"]:
        raw_msgs.append(
            mido.Message(
                "control_change",
                control=64,
                value=127 if pedal_msg["data"] else 0,
                channel=int(pedal_msg["channel"]),
                time=max(0, int(pedal_msg["tick"])),
            )
        )

    for inst_msg in mid_data["instrument_msgs"]:
        raw_msgs.append(
            mido.Message(
                "program_change",
                program=int(inst_msg["data"]),
                channel=int(inst_msg["channel"]),
                time=max(0, int(inst_msg["tick"])),
            )
        )

    for note_msg in mid_data["note_msgs"]:
        pitch = max(0, min(127, int(note_msg["data"]["pitch"])))
        velocity = max(1, min(127, int(note_msg["data"]["velocity"])))
        start_t = max(0, int(note_msg["data"]["start"]))
        end_t = max(start_t + 1, int(note_msg["data"]["end"]))
        ch = int(note_msg["channel"])
        raw_msgs.append(
            mido.Message(
                "note_on", note=pitch, velocity=velocity, channel=ch, time=start_t
            )
        )
        end_msgs[(ch, pitch)].append((start_t, end_t))

    for (ch, pitch), spans in end_msgs.items():
        for start, end in spans:
            if any(start < s2 < end < e2 for s2, e2 in spans):
                continue
            raw_msgs.append(
                mido.Message(
                    "note_on", note=pitch, velocity=0, channel=ch, time=end
                )
            )

    def _sort_key(msg: Any) -> tuple[int, int]:
        mtype = msg.type
        if mtype == "set_tempo":
            prio = 0
        elif mtype == "program_change":
            prio = 1
        elif mtype == "note_off" or (mtype == "note_on" and int(getattr(msg, "velocity", 0)) == 0):
            prio = 2
        elif mtype == "control_change":
            prio = 3
        elif mtype == "note_on":
            prio = 4
        else:
            prio = 5
        return (int(msg.time), prio)

    sorted_msgs = sorted(raw_msgs, key=_sort_key)
    prev_tick = 0
    for msg in sorted_msgs:
        abs_t = int(msg.time)
        msg.time = max(0, abs_t - prev_tick)
        prev_tick = max(prev_tick, abs_t)

    track = mido.MidiTrack(sorted_msgs)
    track.append(mido.MetaMessage("end_of_track", time=0))
    mid = mido.MidiFile(type=0, ticks_per_beat=ticks_per_beat)
    mid.tracks.append(track)
    return mid
