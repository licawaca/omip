"""AI 左右手智能分轨引擎（基于手掌跨度与声部连续性的 Viterbi 动态规划）。

避免传统「中央 C (60) 一刀切」将左手高音区琶音硬拆成右手、或把右手低音区旋律
拆成左手的问题，按同时发声簇的人体工学代价与时序连续性划分左手 (``L``) / 右手 (``R``)。
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

from .midi_project import MidiNote, MidiProject


@dataclass(slots=True)
class _HandState:
    split_idx: int
    left_mean: float | None
    right_mean: float | None
    left_min: int | None
    left_max: int | None
    right_min: int | None
    right_max: int | None
    local_cost: float


def _cluster_notes(notes: list[MidiNote], window_sec: float = 0.035) -> list[list[MidiNote]]:
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    clusters: list[list[MidiNote]] = []
    cur: list[MidiNote] = [ordered[0]]
    anchor = ordered[0].start
    for n in ordered[1:]:
        if n.start - anchor <= window_sec:
            cur.append(n)
        else:
            cur.sort(key=lambda x: (x.pitch, x.start))
            clusters.append(cur)
            cur = [n]
            anchor = n.start
    cur.sort(key=lambda x: (x.pitch, x.start))
    clusters.append(cur)
    return clusters


def _build_cluster_states(
    cluster: list[MidiNote],
    *,
    pivot: float,
    max_span: int,
) -> list[_HandState]:
    m = len(cluster)
    p_min = cluster[0].pitch
    p_max = cluster[-1].pitch
    states: list[_HandState] = []

    for s in range(m + 1):
        left = cluster[:s]
        right = cluster[s:]
        cost = 0.0

        l_mean: float | None = None
        r_mean: float | None = None
        l_min: int | None = None
        l_max: int | None = None
        r_min: int | None = None
        r_max: int | None = None

        if left:
            l_p = [n.pitch for n in left]
            l_min = l_p[0]
            l_max = l_p[-1]
            l_mean = sum(l_p) / len(l_p)
            span_l = l_max - l_min
            if span_l > max_span:
                excess = span_l - max_span
                cost += 12.0 + (excess ** 2) * 3.8
            if len(left) > 5:
                cost += (len(left) - 5) * 32.0
            for n in left:
                if n.pitch > pivot + 7.0:
                    cost += (n.pitch - (pivot + 7.0)) * 0.52
                elif n.pitch < 55:
                    cost -= 0.45
                if m >= 2 and n.pitch == p_max and n.pitch >= 60:
                    cost += 2.6

        if right:
            r_p = [n.pitch for n in right]
            r_min = r_p[0]
            r_max = r_p[-1]
            r_mean = sum(r_p) / len(r_p)
            span_r = r_max - r_min
            if span_r > max_span:
                excess = span_r - max_span
                cost += 12.0 + (excess ** 2) * 3.8
            if len(right) > 5:
                cost += (len(right) - 5) * 32.0
            for n in right:
                if n.pitch < pivot - 7.0:
                    cost += ((pivot - 7.0) - n.pitch) * 0.52
                elif n.pitch > 64:
                    cost -= 0.45
                if m >= 2 and n.pitch == p_min and n.pitch <= 57:
                    cost += 2.6
                # 旋律常带更高击键力度，轻微向右手倾斜
                if m >= 2 and n.pitch == p_max:
                    cost -= 0.008 * float(n.velocity)

        states.append(
            _HandState(
                split_idx=s,
                left_mean=l_mean,
                right_mean=r_mean,
                left_min=l_min,
                left_max=l_max,
                right_min=r_min,
                right_max=r_max,
                local_cost=cost,
            )
        )
    return states


def _separate_track_notes(
    notes: list[MidiNote],
    *,
    split_bias: float = 0.0,
    max_span: int = 12,
) -> None:
    if not notes:
        return
    pivot = 60.0 + float(split_bias) * 6.0
    eff_max_span = max(7, min(19, int(max_span)))
    clusters = _cluster_notes(notes)
    all_states = [
        _build_cluster_states(cl, pivot=pivot, max_span=eff_max_span) for cl in clusters
    ]

    n_cl = len(clusters)
    dp_cost: list[list[float]] = [[st.local_cost for st in all_states[0]]]
    dp_prev: list[list[int]] = [[-1] * len(all_states[0])]
    # 沿最优前缀记录当前仍在延续发声的左/右手音符 (pitch, end_time)
    dp_held_l: list[list[tuple[tuple[int, float], ...]]] = [
        [
            tuple((n.pitch, n.end) for n in clusters[0][: st.split_idx])
            for st in all_states[0]
        ]
    ]
    dp_held_r: list[list[tuple[tuple[int, float], ...]]] = [
        [
            tuple((n.pitch, n.end) for n in clusters[0][st.split_idx :])
            for st in all_states[0]
        ]
    ]

    for idx in range(1, n_cl):
        cur_cl = clusters[idx]
        prev_cl = clusters[idx - 1]
        cur_t = cur_cl[0].start
        prev_t = prev_cl[0].start
        dt = max(0.0, cur_t - prev_t)
        decay = math.exp(-dt / 1.2)

        cur_states = all_states[idx]
        prev_states = all_states[idx - 1]
        row_costs: list[float] = []
        row_prev: list[int] = []
        row_hl: list[tuple[tuple[int, float], ...]] = []
        row_hr: list[tuple[tuple[int, float], ...]] = []

        for st in cur_states:
            best_c = float("inf")
            best_p = 0
            best_hl: tuple[tuple[int, float], ...] = ()
            best_hr: tuple[tuple[int, float], ...] = ()
            for p_idx, pst in enumerate(prev_states):
                trans = 0.0
                if st.left_mean is not None and pst.left_mean is not None:
                    trans += abs(st.left_mean - pst.left_mean) * 0.22 * decay
                if st.right_mean is not None and pst.right_mean is not None:
                    trans += abs(st.right_mean - pst.right_mean) * 0.22 * decay
                if (
                    st.left_mean is not None
                    and st.right_mean is None
                    and pst.left_mean is not None
                    and pst.right_mean is not None
                ):
                    if abs(st.left_mean - pst.right_mean) + 4.0 < abs(st.left_mean - pst.left_mean):
                        trans += 3.5 * decay
                if (
                    st.right_mean is not None
                    and st.left_mean is None
                    and pst.left_mean is not None
                    and pst.right_mean is not None
                ):
                    if abs(st.right_mean - pst.left_mean) + 4.0 < abs(st.right_mean - pst.right_mean):
                        trans += 3.5 * decay

                # 与所有仍在延续发声的前序音符检查交叉与跨度约束
                p_held_l = [p for p, en in dp_held_l[idx - 1][p_idx] if en > cur_t + 0.015]
                p_held_r = [p for p, en in dp_held_r[idx - 1][p_idx] if en > cur_t + 0.015]
                if p_held_l and st.right_min is not None and st.right_min < max(p_held_l):
                    trans += 12.0
                if p_held_r and st.left_max is not None and st.left_max > min(p_held_r):
                    trans += 12.0
                if p_held_l and st.left_min is not None and st.left_max is not None:
                    comb_span_l = max(st.left_max, max(p_held_l)) - min(
                        st.left_min, min(p_held_l)
                    )
                    if comb_span_l > eff_max_span:
                        trans += ((comb_span_l - eff_max_span) ** 2) * 3.0
                if p_held_r and st.right_min is not None and st.right_max is not None:
                    comb_span_r = max(st.right_max, max(p_held_r)) - min(
                        st.right_min, min(p_held_r)
                    )
                    if comb_span_r > eff_max_span:
                        trans += ((comb_span_r - eff_max_span) ** 2) * 3.0

                total = dp_cost[idx - 1][p_idx] + trans + st.local_cost
                if total < best_c:
                    best_c = total
                    best_p = p_idx
                    new_l = tuple((p, en) for p, en in dp_held_l[idx - 1][p_idx] if en > cur_t + 0.015) + tuple(
                        (n.pitch, n.end) for n in cur_cl[: st.split_idx]
                    )
                    new_r = tuple((p, en) for p, en in dp_held_r[idx - 1][p_idx] if en > cur_t + 0.015) + tuple(
                        (n.pitch, n.end) for n in cur_cl[st.split_idx :]
                    )
                    best_hl = new_l[-12:]
                    best_hr = new_r[-12:]
            row_costs.append(best_c)
            row_prev.append(best_p)
            row_hl.append(best_hl)
            row_hr.append(best_hr)
        dp_cost.append(row_costs)
        dp_prev.append(row_prev)
        dp_held_l.append(row_hl)
        dp_held_r.append(row_hr)

    # 回溯最优路径
    best_last = min(range(len(dp_cost[-1])), key=lambda k: dp_cost[-1][k])
    chosen_splits = [0] * n_cl
    cur_idx = best_last
    for t in range(n_cl - 1, -1, -1):
        chosen_splits[t] = all_states[t][cur_idx].split_idx
        cur_idx = dp_prev[t][cur_idx] if t > 0 else -1

    for cl, sp in zip(clusters, chosen_splits):
        for i, n in enumerate(cl):
            n.hand = "L" if i < sp else "R"


def separate_hands(
    project: MidiProject,
    *,
    split_bias: float = 0.0,
    max_span: int = 12,
    in_place: bool = False,
) -> tuple[MidiProject, dict[str, Any]]:
    """对工程中全部非鼓音轨执行 AI 左右手智能分轨，返回 `(project, stats)`。"""
    target = project if in_place else copy.deepcopy(project)
    eff_max_span = max(7, min(19, int(max_span)))

    right_pitches: list[int] = []
    left_pitches: list[int] = []
    over_span = 0

    for tr in target.tracks:
        if tr.is_drum:
            for n in tr.notes:
                n.hand = ""
            continue
        _separate_track_notes(tr.notes, split_bias=split_bias, max_span=eff_max_span)
        for n in tr.notes:
            if n.hand == "L":
                left_pitches.append(n.pitch)
            else:
                n.hand = "R"
                right_pitches.append(n.pitch)

        for cl in _cluster_notes(tr.notes):
            l_cl = [n.pitch for n in cl if n.hand == "L"]
            r_cl = [n.pitch for n in cl if n.hand == "R"]
            if l_cl and (max(l_cl) - min(l_cl)) > eff_max_span:
                over_span += 1
            if r_cl and (max(r_cl) - min(r_cl)) > eff_max_span:
                over_span += 1

    if left_pitches and right_pitches:
        split_est = round((max(left_pitches) * 0.3 + (sum(left_pitches) / len(left_pitches)) * 0.2 + min(right_pitches) * 0.3 + (sum(right_pitches) / len(right_pitches)) * 0.2), 1)
    else:
        split_est = round(60.0 + float(split_bias) * 6.0, 1)

    stats = {
        "right_count": len(right_pitches),
        "left_count": len(left_pitches),
        "split_pitch_estimate": split_est,
        "over_span_chords": over_span,
    }
    return target, stats


def filter_project_by_hand(project: MidiProject, hand_mode: str = "both") -> MidiProject:
    """按手部过滤音符用于单手试听渲染（``"both" | "right" | "left"``；未标记手别时按中央 C 划分）。"""
    mode = str(hand_mode or "both").strip().lower()
    out = copy.deepcopy(project)
    if mode not in ("right", "left"):
        return out
    for tr in out.tracks:
        if tr.is_drum:
            continue
        has_labels = any(n.hand in ("L", "R") for n in tr.notes)
        if has_labels:
            if mode == "right":
                tr.notes = [n for n in tr.notes if n.hand != "L"]
            else:
                tr.notes = [n for n in tr.notes if n.hand == "L"]
        else:
            if mode == "right":
                tr.notes = [n for n in tr.notes if n.pitch >= 60]
            else:
                tr.notes = [n for n in tr.notes if n.pitch < 60]
    return out
