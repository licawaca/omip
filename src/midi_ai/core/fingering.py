"""AI 钢琴指法自动编排引擎（基于人体工学跨度与指序代价的 Viterbi 动态规划）。"""

from __future__ import annotations

import copy
from typing import Any

from .hand_separation import separate_hands
from .midi_project import MidiNote, MidiProject

# 物理琴键坐标：用半音号估算横向手位，黑键稍微上抬偏移
_BLACK_PCS = frozenset({1, 3, 6, 8, 10})

# (f_low, f_high) 的自然舒适半音跨度范围 (min_semi, ideal_semi, max_semi)
_COMFORT_SPAN: dict[tuple[int, int], tuple[int, int, int]] = {
    (1, 2): (1, 3, 6),
    (1, 3): (2, 5, 9),
    (1, 4): (3, 7, 11),
    (1, 5): (4, 9, 14),
    (2, 3): (1, 2, 5),
    (2, 4): (2, 4, 7),
    (2, 5): (3, 6, 10),
    (3, 4): (1, 2, 4),
    (3, 5): (2, 4, 7),
    (4, 5): (1, 2, 5),
}


def _cluster_hand_notes(notes: list[MidiNote], gap_sec: float = 0.035) -> list[list[MidiNote]]:
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    clusters: list[list[MidiNote]] = [[ordered[0]]]
    anchor = ordered[0].start
    for n in ordered[1:]:
        if n.start - anchor <= gap_sec:
            clusters[-1].append(n)
        else:
            clusters.append([n])
            anchor = n.start
    return clusters


def _is_black(pitch: int) -> bool:
    return (int(pitch) % 12) in _BLACK_PCS


def _chord_fingering(pitches_asc: list[int], hand: str) -> list[int]:
    """为同一和弦簇内按音高升序排列的音符分配自然递增/递减指法。"""
    k = len(pitches_asc)
    if k <= 0:
        return []
    if k == 1:
        return [2 if _is_black(pitches_asc[0]) else 3]

    span = pitches_asc[-1] - pitches_asc[0]
    if hand == "R":
        # 右手：最低音用小数字 (1)，最高音用大数字 (5)
        if k == 2:
            if span >= 8:
                return [1, 5]
            if span >= 5:
                return [1, 4]
            if _is_black(pitches_asc[0]) and not _is_black(pitches_asc[1]):
                return [2, 4]
            return [1, 3]
        if k == 3:
            if span >= 9:
                return [1, 3, 5]
            return [1, 2, 4] if _is_black(pitches_asc[2]) else [1, 3, 5]
        if k == 4:
            return [1, 2, 3, 5] if span >= 8 else [1, 2, 3, 4]
        return [min(5, i + 1) for i in range(k)]

    # 左手：最低音用小指 (5)，最高音用拇指 (1)
    if k == 2:
        if span >= 8:
            return [5, 1]
        if span >= 5:
            return [4, 1]
        if _is_black(pitches_asc[1]) and not _is_black(pitches_asc[0]):
            return [4, 2]
        return [3, 1]
    if k == 3:
        if span >= 9:
            return [5, 3, 1]
        return [4, 2, 1] if _is_black(pitches_asc[0]) else [5, 3, 1]
    if k == 4:
        return [5, 3, 2, 1] if span >= 8 else [4, 3, 2, 1]
    return [max(1, 5 - i) for i in range(k)]


def _single_transition_cost(
    prev_p: int,
    prev_f: int,
    cur_p: int,
    cur_f: int,
    hand: str,
    dt_sec: float,
) -> float:
    """计算两步之间人体工学迁移代价（越小越顺手）。"""
    cost = 0.0
    if _is_black(cur_p):
        if cur_f == 1:
            cost += 5.5
        elif cur_f == 5:
            cost += 2.0

    # 将左/右手映射为统一指序坐标系：右手 ascending = 1..5；左手 mirrored ascending = -(5..1)
    dp = (cur_p - prev_p) if hand == "R" else (prev_p - cur_p)
    pos_prev = prev_f
    pos_cur = cur_f

    if dp == 0:
        # 同音连续快击建议换指；极慢时允许同指
        if dt_sec < 0.35 and pos_cur == pos_prev:
            cost += 2.2
        elif pos_cur != pos_prev and dt_sec >= 0.6:
            cost += 1.0
        return cost

    df = pos_cur - pos_prev
    if df == 0:
        # 不同音却用同一根手指连弹：高惩罚，越快越难
        return cost + (8.5 if dt_sec < 0.25 else 4.5)

    # 自然顺行：音高朝指序增加方向移动 (dp 与 df 同号)
    same_dir = (dp > 0 and df > 0) or (dp < 0 and df < 0)
    abs_dp = abs(dp)
    if same_dir:
        lo_f, hi_f = (pos_prev, pos_cur) if pos_prev < pos_cur else (pos_cur, pos_prev)
        min_s, ideal_s, max_s = _COMFORT_SPAN.get((lo_f, hi_f), (1, 3, 7))
        if abs_dp < min_s:
            cost += (min_s - abs_dp) * 1.4
        elif abs_dp > max_s:
            cost += (abs_dp - max_s) * 2.8 + 3.0
        else:
            cost += abs(abs_dp - ideal_s) * 0.45
    else:
        # 穿指 / 跨指：允许拇指穿过或指跨过拇指，其余手指反折重惩罚
        if pos_prev == 1 or pos_cur == 1:
            if abs_dp > 7:
                cost += 6.0 + (abs_dp - 7) * 1.5
            else:
                cost += 1.8 + abs_dp * 0.25
            if _is_black(cur_p) and pos_cur == 1:
                cost += 4.5
        else:
            cost += 14.0 + abs_dp * 1.2

    # 避免弱指 (4, 5) 过度频繁承担孤立强拍或大跳
    if cur_f == 5 and not (dp > 0 and abs_dp >= 3):
        cost += 0.4
    return cost


def _assign_hand_stream_fingering(notes: list[MidiNote], hand: str) -> int:
    if not notes:
        return 0
    clusters = _cluster_hand_notes(notes)
    n_cl = len(clusters)

    # 每个簇构建候选指法序列（单音为 5 个候选；和弦簇给核心推荐 + 上下微调 1~2 个候选）
    candidates: list[list[list[int]]] = []
    for cl in clusters:
        cl.sort(key=lambda n: n.pitch)
        if len(cl) == 1:
            candidates.append([[1], [2], [3], [4], [5]])
        else:
            base = _chord_fingering([n.pitch for n in cl], hand)
            alts: list[list[int]] = [base]
            if len(cl) == 2:
                if hand == "R" and base != [2, 5]:
                    alts.append([2, 5])
                elif hand == "L" and base != [5, 2]:
                    alts.append([5, 2])
            candidates.append(alts)

    dp: list[list[float]] = []
    back: list[list[int]] = []

    first_costs: list[float] = []
    for cand in candidates[0]:
        c0 = 0.0
        for note, f in zip(clusters[0], cand):
            if _is_black(note.pitch) and f == 1:
                c0 += 5.5
        first_costs.append(c0)
    dp.append(first_costs)
    back.append([-1] * len(candidates[0]))

    for i in range(1, n_cl):
        prev_cl = clusters[i - 1]
        cur_cl = clusters[i]
        dt = max(0.01, cur_cl[0].start - prev_cl[0].start)
        prev_anchor_idx = 0 if hand == "L" else len(prev_cl) - 1
        cur_anchor_idx = 0 if hand == "L" else len(cur_cl) - 1
        prev_p = prev_cl[prev_anchor_idx].pitch
        cur_p = cur_cl[cur_anchor_idx].pitch

        row_cost: list[float] = []
        row_back: list[int] = []
        for ci, cand_cur in enumerate(candidates[i]):
            best_val = 1e18
            best_pi = 0
            cur_f = cand_cur[cur_anchor_idx]
            for pi, cand_prev in enumerate(candidates[i - 1]):
                prev_f = cand_prev[prev_anchor_idx]
                trans = _single_transition_cost(prev_p, prev_f, cur_p, cur_f, hand, dt)
                tot = dp[i - 1][pi] + trans
                if tot < best_val:
                    best_val = tot
                    best_pi = pi
            row_cost.append(best_val)
            row_back.append(best_pi)
        dp.append(row_cost)
        back.append(row_back)

    last_idx = min(range(len(dp[-1])), key=lambda idx: dp[-1][idx])
    chosen_seq: list[list[int]] = [candidates[-1][last_idx]]
    cur_idx = last_idx
    for i in range(n_cl - 1, 0, -1):
        cur_idx = back[i][cur_idx]
        chosen_seq.append(candidates[i - 1][cur_idx])
    chosen_seq.reverse()

    assigned = 0
    for cl, fings in zip(clusters, chosen_seq):
        for note, f in zip(cl, fings):
            note.finger = max(1, min(5, int(f)))
            assigned += 1
    return assigned


def assign_fingering(
    project: MidiProject,
    *,
    in_place: bool = False,
) -> tuple[MidiProject, dict[str, Any]]:
    """为 MIDI 工程的非鼓轨音符自动编排 1–5 钢琴指法。"""
    work = project if in_place else copy.deepcopy(project)
    melodic_notes = [n for tr in work.tracks if not tr.is_drum for n in tr.notes]
    if not melodic_notes:
        return work, {"assigned_notes": 0, "left_assigned": 0, "right_assigned": 0}

    if not any(n.hand in ("L", "R") for n in melodic_notes):
        separate_hands(work, in_place=True)

    left_total = 0
    right_total = 0
    for tr in work.tracks:
        if tr.is_drum:
            for n in tr.notes:
                n.finger = 0
            continue
        left_notes = [n for n in tr.notes if (n.hand or ("L" if n.pitch < 60 else "R")) == "L"]
        right_notes = [n for n in tr.notes if (n.hand or ("L" if n.pitch < 60 else "R")) == "R"]
        left_total += _assign_hand_stream_fingering(left_notes, "L")
        right_total += _assign_hand_stream_fingering(right_notes, "R")

    return work, {
        "assigned_notes": left_total + right_total,
        "left_assigned": left_total,
        "right_assigned": right_total,
    }
