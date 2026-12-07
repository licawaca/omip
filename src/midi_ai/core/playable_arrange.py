"""演奏 / 游戏钢琴「可弹奏化适配」引擎（不破坏原稿，按需输出即用版 MIDI）。

针对练琴新手、手掌小跨度演奏者以及 61 键游戏钢琴等虚拟钢琴场景：
- 音域八度折叠（如 61 键 C2–C7 / MIDI 36–96 或 88 键 21–108）
- 单手手掌最大跨度压缩（超出八度/九度的内声部自动折叠或裁剪）
- 单手最大同时发声数裁剪（优先保留最高主旋律 + 最低贝斯根音 + 色彩三/七音）
- 可选超密颤音/装饰碎音轻度平滑与踏板清理
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from .hand_separation import separate_hands
from .midi_project import MidiNote, MidiProject, MidiTrack


@dataclass(frozen=True)
class PlayableArrangeParams:
    preset: str = "comfort_88"
    min_pitch: int = 21
    max_pitch: int = 108
    max_hand_span: int = 12
    max_polyphony_per_hand: int = 4
    keep_melody_bass_skeleton: bool = False
    simplify_trills_ms: float = 0.0
    preserve_pedal: bool = True


PLAYABLE_PRESETS: dict[str, dict[str, Any]] = {
    "comfort_88": {
        "label": "练琴舒适版 (88 键)",
        "desc": "单手跨度压至八度内，保留双手完整和声与踏板",
        "params": PlayableArrangeParams(
            preset="comfort_88",
            min_pitch=21,
            max_pitch=108,
            max_hand_span=12,
            max_polyphony_per_hand=4,
            keep_melody_bass_skeleton=False,
            simplify_trills_ms=0.0,
            preserve_pedal=True,
        ),
    },
    "roblox_61": {
        "label": "61 键游戏适配",
        "desc": "折叠至 C2–C7 (36–96) 可弹音域，单手最多 3 键且去超密颤音/踏板",
        "params": PlayableArrangeParams(
            preset="roblox_61",
            min_pitch=36,
            max_pitch=96,
            max_hand_span=12,
            max_polyphony_per_hand=3,
            keep_melody_bass_skeleton=False,
            simplify_trills_ms=45.0,
            preserve_pedal=False,
        ),
    },
    "melody_bass": {
        "label": "主旋律 + 低音骨架",
        "desc": "只留清晰高音主旋律与低音贝斯根音骨架，零手忙脚乱",
        "params": PlayableArrangeParams(
            preset="melody_bass",
            min_pitch=36,
            max_pitch=96,
            max_hand_span=12,
            max_polyphony_per_hand=2,
            keep_melody_bass_skeleton=True,
            simplify_trills_ms=50.0,
            preserve_pedal=True,
        ),
    },
    "beginner_hands": {
        "label": "双手入门简版",
        "desc": "收紧至 C1–E7 常见键位，单手不超过 3 键、适度简化碎音",
        "params": PlayableArrangeParams(
            preset="beginner_hands",
            min_pitch=28,
            max_pitch=100,
            max_hand_span=14,
            max_polyphony_per_hand=3,
            keep_melody_bass_skeleton=False,
            simplify_trills_ms=35.0,
            preserve_pedal=True,
        ),
    },
}


def preset_params(name: str) -> PlayableArrangeParams:
    key = str(name or "").strip()
    if key == "game_61":
        key = "roblox_61"
    spec = PLAYABLE_PRESETS.get(key)
    if spec is not None:
        return spec["params"]
    return PlayableArrangeParams()


def _fold_pitch_to_range(pitch: int, lo: int, hi: int) -> tuple[int, bool]:
    if lo <= pitch <= hi:
        return pitch, False
    p = pitch
    if hi - lo >= 11:
        while p < lo:
            p += 12
        while p > hi:
            p -= 12
    p = max(lo, min(hi, p))
    return p, (p != pitch)


def _cluster_hand_notes(notes: list[MidiNote], window_sec: float = 0.04) -> list[list[MidiNote]]:
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    groups: list[list[MidiNote]] = []
    cur: list[MidiNote] = [ordered[0]]
    anchor = ordered[0].start
    for n in ordered[1:]:
        if n.start - anchor <= window_sec:
            cur.append(n)
        else:
            groups.append(cur)
            cur = [n]
            anchor = n.start
    groups.append(cur)
    return groups


def _measure_max_hand_span(project: MidiProject) -> int:
    max_s = 0
    for tr in project.tracks:
        if tr.is_drum:
            continue
        for hand in ("L", "R"):
            h_notes = [n for n in tr.notes if (n.hand or ("L" if n.pitch < 60 else "R")) == hand]
            for cl in _cluster_hand_notes(h_notes):
                if len(cl) >= 2:
                    ps = [n.pitch for n in cl]
                    max_s = max(max_s, max(ps) - min(ps))
    return max_s


def _simplify_trills_in_list(notes: list[MidiNote], trill_sec: float) -> tuple[list[MidiNote], int]:
    if trill_sec <= 0 or len(notes) < 2:
        return notes, 0
    ordered = sorted(notes, key=lambda n: (n.start, -n.pitch))
    kept: list[MidiNote] = []
    removed = 0
    for n in ordered:
        # 丢弃极短且紧邻后续更高主音的装饰倚音
        if n.duration < trill_sec * 0.72 and n.velocity < 78:
            removed += 1
            continue
        # 抑制同音高极快碎音连击
        dup = False
        for prev in reversed(kept):
            if n.start - prev.start > trill_sec:
                break
            if prev.pitch == n.pitch:
                prev.end = max(prev.end, n.end)
                prev.velocity = max(prev.velocity, n.velocity)
                dup = True
                break
        if dup:
            removed += 1
            continue
        kept.append(n)
    return kept, removed


def _score_inner_voice(pitch: int, anchor_pitch: int, velocity: int, hand: str) -> float:
    iv = abs(pitch - anchor_pitch) % 12
    # 三度/六度/五度/七度优先保留，二度碰撞靠后
    consonance = {3: 3.0, 4: 3.0, 8: 2.6, 9: 2.6, 7: 2.4, 5: 2.0, 10: 1.8, 11: 1.6, 0: 1.2}
    c_score = consonance.get(iv, 0.3)
    if hand == "L" and abs(pitch - anchor_pitch) < 5:
        c_score -= 1.0  # 避免极低音窄二/三度浑浊
    return c_score + (velocity / 127.0) * 0.8


def _process_hand_cluster(
    cluster: list[MidiNote],
    *,
    hand: str,
    lo: int,
    hi: int,
    max_span: int,
    max_polyphony: int,
    skeleton: bool,
) -> tuple[list[MidiNote], int, int]:
    """对单手同时发声簇执行跨度压缩、同音合并与发声数裁剪。"""
    if not cluster:
        return [], 0, 0
    span_fixed = 0
    poly_pruned = 0

    # 先按音高排序，确定主干锚点：右手最高音（主旋律），左手最低音（贝斯）
    work = sorted(cluster, key=lambda n: n.pitch)
    anchor = work[-1] if hand == "R" else work[0]
    anchor_p = anchor.pitch

    compressed: list[MidiNote] = [anchor]
    others = work[:-1] if hand == "R" else work[1:]
    for n in others:
        p = n.pitch
        if hand == "R":
            if anchor_p - p > max_span:
                cand = p
                folded = False
                while anchor_p - cand > max_span and cand + 12 < anchor_p:
                    cand += 12
                    folded = True
                if lo <= cand <= hi and (anchor_p - cand) <= max_span and folded:
                    n.pitch = cand
                    compressed.append(n)
                    span_fixed += 1
                else:
                    # 实在折不进跨度则剔除此远距内声部
                    span_fixed += 1
            else:
                compressed.append(n)
        else:
            if p - anchor_p > max_span:
                cand = p
                folded = False
                while cand - anchor_p > max_span and cand - 12 > anchor_p:
                    cand -= 12
                    folded = True
                if lo <= cand <= hi and (cand - anchor_p) <= max_span and folded:
                    n.pitch = cand
                    compressed.append(n)
                    span_fixed += 1
                else:
                    span_fixed += 1
            else:
                compressed.append(n)

    # 合并折叠后可能出现的同音高重复音
    by_pitch: dict[int, MidiNote] = {}
    for n in compressed:
        prev = by_pitch.get(n.pitch)
        if prev is None:
            by_pitch[n.pitch] = n
        else:
            prev.end = max(prev.end, n.end)
            prev.velocity = max(prev.velocity, n.velocity)
            poly_pruned += 1
    deduped = sorted(by_pitch.values(), key=lambda n: n.pitch)

    cap = max(1, int(max_polyphony))
    if skeleton:
        cap = min(cap, 2)

    if len(deduped) > cap:
        anchor_final = deduped[-1] if hand == "R" else deduped[0]
        rest = deduped[:-1] if hand == "R" else deduped[1:]
        if skeleton:
            # 骨架模式：右手优先保留最高主音（次选紧邻三六度），左手优先保留最低根音（次选五/八度）
            rest.sort(
                key=lambda x: _score_inner_voice(x.pitch, anchor_final.pitch, x.velocity, hand),
                reverse=True,
            )
        else:
            rest.sort(
                key=lambda x: _score_inner_voice(x.pitch, anchor_final.pitch, x.velocity, hand),
                reverse=True,
            )
        kept = [anchor_final, *rest[: max(0, cap - 1)]]
        poly_pruned += len(deduped) - len(kept)
        deduped = sorted(kept, key=lambda n: n.pitch)

    return deduped, span_fixed, poly_pruned


def arrange_playable(
    project: MidiProject,
    params: PlayableArrangeParams | None = None,
) -> tuple[MidiProject, dict[str, Any]]:
    """对 MIDI 工程执行非破坏性的演奏/游戏钢琴可弹奏化改编，返回 `(arranged, stats)`。"""
    cfg = params or PlayableArrangeParams()
    lo = max(0, min(127, int(cfg.min_pitch)))
    hi = max(lo, min(127, int(cfg.max_pitch)))
    max_span = max(7, min(19, int(cfg.max_hand_span)))
    max_poly = max(1, min(6, int(cfg.max_polyphony_per_hand)))
    trill_sec = max(0.0, float(cfg.simplify_trills_ms)) / 1000.0

    orig_notes = project.note_count
    out_of_range_before = sum(
        1 for tr in project.tracks if not tr.is_drum for n in tr.notes if n.pitch < lo or n.pitch > hi
    )
    max_span_before = _measure_max_hand_span(project)

    work = copy.deepcopy(project)
    has_hands = any(n.hand in ("L", "R") for tr in work.tracks if not tr.is_drum for n in tr.notes)
    if not has_hands:
        separate_hands(work, max_span=max_span, in_place=True)

    range_folded = 0
    span_fixed = 0
    poly_pruned = 0
    trill_removed = 0

    new_tracks: list[MidiTrack] = []
    for tr in work.tracks:
        if tr.is_drum:
            new_tracks.append(tr)
            continue

        # 1) 音域八度折叠
        for n in tr.notes:
            new_p, changed = _fold_pitch_to_range(n.pitch, lo, hi)
            if changed:
                n.pitch = new_p
                range_folded += 1

        # 2) 按左右手分别进行饰音平滑 + 和弦跨度压缩 + 复音裁剪
        out_notes: list[MidiNote] = []
        for hand in ("L", "R"):
            hand_notes = [n for n in tr.notes if (n.hand or ("L" if n.pitch < 60 else "R")) == hand]
            for hn in hand_notes:
                hn.hand = hand
            if trill_sec > 0:
                hand_notes, t_rem = _simplify_trills_in_list(hand_notes, trill_sec)
                trill_removed += t_rem
            for cl in _cluster_hand_notes(hand_notes):
                kept, sf, pp = _process_hand_cluster(
                    cl,
                    hand=hand,
                    lo=lo,
                    hi=hi,
                    max_span=max_span,
                    max_polyphony=max_poly,
                    skeleton=cfg.keep_melody_bass_skeleton,
                )
                span_fixed += sf
                poly_pruned += pp
                out_notes.extend(kept)

        out_notes.sort(key=lambda n: (n.start, n.pitch))
        ccs = list(tr.control_changes)
        if not cfg.preserve_pedal:
            ccs = [c for c in ccs if c.number not in (64, 66, 67)]

        new_tracks.append(
            MidiTrack(
                name=tr.name,
                notes=out_notes,
                control_changes=ccs,
                program=tr.program,
                is_drum=False,
                source=tr.source or "playable_arranged",
                color=tr.color,
            )
        )

    work.tracks = new_tracks
    out_of_range_after = sum(
        1 for tr in work.tracks if not tr.is_drum for n in tr.notes if n.pitch < lo or n.pitch > hi
    )
    max_span_after = _measure_max_hand_span(work)
    arranged_notes = work.note_count

    stats = {
        "preset": cfg.preset,
        "min_pitch": lo,
        "max_pitch": hi,
        "max_hand_span": max_span,
        "max_polyphony_per_hand": max_poly,
        "original_notes": orig_notes,
        "arranged_notes": arranged_notes,
        "removed_notes": max(0, orig_notes - arranged_notes),
        "range_folded_count": range_folded,
        "span_fixed_count": span_fixed,
        "polyphony_pruned_count": poly_pruned,
        "trill_removed_count": trill_removed,
        "out_of_range_before": out_of_range_before,
        "out_of_range_after": out_of_range_after,
        "max_span_before": max_span_before,
        "max_span_after": max_span_after,
    }
    return work, stats
