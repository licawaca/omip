"""MIDI 钢琴卷帘预览组件。

时间轴交互（参考成熟 DAW 的用法，不复制任何代码 / 资源）：

- 缩放滑条（0.1×–20×）+ 适应整首 + 定位播放头；
- 卷帘下方独立的播放进度条：点击轨道任意位置直接跳转（不要求按中小圆点），
  拖动时只更新目标时间预览，松开才正式跳转；
- **播放指针可直接拖动**：在画布上按住播放头附近左右拖动即可改播放时间；
  点击画布其它位置同样定位；
- **DAW 风格自动跟随**：放大后播放时，指针先在视口内向右走，到中间后锁定
  在中间、时间轴向左滚动；接近末尾无法继续滚动时指针继续右移到尾部。
  用户手动滚动 / 拖动定位后有短暂冷却，避免自动跟随与手动操作打架；
- 网格按 **BPM 拍** 绘制（小节线更亮），BPM 改变后重绘，不移动任何音符；
- 叠加原始转写结果用于对比。
"""

from __future__ import annotations

import bisect
import time

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollBar,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ...core.midi_project import MidiProject
from ..style import COLORS, TRACK_PALETTE
from .seek_slider import SeekSlider

_PIANO_WHITE = COLORS["piano_white"]
_PIANO_BLACK = COLORS["piano_black"]
_PIANO_GRID = COLORS["piano_grid"]
_PLAYHEAD = COLORS["playhead"]

# 播放指针命中半径（像素）：在这个范围内按下就是「抓指针」
_PLAYHEAD_GRAB_PX = 7.0
# 用户手动滚动 / 拖动后的自动跟随冷却时间（秒）
_FOLLOW_COOLDOWN_S = 1.2
# 内容区左右留白（像素）：与 TimelineWaveform 保持一致，点击换算按内容总宽计算
_MARGIN = 10.0


class _RollCanvas(QWidget):
    """绘制钢琴卷帘：网格、音符、叠加层与播放头。"""

    # 用户点击 / 拖动卷帘 → 绝对时间（秒）
    canvasSeekRequested = Signal(float)
    # 用户开始 / 结束拖动播放指针
    playheadDragStarted = Signal()
    playheadDragFinished = Signal(float)

    def __init__(self, parent=None, height: int = 240):
        super().__init__(parent)
        self.setMinimumHeight(height)
        self.setSizePolicy(
            self.sizePolicy().horizontalPolicy(), self.sizePolicy().verticalPolicy()
        )
        self._project: MidiProject | None = None
        self._position = 0.0
        self._zoom = 1.0
        self._scroll = 0.0
        self._track_colors = {}
        # 全局时间轴时长（原曲 / MIDI 的最大值）；None = 用工程自身时长
        self._time_total: float | None = None
        # 纵轴可见音域（半音）
        self._pitch_lo = 21
        self._pitch_hi = 108
        # 节拍网格：BPM 决定拍线间距
        self._bpm = 120.0
        self._beats_per_bar = 4
        # 拖动播放指针
        self._dragging_playhead = False
        # 静态背景缓存（网格 + 全部音符块 + 叠加层）：仅在数据 / 节拍 / zoom /
        # 滚动位置 / 音域 / 视口尺寸变化时重新生成，播放头每帧单独贴出。
        self._bg_pixmap: QPixmap | None = None
        self._cache_key: tuple | None = None
        # 音轨按起点排序后的二分索引缓存：track_idx -> (id(notes), len(notes), sorted_notes, starts, prefix_max_end)
        self._track_index: dict[int, tuple[int, int, list, list[float], list[float]]] = {}
        self.setMouseTracking(True)

    # ------------------------------------------------------------------
    # 数据
    # ------------------------------------------------------------------
    def set_project(self, project) -> None:
        self._project = project
        self._track_index.clear()
        if project is not None:
            palette = list(TRACK_PALETTE)
            self._track_colors = {
                i: palette[i % len(palette)] for i, _t in enumerate(project.tracks)
            }
            self._update_pitch_window(project)
            if project.tempo and project.tempo > 0:
                self._bpm = float(project.tempo)
        self.update()

    def set_bpm(self, bpm: float) -> None:
        """改变节拍网格密度；不移动任何音符（音符时间单位是秒）。"""
        bpm = float(bpm or 0.0)
        if bpm <= 0:
            return
        self._bpm = max(20.0, min(400.0, bpm))
        self.update()

    def bpm(self) -> float:
        return self._bpm

    def _update_pitch_window(self, project: MidiProject) -> None:
        """默认把纵轴对准工程实际音域（至少 12 个半音），可再滚动浏览整架钢琴。"""
        pitches = [n.pitch for t in project.tracks for n in t.notes]
        if not pitches:
            self._pitch_lo, self._pitch_hi = 21, 108
            return
        lo = max(0, min(pitches) - 2)
        hi = min(127, max(pitches) + 2)
        if hi - lo < 12:
            mid = (lo + hi) // 2
            lo = max(0, mid - 6)
            hi = min(127, lo + 12)
            lo = max(0, hi - 12)
        self._pitch_lo, self._pitch_hi = lo, hi

    def set_pitch_window(self, lo: int, hi: int) -> None:
        lo = max(0, min(127, int(lo)))
        hi = max(lo + 1, min(127, int(hi)))
        self._pitch_lo, self._pitch_hi = lo, hi
        self.update()

    def pitch_window(self) -> tuple[int, int]:
        return self._pitch_lo, self._pitch_hi

    def set_time_total(self, seconds: float) -> None:
        """设置全局时间轴时长（原曲 / MIDI 的最大值）。"""
        val = float(seconds or 0.0)
        if val != val or val == float("inf") or val == float("-inf"):
            val = 0.0
        self._time_total = max(0.0, val) or None
        self.update()

    def set_position(self, seconds: float) -> None:
        new = max(0.0, float(seconds))
        if new == self._position:
            return
        old_x = self.x_of(self._position)
        self._position = new
        new_x = self.x_of(new)
        # 世界条带或已缓存视口模式下局部刷新播放头扫过的脏矩形；拖动圆点手柄额外留足半径余量
        if self._bg_pixmap is not None and abs(new_x - old_x) <= self.width():
            pad = 7 if self._dragging_playhead else 4
            x0 = max(0, int(min(old_x, new_x)) - pad)
            x1 = min(self.width(), int(max(old_x, new_x)) + pad + 1)
            if x1 > x0:
                self.update(x0, 0, x1 - x0, self.height())
                return
        self.update()

    def set_zoom(self, zoom: float) -> None:
        self._zoom = max(0.05, min(20.0, float(zoom)))
        self.update()

    def set_scroll(self, fraction: float) -> None:
        self._scroll = max(0.0, min(1.0, float(fraction)))
        self.update()

    def zoom(self) -> float:
        return self._zoom

    def scroll(self) -> float:
        return self._scroll

    def fit(self) -> None:
        self._zoom = 1.0
        self._scroll = 0.0
        self.update()

    def total_seconds(self) -> float:
        if self._time_total and self._time_total > 0:
            return float(self._time_total)
        if self._project is None:
            return 0.0
        return max(0.0, float(self._project.duration))

    # ------------------------------------------------------------------
    # 坐标换算
    # ------------------------------------------------------------------
    def _draw_w(self) -> float:
        """内容区宽度：去掉左右留白后的可映射宽度。"""
        return max(1.0, self.width() - 2.0 * _MARGIN)

    def scroll_offset_px(self) -> float:
        """已滚动的内容像素 = scroll × 内容总宽 × (zoom-1)。"""
        return self._scroll * self._draw_w() * (self._zoom - 1.0)

    def x_of(self, seconds: float) -> float:
        """把时间映射为画布 x 坐标：内容原点 + 时间比例 × 内容总宽 × zoom − 滚动偏移。"""
        total = self.total_seconds()
        if total <= 0:
            return 0.0
        draw_w = self._draw_w()
        return (
            _MARGIN
            + (seconds / total) * draw_w * self._zoom
            - self.scroll_offset_px()
        )

    def seconds_at(self, x: float) -> float:
        """画布 x 坐标反推时间：滚动偏移 + 点击偏移，再按内容总宽 ÷ zoom 折算。"""
        total = self.total_seconds()
        if total <= 0:
            return 0.0
        draw_w = self._draw_w()
        span = draw_w * self._zoom
        if span <= 0:
            return 0.0
        frac = (self.scroll_offset_px() + (x - _MARGIN)) / span
        return max(0.0, min(total, frac * total))

    def visible_fraction(self) -> float:
        """当前可视窗口占整首的比例（zoom<=1 时为 1）。"""
        return 1.0 if self._zoom <= 1.0 else 1.0 / self._zoom

    def visible_start(self) -> float:
        return self._scroll * (self.total_seconds() - self.visible_seconds())

    def visible_seconds(self) -> float:
        total = self.total_seconds()
        if total <= 0:
            return 0.0
        return min(total, total / self._zoom if self._zoom > 0 else total)

    def position_x_frac(self) -> float:
        """播放头相对画布的可视 x 比例（0..1，可能超出）。"""
        total = self.total_seconds()
        if total <= 0 or self._zoom <= 0:
            return 0.0
        return (self._position / total) * self._zoom - self._scroll * (self._zoom - 1.0)

    def playhead_x(self) -> float:
        return self.x_of(self._position)

    def playhead_behind_window(self) -> bool:
        """播放头是否已滚出内容区左侧。

        高倍率缩放时若 scroll 停在高位（手动滚到尾部 / 切换歌曲后未归位），
        播放头会落在可视窗口左边之外，此时点击画布会按「滚动偏移 + 点击偏移」
        直接换算到曲尾附近。出现这种情况先把视口拉回播放头。
        """
        return self.playhead_x() < _MARGIN

    def near_playhead(self, pos: QPointF) -> bool:
        """按下位置是否落在播放指针上（用于抓取拖动）。"""
        if self.total_seconds() <= 0:
            return False
        return abs(float(pos.x()) - self.playhead_x()) <= _PLAYHEAD_GRAB_PX

    def center_on(self, seconds: float) -> None:
        total = self.total_seconds()
        if total <= 0 or self._zoom <= 1.0:
            self._scroll = 0.0
            self.update()
            return
        frac = max(0.0, min(1.0, seconds / total))
        self._scroll = max(0.0, min(1.0, (frac * self._zoom - 0.5) / (self._zoom - 1.0)))
        self.update()

    def follow_scroll(self, seconds: float, *, min_px: float = 1.0) -> bool:
        """DAW 风格跟随：指针到中间后锁定，时间轴向左滚。

        返回是否真的改变了滚动位置（用于决定是否需要通知外部同步）。
        只允许滚动量单调增加，避免播放头向左回跳；末尾滚动到 1 后
        指针自然继续右移到尾部。
        """
        total = self.total_seconds()
        if total <= 0 or self._zoom <= 1.0:
            return False
        frac = max(0.0, min(1.0, seconds / total))
        desired = max(0.0, min(1.0, (frac * self._zoom - 0.5) / (self._zoom - 1.0)))
        if desired <= self._scroll:
            return False
        # 小于 1 像素的滚动不触发重绘，避免抖动
        px = (desired - self._scroll) * self._draw_w() * (self._zoom - 1.0)
        if px < min_px:
            return False
        self._scroll = desired
        self.update()
        return True

    def ensure_position_visible(self, seconds: float, margin: float = 0.08) -> None:
        """最小幅度滚动，使 seconds 落入可视窗口（供手动定位后调用）。

        内容坐标 u = (seconds / total) × zoom，可视窗口恒为
        ``[scroll × (zoom-1), scroll × (zoom-1) + 1]``（宽度恒为 1），
        因此边界判断必须用 scroll × (zoom-1) 而不是 scroll 本身。
        """
        total = self.total_seconds()
        if self._zoom <= 1.0 or total <= 0:
            self._scroll = 0.0
            self.update()
            return
        span = self._zoom - 1.0
        u = (seconds / total) * self._zoom
        left = self._scroll * span
        if u < left + margin:
            self._scroll = max(0.0, (u - margin) / span)
        elif u > left + 1.0 - margin:
            self._scroll = min(1.0, (u - (1.0 - margin)) / span)
        self.update()

    # ------------------------------------------------------------------
    # 绘制
    # ------------------------------------------------------------------
    def clear_cache(self) -> None:
        """丢弃静态背景缓存（重新导入 / 清空工程 / 切换结果时调用）。"""
        self._bg_pixmap = None
        self._cache_key = None
        self._track_index.clear()

    def _get_track_index(
        self, ti: int, track
    ) -> tuple[list, list[float], list[float]]:
        """返回音轨按 start 排序后的二分裁剪索引，并随 list 变更自动重建。"""
        notes = track.notes
        nid = id(notes)
        nlen = len(notes)
        cached = self._track_index.get(ti)
        if cached is not None and cached[0] == nid and cached[1] == nlen:
            return cached[2], cached[3], cached[4]
        sorted_notes = sorted(notes, key=lambda n: n.start)
        starts: list[float] = []
        prefix_max_end: list[float] = []
        max_end = 0.0
        for n in sorted_notes:
            starts.append(n.start)
            eff_end = n.end if n.end > n.start + 0.02 else n.start + 0.02
            if eff_end > max_end:
                max_end = eff_end
            prefix_max_end.append(max_end)
        self._track_index[ti] = (nid, nlen, sorted_notes, starts, prefix_max_end)
        return sorted_notes, starts, prefix_max_end

    def _visible_notes_for_range(
        self, ti: int, track, t_lo: float, t_hi: float
    ) -> list:
        """O(log N + K) 返回与时间区间 [t_lo, t_hi] 相交的音符。"""
        sorted_notes, starts, prefix_max_end = self._get_track_index(ti, track)
        if not sorted_notes:
            return []
        right_idx = bisect.bisect_right(starts, t_hi)
        if right_idx <= 0:
            return []
        left_idx = bisect.bisect_right(prefix_max_end, t_lo, 0, right_idx)
        return sorted_notes[left_idx:right_idx]

    def _static_cache_key(self) -> tuple:
        """静态背景的唯一标识。

        世界条带模式下**不含 scroll**：滚动只改变贴图偏移，条带本身不变，
        因此播放跟随滚动（每帧都在滚）不再触发重建；只有数据 / 节拍 /
        zoom / 音域 / 视口尺寸变化时才重绘。
        """
        project = self._project
        if self._use_world_strip():
            scroll_key = ("strip", round(self._world_width(), 3))
        else:
            scroll_key = ("view", round(self._scroll, 8))
        return (
            id(project),
            round(self.total_seconds(), 4),
            self._bpm,
            self._beats_per_bar,
            self._pitch_lo,
            self._pitch_hi,
            round(self._zoom, 6),
            scroll_key,
            self.width(),
            self.height(),
            round(float(self.devicePixelRatioF()), 3),
            0 if project is None else sum(len(t.notes) for t in project.tracks),
        )

    # 世界条带最大物理像素宽：防止高 DPI 下分配巨型位图，超长工程回退按视口二分裁剪绘制。
    _WORLD_STRIP_MAX_PX = 12000.0
    _WORLD_STRIP_MAX_PHYS_PX = 12000.0

    def _px_per_sec(self) -> float:
        """每秒占多少逻辑像素（由 zoom 与内容宽推导）。"""
        total = self.total_seconds()
        if total <= 0:
            return 0.0
        return self._zoom * self._draw_w() / total

    def _world_x(self, seconds: float) -> float:
        """世界横坐标：与 :meth:`x_of` 完全相同的浮点表达式（不含滚动偏移）。

        刻意复用 ``(sec/total)*draw_w*zoom`` 的运算顺序：若改用
        ``sec * px_per_sec``，最后几位尾数不同，再经 ``int()`` 截断时可能
        差 1 个像素，导致条带贴图与视口直绘出现竖线错位。
        """
        total = self.total_seconds()
        if total <= 0:
            return 0.0
        draw_w = self._draw_w()
        return (seconds / total) * draw_w * self._zoom

    def _world_width(self) -> float:
        """整首对应的像素宽：zoom × 内容宽。"""
        total = self.total_seconds()
        if total <= 0:
            return float(max(1, self.width()))
        return total * self._px_per_sec()

    def _use_world_strip(self) -> bool:
        """能否把静态层预渲染成与滚动无关的「世界条带」。

        无 MIDI 数据时不走条带：那条分支只画一行居中的占位文字，条带宽度
        会退化成整首时长对应的像素（甚至 1px），文字反而被裁掉。
        """
        if self._project is None:
            return False
        dpr = max(1.0, float(self.devicePixelRatioF()))
        return self._world_width() * dpr <= self._WORLD_STRIP_MAX_PHYS_PX

    def _new_cache_pixmap(self) -> QPixmap:
        """按当前模式（世界条带 / 视口）创建一张空缓存图。"""
        dpr = max(1.0, float(self.devicePixelRatioF()))
        if self._use_world_strip():
            w = max(1, int(round(self._world_width() * dpr)))
        else:
            w = max(1, int(round(self.width() * dpr)))
        h = max(1, int(round(self.height() * dpr)))
        pixmap = QPixmap(w, h)
        pixmap.setDevicePixelRatio(dpr)
        pixmap.fill(Qt.GlobalColor.transparent)
        return pixmap

    def _render_static_into(self, pixmap: QPixmap) -> None:
        """把与播放头、滚动无关的静态内容（网格 + 音符 + 叠加层）画进缓存图。

        世界条带模式：横坐标 = 时间 × 每秒像素，与 scroll 无关；贴图时按
        ``scroll_offset_px()`` 平移即可，播放跟随滚动不再需要重绘。
        """
        painter = QPainter(pixmap)
        dpr = max(1.0, float(pixmap.devicePixelRatioF()))
        logic_w = max(1.0, pixmap.width() / dpr)
        logic_h = max(1.0, pixmap.height() / dpr)
        rect = QRectF(0.0, 0.0, logic_w, logic_h)
        painter.fillRect(rect, COLORS["bg"])
        project = self._project
        if project is None:
            painter.setPen(QColor(COLORS["text_muted"]))
            painter.drawText(
                rect, Qt.AlignmentFlag.AlignCenter, "暂无 MIDI 数据"
            )
            painter.end()
            return

        total = self.total_seconds() or max(1e-6, float(project.duration))
        draw_w = self._draw_w()
        scale = (draw_w * self._zoom / total) if total > 0 else 0.0
        top = 8.0
        bottom = logic_h - 8.0
        draw_h = max(1.0, bottom - top)
        lo = self._pitch_lo
        hi = self._pitch_hi
        span = max(1, hi - lo + 1)
        row_h = draw_h / span
        h_px = max(2, int(max(2.0, row_h - 2.0)))

        if self._use_world_strip():
            # ── 时间网格（世界坐标，整首范围）──
            self._draw_time_grid_world(painter, logic_w, top, bottom)

            # 每八度一条横线（左右留白与视口模式一致）
            painter.setPen(QPen(QColor(_PIANO_GRID), 1))
            for note in range(lo, hi + 1):
                y = top + (hi - note) * row_h
                if note % 12 == 0:
                    painter.drawLine(
                        int(_MARGIN), int(y), int(logic_w - _MARGIN), int(y)
                    )

            # ── 音符：循环外预计算缩放因子，避免重复查 project.duration ──
            world_right = logic_w
            total_notes = sum(len(t.notes) for t in project.tracks)
            use_rounded = row_h >= 10.0 and total_notes < 1000
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, use_rounded)
            for ti, track in enumerate(project.tracks):
                color = QColor(self._track_colors.get(ti, COLORS["accent"]))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(color)
                for note in track.notes:
                    pitch = note.pitch
                    if pitch < lo or pitch > hi:
                        continue
                    x0 = note.start * scale
                    dur = note.duration
                    x1 = (note.start + (dur if dur > 0.02 else 0.02)) * scale
                    if x1 <= 0.0 or x0 >= world_right:
                        continue
                    if x0 < 0.0:
                        x0 = 0.0
                    if x1 > world_right:
                        x1 = world_right
                    y = int(top + (hi - pitch) * row_h + 1.0)
                    w_px = max(2, int(x1 - x0))
                    if use_rounded:
                        painter.drawRoundedRect(int(x0), y, w_px, h_px, 2, 2)
                    else:
                        painter.drawRect(int(x0), y, w_px, h_px)
            painter.end()
            return

        # ── 回退：超长工程按当前视口二分裁剪重绘 ──
        left = _MARGIN
        right = logic_w - _MARGIN
        self._draw_time_grid(painter, left, right, top, bottom)
        painter.setPen(QPen(QColor(_PIANO_GRID), 1))
        for note in range(lo, hi + 1):
            y = top + (hi - note) * row_h
            if note % 12 == 0:
                painter.drawLine(int(left), int(y), int(right), int(y))

        scroll_px = self.scroll_offset_px()
        x_origin = _MARGIN - scroll_px
        vis_start = self.visible_start()
        vis_end = vis_start + self.visible_seconds()
        vis_batches: list[tuple[int, list]] = []
        vis_count = 0
        for ti, track in enumerate(project.tracks):
            vis_notes = self._visible_notes_for_range(ti, track, vis_start, vis_end)
            if vis_notes:
                vis_batches.append((ti, vis_notes))
                vis_count += len(vis_notes)
        use_rounded = row_h >= 10.0 and vis_count < 1000
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, use_rounded)
        for ti, vis_notes in vis_batches:
            color = QColor(self._track_colors.get(ti, COLORS["accent"]))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            for note in vis_notes:
                pitch = note.pitch
                if pitch < lo or pitch > hi:
                    continue
                dur = note.duration
                eff_end = note.end if dur > 0.02 else note.start + 0.02
                if eff_end < vis_start:
                    continue
                x0 = x_origin + note.start * scale
                x1 = x_origin + eff_end * scale
                if x1 <= left or x0 >= right:
                    continue
                y = int(top + (hi - pitch) * row_h + 1.0)
                w_px = max(2, int(x1 - x0))
                if use_rounded:
                    painter.drawRoundedRect(int(x0), y, w_px, h_px, 2, 2)
                else:
                    painter.drawRect(int(x0), y, w_px, h_px)
        painter.end()

    @staticmethod
    def _blit_pixmap_region(
        painter: QPainter,
        pixmap: QPixmap,
        dst_clip: QRectF,
        origin_x: float,
    ) -> None:
        """仅拷贝与脏区相交的 pixmap 局部物理像素，避免 30 FPS 整幅条带提交。"""
        if dst_clip.isEmpty() or pixmap.isNull():
            return
        dpr = max(1.0, float(pixmap.devicePixelRatioF()))
        pm_logic_w = pixmap.width() / dpr
        pm_logic_h = pixmap.height() / dpr
        src_logic = QRectF(
            dst_clip.x() - origin_x,
            dst_clip.y(),
            dst_clip.width(),
            dst_clip.height(),
        ).intersected(QRectF(0.0, 0.0, pm_logic_w, pm_logic_h))
        if src_logic.isEmpty():
            return
        dst_rect = QRectF(
            origin_x + src_logic.x(),
            src_logic.y(),
            src_logic.width(),
            src_logic.height(),
        )
        src_phys = QRectF(
            src_logic.x() * dpr,
            src_logic.y() * dpr,
            src_logic.width() * dpr,
            src_logic.height() * dpr,
        )
        painter.drawPixmap(dst_rect, pixmap, src_phys)

    def paintEvent(self, event) -> None:  # noqa: N802
        """贴出静态背景缓存，再单独画一条播放头竖线。

        上千个音符块只在数据 / zoom / 尺寸变化时重绘一次；播放头每帧只画
        一条线（配合脏矩形局部刷新），播放跟随滚动也不再重建整幅缓存。
        """
        project = self._project
        key = self._static_cache_key()
        strip = self._use_world_strip()
        if (
            self._bg_pixmap is None
            or self._cache_key != key
            or self._bg_pixmap.isNull()
        ):
            pixmap = self._new_cache_pixmap()
            self._render_static_into(pixmap)
            self._bg_pixmap = pixmap
            self._cache_key = key

        painter = QPainter(self)
        er = event.rect()
        w, h = self.width(), self.height()
        dirty = QRectF(er) if (0 < er.width() < w or 0 < er.height() < h) else QRectF(0.0, 0.0, float(w), float(h))
        if 0 < er.width() < w or 0 < er.height() < h:
            painter.setClipRect(er)
        if strip and project is not None:
            # 条带横坐标 = 时间 × 每秒像素；屏幕 x = 内容原点 + 世界 x − 滚动偏移
            src_x = self.scroll_offset_px()
            painter.fillRect(dirty, COLORS["bg"])
            clip_rect = QRectF(_MARGIN, 0.0, self._draw_w(), float(h)).intersected(dirty)
            self._blit_pixmap_region(painter, self._bg_pixmap, clip_rect, _MARGIN - src_x)
        else:
            self._blit_pixmap_region(painter, self._bg_pixmap, dirty, 0.0)
        if project is None:
            painter.end()
            return
        top = 8.0
        bottom = self.height() - 8.0
        # ── 播放头（拖动手柄加粗，便于抓取）──
        x = self.playhead_x()
        width = 3 if self._dragging_playhead else 2
        painter.setPen(QPen(QColor(_PLAYHEAD), width))
        painter.drawLine(int(x), int(top), int(x), int(bottom))
        if self._dragging_playhead:
            painter.setBrush(QColor(_PLAYHEAD))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(x, top + 4.0), 4.0, 4.0)
        painter.end()

    def _draw_time_grid_world(
        self, painter: QPainter, world_right: float, top: float, bottom: float
    ) -> None:
        """世界坐标下的拍线 / 小节线（与滚动无关，整首只画一次）。"""
        bpm = max(20.0, float(self._bpm))
        beat = 60.0 / bpm
        bar = beat * max(1, self._beats_per_bar)
        total = self.total_seconds()
        px_per_sec = self._px_per_sec()
        if total <= 0 or px_per_sec <= 0:
            return
        px_per_beat = beat * px_per_sec
        px_per_bar = px_per_beat * self._beats_per_bar
        if px_per_beat >= 6.0:
            step = beat
        elif px_per_bar >= 6.0:
            step = bar
        else:
            step = bar * 4.0

        beat_pen = QPen(QColor(_PIANO_GRID), 1)
        bar_pen = QPen(QColor(COLORS["border_strong"]), 1)
        t = 0.0
        guard = 0
        while t <= total + 1e-9 and guard < 4000:
            guard += 1
            x = self._world_x(t)
            if x > world_right + 2:
                break
            is_bar = abs((t / bar) - round(t / bar)) < 1e-6
            painter.setPen(bar_pen if is_bar else beat_pen)
            painter.drawLine(int(x), int(top), int(x), int(bottom))
            t += step

    def _draw_time_grid(self, painter: QPainter, left, right, top, bottom) -> None:
        """按 BPM 绘制拍线 / 小节线；过密时自动降级为只画小节或每 4 小节。"""
        bpm = max(20.0, float(self._bpm))
        beat = 60.0 / bpm
        bar = beat * max(1, self._beats_per_bar)
        total = self.total_seconds()
        if total <= 0:
            return
        draw_w = self._draw_w()
        scale = draw_w * self._zoom / total
        px_per_beat = beat * scale
        px_per_bar = px_per_beat * self._beats_per_bar

        if px_per_beat >= 6.0:
            step = beat
        elif px_per_bar >= 6.0:
            step = bar
        else:
            step = bar * 4.0

        beat_pen = QPen(QColor(_PIANO_GRID), 1)
        bar_pen = QPen(QColor(COLORS["border_strong"]), 1)
        x_origin = _MARGIN - self.scroll_offset_px()
        # 从可视区起点对齐到步长，超出右侧立即 break
        start = max(0.0, self.visible_start())
        t = (int(start / step)) * step
        guard = 0
        while t <= total + 1e-9 and guard < 4000:
            guard += 1
            x = x_origin + t * scale
            if x > right + 2:
                break
            if x >= left - 2:
                is_bar = abs((t / bar) - round(t / bar)) < 1e-6
                painter.setPen(bar_pen if is_bar else beat_pen)
                painter.drawLine(int(x), int(top), int(x), int(bottom))
            t += step

    # ------------------------------------------------------------------
    # 鼠标
    # ------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self.near_playhead(event.position()):
            # 抓指针：进入拖动模式，不立即跳转（避免一按就跳走）
            self._dragging_playhead = True
            self.playheadDragStarted.emit()
            self.update()
            event.accept()
            return
        self.canvasSeekRequested.emit(self.seconds_at(event.position().x()))

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._dragging_playhead:
            seconds = self.seconds_at(event.position().x())
            self.set_position(seconds)
            self.canvasSeekRequested.emit(seconds)
            event.accept()
            return
        # 悬停在指针附近时给出手型光标，提示可以拖动
        near = self.near_playhead(event.position())
        self.setCursor(
            Qt.CursorShape.SizeHorCursor if near else Qt.CursorShape.ArrowCursor
        )
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._dragging_playhead:
            self._dragging_playhead = False
            seconds = self.seconds_at(event.position().x())
            self.set_position(seconds)
            self.playheadDragFinished.emit(seconds)
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        self._dragging_playhead = False
        super().focusOutEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802
        self._dragging_playhead = False
        super().hideEvent(event)


class PianoRoll(QWidget):
    """钢琴卷帘 + 缩放/滚动/进度条控制。"""

    zoomChanged = Signal(float)
    scrollChanged = Signal(float)
    # 用户拖动进度条 / 点击 / 拖指针定位 → 目标时间比例
    seekRequested = Signal(float)

    def __init__(self, parent=None, height: int = 240):
        super().__init__(parent)
        self._canvas = _RollCanvas(self, height=height)
        self._canvas.canvasSeekRequested.connect(self._on_canvas_seek)
        self._canvas.playheadDragStarted.connect(self._on_playhead_drag_started)
        self._canvas.playheadDragFinished.connect(self._on_playhead_drag_finished)

        self._pitch_bar = QScrollBar(Qt.Orientation.Vertical, self)
        self._pitch_bar.setRange(0, 0)
        self._pitch_bar.setVisible(False)
        self._pitch_bar.setToolTip("纵向音域浏览")
        self._pitch_bar.valueChanged.connect(self._on_pitch_bar)
        self._btn_fit = QPushButton("适应整首", self)
        self._btn_fit.setMinimumWidth(
            self._btn_fit.fontMetrics().horizontalAdvance("适应整首") + 34
        )
        self._btn_fit.clicked.connect(self._fit)

        self._zoom_slider = QSlider(Qt.Orientation.Horizontal, self)
        self._zoom_slider.setRange(10, 200)
        self._zoom_slider.setValue(10)
        self._zoom_slider.setFixedWidth(112)
        self._zoom_slider.setToolTip("水平缩放（1.0× = 整首宽度）")
        self._zoom_label = QLabel("1.0×", self)
        self._zoom_label.setMinimumWidth(
            self._zoom_label.fontMetrics().horizontalAdvance("10.0×") + 8
        )
        self._zoom_slider.valueChanged.connect(self._on_zoom_value)

        self._btn_locate = QPushButton("定位播放头", self)
        self._btn_locate.setMinimumWidth(
            self._btn_locate.fontMetrics().horizontalAdvance("定位播放头") + 34
        )
        self._btn_locate.clicked.connect(self._locate_playhead)

        self._follow_box = QCheckBox("跟随播放", self)
        self._follow_box.setChecked(True)
        self._follow_box.setToolTip(
            "放大后播放时，指针到视口中间即锁定，时间轴自动向左滚动"
        )

        self._scroll_bar = QScrollBar(Qt.Orientation.Horizontal, self)
        self._scroll_bar.setRange(0, 1000)
        self._scroll_bar.setEnabled(False)
        self._scroll_bar.setToolTip("手动水平滚动（会暂停自动跟随约 1 秒）")
        self._scroll_bar.valueChanged.connect(self._on_scroll_bar)

        # 播放进度条：点击轨道直接跳转 + 按住滑块连续定位
        self._progress_bar = SeekSlider(self)
        self._progress_bar.setFixedHeight(18)
        self._progress_bar.setToolTip("点击轨道任意位置立即跳转，或按住滑块拖动定位")
        self._progress_bar.seekRequested.connect(self._on_progress_seek)
        self._progress_bar.valueChanged.connect(self._on_progress_value)
        self._progress_bar.sliderPressed.connect(self._on_progress_pressed)
        self._progress_bar.sliderReleased.connect(self._on_progress_slider_released)
        self._dragging = False
        self._drag_value = 0
        self._total_seconds = 0.0
        # 自动跟随冷却：用户手动滚动 / 拖动定位后短暂关闭跟随
        self._follow_suspended_until = 0.0
        self._dragging_playhead = False

        self._time_label = QLabel("00:00.000 / 00:00.000", self)
        self._time_label.setMinimumWidth(
            self._time_label.fontMetrics().horizontalAdvance("00:00.000 / 00:00.000") + 8
        )
        self._time_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._time_label.setToolTip("当前播放位置 / 时间轴总时长")

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(8)
        controls.addWidget(self._btn_fit)
        controls.addWidget(self._btn_locate)
        controls.addWidget(self._zoom_slider)
        controls.addWidget(self._zoom_label)
        controls.addStretch(1)

        canvas_row = QHBoxLayout()
        canvas_row.setContentsMargins(0, 0, 0, 0)
        canvas_row.setSpacing(2)
        canvas_row.addWidget(self._canvas, 1)
        canvas_row.addWidget(self._pitch_bar)

        # 进度条与时间显示同一行：把时间文本从控制行移下来，
        # 卷帘最小宽度因此减少约 150px，窗口才能缩到笔记本屏幕宽度。
        progress_row = QHBoxLayout()
        progress_row.setContentsMargins(0, 0, 0, 0)
        progress_row.setSpacing(8)
        progress_row.addWidget(self._progress_bar, 1)
        progress_row.addWidget(self._time_label)

        # 滚动条与跟随开关同一行：控制行只放按钮，避免宽度被撑爆
        scroll_row = QHBoxLayout()
        scroll_row.setContentsMargins(0, 0, 0, 0)
        scroll_row.setSpacing(8)
        scroll_row.addWidget(self._scroll_bar, 1)
        scroll_row.addWidget(self._follow_box)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(controls)
        layout.addLayout(canvas_row, 1)
        layout.addLayout(progress_row)
        layout.addLayout(scroll_row)

    # ------------------------------------------------------------------
    # 属性
    # ------------------------------------------------------------------
    def set_project(self, project) -> None:
        self._canvas.set_project(project)
        self._total_seconds = self._canvas.total_seconds()
        self._update_time_label()
        if self._canvas.zoom() <= 1.0:
            self._scroll_bar.setEnabled(False)
            self._scroll_bar.setValue(0)
        self._update_progress_bar()
        self._update_pitch_bar()

    def set_bpm(self, bpm: float) -> None:
        """改变节拍网格（不影响音符位置）。"""
        self._canvas.set_bpm(bpm)

    def set_time_total(self, seconds: float) -> None:
        """设置全局时间轴时长（原曲 / MIDI 的最大值），与原曲波形保持一致。"""
        self._canvas.set_time_total(seconds)
        self._total_seconds = self._canvas.total_seconds()
        self._update_time_label()
        self._update_progress_bar()
        self._update_scroll_bar()

    def set_pitch_window(self, lo: int, hi: int) -> None:
        self._canvas.set_pitch_window(lo, hi)
        self._update_pitch_bar()

    def _update_pitch_bar(self) -> None:
        lo, hi = self._canvas.pitch_window()
        span = max(1, hi - lo + 1)
        max_lo = max(0, 127 - span + 1)
        self._pitch_bar.blockSignals(True)
        self._pitch_bar.setRange(0, max_lo)
        self._pitch_bar.setValue(lo)
        self._pitch_bar.setVisible(max_lo > 0)
        self._pitch_bar.blockSignals(False)

    def _on_pitch_bar(self, value: int) -> None:
        lo, hi = self._canvas.pitch_window()
        span = max(1, hi - lo + 1)
        self._canvas.set_pitch_window(value, value + span - 1)

    def _on_canvas_seek(self, seconds: float) -> None:
        """点击卷帘 / 拖动播放指针 → 发出时间比例请求并立即更新播放头。"""
        total = self._total_seconds or self._canvas.total_seconds()
        if total <= 0:
            return
        fraction = max(0.0, min(1.0, seconds / total))
        self.seekRequested.emit(fraction)
        self.set_position(seconds)

    def _on_playhead_drag_started(self) -> None:
        self._dragging_playhead = True
        self._suspend_follow()

    def _on_playhead_drag_finished(self, seconds: float) -> None:
        self._dragging_playhead = False
        self._suspend_follow()
        self.set_position_manual(seconds)

    def _suspend_follow(self) -> None:
        """用户手动操作后短暂关闭自动跟随，避免两者打架。"""
        self._follow_suspended_until = time.monotonic() + _FOLLOW_COOLDOWN_S

    def clear_cache(self) -> None:
        """清空卷帘静态背景缓存（重新导入 / 释放资源时调用）。"""
        self._canvas.clear_cache()

    def _follow_active(self) -> bool:
        if not self._follow_box.isChecked():
            return False
        if self._dragging_playhead or self._dragging:
            return False
        return time.monotonic() >= self._follow_suspended_until

    def set_position(self, seconds: float) -> None:
        """播放中更新播放头；放大且跟随开启时按 DAW 方式锁定中间。

        先处理「播放头已滚出内容区左侧」：scroll 停在高位时 follow_scroll 只允许
        单调增大、无法把视口拉回来，画面会停在曲尾，点击换算也就落到曲尾。
        """
        self._canvas.set_position(seconds)
        self._update_progress_bar()
        self._update_time_label()
        if self._follow_active() and self._canvas.zoom() > 1.0:
            if self._canvas.playhead_behind_window():
                self._canvas.ensure_position_visible(seconds)
                self._update_scroll_bar()
                return
            if self._canvas.follow_scroll(seconds):
                self._update_scroll_bar()

    def set_position_manual(self, seconds: float) -> None:
        """手动定位：保证播放头可见，但不受「跟随播放」开关限制。"""
        self._canvas.set_position(seconds)
        self._canvas.ensure_position_visible(seconds)
        self._update_progress_bar()
        self._update_time_label()
        self._update_scroll_bar()

    def set_total_seconds(self, seconds: float) -> None:
        self._total_seconds = max(0.0, float(seconds))
        self._update_time_label()

    def position(self) -> float:
        return self._canvas._position

    def set_zoom(self, zoom: float) -> None:
        self._canvas.set_zoom(zoom)
        value = int(round(zoom * 10))
        if self._zoom_slider.value() != value:
            self._zoom_slider.setValue(value)
        self._zoom_label.setText(f"{zoom:.1f}×")
        self._update_scroll_bar()
        self.zoomChanged.emit(zoom)

    def set_scroll(self, fraction: float) -> None:
        self._canvas.set_scroll(fraction)
        self._update_scroll_bar()
        self.scrollChanged.emit(float(fraction))

    # ------------------------------------------------------------------
    def _fit(self) -> None:
        self._canvas.fit()
        self._zoom_slider.setValue(10)
        self._zoom_label.setText("1.0×")
        self._update_scroll_bar()
        self.zoomChanged.emit(self._canvas.zoom())

    def _locate_playhead(self) -> None:
        self._canvas.center_on(self._canvas._position)
        self._update_scroll_bar()

    def _on_zoom_value(self, value: int) -> None:
        zoom = max(0.1, value / 10.0)
        self._canvas.set_zoom(zoom)
        self._zoom_label.setText(f"{zoom:.1f}×")
        self._update_scroll_bar()
        self.zoomChanged.emit(zoom)

    def _on_scroll_bar(self, value: int) -> None:
        fraction = value / 1000.0
        self._canvas.set_scroll(fraction)
        # 只要是滚动条自己发出的变化（拖动、点击槽位、滚轮），就当成用户操作，
        # 暂时关闭自动跟随；本类内部的 _update_scroll_bar 会 blockSignals，不会走到这里。
        if self.sender() is self._scroll_bar:
            self._suspend_follow()
        self.scrollChanged.emit(float(fraction))

    def _update_scroll_bar(self) -> None:
        enabled = self._canvas.zoom() > 1.0
        val = int(round(self._canvas.scroll() * 1000)) if enabled else 0
        if self._scroll_bar.isEnabled() != enabled:
            self._scroll_bar.setEnabled(enabled)
        if self._scroll_bar.value() != val:
            self._scroll_bar.blockSignals(True)
            self._scroll_bar.setValue(val)
            self._scroll_bar.blockSignals(False)

    # ------------------------------------------------------------------
    # 进度条
    # ------------------------------------------------------------------
    def _update_progress_bar(self) -> None:
        total = self._total_seconds or self._canvas.total_seconds()
        if total <= 0 or self._progress_bar.is_seeking():
            return
        frac = max(0.0, min(1.0, self._canvas._position / total))
        self._progress_bar.set_position_quietly(int(round(frac * 1000)))

    def _update_time_label(self) -> None:
        total = self._total_seconds or self._canvas.total_seconds()
        text = f"{format_time(self._canvas._position)} / {format_time(total)}"
        if self._time_label.text() != text:
            self._time_label.setText(text)

    def _on_progress_pressed(self) -> None:
        self._dragging = True
        self._drag_value = self._progress_bar.value()

    def _on_progress_value(self, value: int) -> None:
        if not self._progress_bar.is_seeking():
            return
        self._drag_value = value
        total = self._total_seconds or self._canvas.total_seconds()
        target = value / 1000.0 * total
        # 拖动时只更新预览文本，松开才正式跳转
        self._time_label.setText(f"{format_time(target)} / {format_time(total)}")
        self._time_label.setToolTip(f"松开定位到 {format_time(target)}")

    def _on_progress_seek(self, fraction: float) -> None:
        """点击 / 拖动进度条 → 发出来自用户的时间比例请求。"""
        total = self._total_seconds or self._canvas.total_seconds()
        self._drag_value = int(round(fraction * 1000))
        self._time_label.setToolTip("当前播放位置 / 时间轴总时长")
        self._suspend_follow()
        self.seekRequested.emit(fraction)
        if total > 0:
            self._canvas.set_position(fraction * total)
            self._update_time_label()

    def _on_progress_released(self) -> None:
        """松开进度条：按当前值正式定位，并把播放头带回可视区。"""
        self._dragging = False
        fraction = self._progress_bar.ratio()
        self._drag_value = int(round(fraction * 1000))
        total = self._total_seconds or self._canvas.total_seconds()
        self._time_label.setToolTip("当前播放位置 / 时间轴总时长")
        self._suspend_follow()
        self.seekRequested.emit(fraction)
        if total > 0:
            self.set_position_manual(fraction * total)

    def _on_progress_slider_released(self) -> None:
        """真实鼠标松开：SeekSlider 已发过 seekRequested，这里只收尾定位。"""
        self._dragging = False
        total = self._total_seconds or self._canvas.total_seconds()
        self._time_label.setToolTip("当前播放位置 / 时间轴总时长")
        if total > 0:
            self.set_position_manual(self._progress_bar.ratio() * total)


def format_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    minutes = int(seconds // 60)
    rest = seconds - minutes * 60
    return f"{minutes:02d}:{rest:06.3f}"


def midi_duration_from_file(path) -> float:
    """读取 MIDI 文件时长（秒），失败返回 0。"""
    try:
        import mido

        mid = mido.MidiFile(str(path))
        return float(mid.length)
    except Exception:  # noqa: BLE001
        return 0.0
