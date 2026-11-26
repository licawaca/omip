"""生成 omip 应用图标（PNG + 多尺寸 ICO）。

设计：与主界面深海黑曜石蓝（``#0b0e14`` / ``#11151d`` + ``#5b9dff`` / ``#7db2ff``）
严格统一的「钢琴卷帘三和弦 + 精密播放头」矢量图标。
4 倍超采样（1024×1024 QPainter 抗锯齿渲染 + 柔影合成）后 Lanczos 缩放到目标尺寸，
保证 256px 桌面大图与 16px Windows 标题栏/任务栏图标都清透协调。

用法：

    D:\\midi\\.venv\\Scripts\\python.exe tools/make_icon.py

输出：

- ``src/midi_ai/resources/icons/app_icon.png``（256×256 RGBA）
- ``src/midi_ai/resources/icons/app_icon.ico``（16/32/48/64/128/256）
"""

from __future__ import annotations

import os
import pathlib

import numpy as np
from PIL import Image, ImageFilter
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QGuiApplication,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
ICON_DIR = ROOT / "src" / "midi_ai" / "resources" / "icons"
PNG_PATH = ICON_DIR / "app_icon.png"
ICO_PATH = ICON_DIR / "app_icon.ico"

BASE = 256
SUPERSAMPLE = 4
CANVAS = BASE * SUPERSAMPLE  # 1024

ICO_SIZES = [(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]

_QT_APP = None


def _ensure_qt_app() -> None:
    global _QT_APP
    if QGuiApplication.instance() is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        _QT_APP = QGuiApplication([])


def _qimg_to_pil(qimg: QImage) -> Image.Image:
    qimg = qimg.convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = qimg.width(), qimg.height()
    arr = np.frombuffer(qimg.bits(), dtype=np.uint8, count=w * h * 4).reshape((h, w, 4)).copy()
    return Image.fromarray(arr, "RGBA")


def generate_icon(size: int = BASE) -> Image.Image:
    """绘制与深海蓝黑界面一致的「钢琴卷帘三和弦 + 播放头」图标，返回 ``size`` 见方 RGBA 图。"""
    _ensure_qt_app()

    s = CANVAS
    pad = 44.0
    radius = 216.0
    rect = QRectF(pad, pad, s - 2 * pad, s - 2 * pad)
    sq = QPainterPath()
    sq.addRoundedRect(rect, radius, radius)

    # 1. 深海黑曜石圆角底（精确对应界面 bg #0b0e14 / surface #11151d / surface2 #171c27）
    base_q = QImage(s, s, QImage.Format.Format_RGBA8888)
    base_q.fill(Qt.GlobalColor.transparent)
    bp = QPainter(base_q)
    bp.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    bg_grad = QLinearGradient(0, pad, 0, s - pad)
    bg_grad.setColorAt(0.0, QColor("#1b2334"))
    bg_grad.setColorAt(0.45, QColor("#11151d"))
    bg_grad.setColorAt(1.0, QColor("#090c12"))
    bp.fillPath(sq, bg_grad)

    # 极克制的界面同色系蓝色顶光
    spot = QRadialGradient(s * 0.5, pad + (s - 2 * pad) * 0.12, s * 0.62)
    spot.setColorAt(0.0, QColor(91, 157, 255, 34))
    spot.setColorAt(0.5, QColor(91, 157, 255, 9))
    spot.setColorAt(1.0, QColor(0, 0, 0, 0))
    bp.fillPath(sq, spot)

    bp.save()
    bp.setClipPath(sq)
    inner_sq = QPainterPath()
    inner_sq.addRoundedRect(rect.adjusted(4, 4, -4, -4), radius - 4, radius - 4)
    rim_grad = QLinearGradient(0, pad, 0, s - pad)
    rim_grad.setColorAt(0.0, QColor(125, 178, 255, 96))
    rim_grad.setColorAt(0.28, QColor(91, 157, 255, 28))
    rim_grad.setColorAt(0.75, QColor(51, 64, 90, 22))
    rim_grad.setColorAt(1.0, QColor(91, 157, 255, 36))
    bp.setPen(QPen(QBrush(rim_grad), 7.0))
    bp.setBrush(Qt.BrushStyle.NoBrush)
    bp.drawPath(inner_sq)
    bp.restore()

    bp.setPen(QPen(QColor("#2c3850"), 4.0))
    bp.setBrush(Qt.BrushStyle.NoBrush)
    bp.drawPath(sq)
    bp.end()

    # 2. 前景：微弱音高网格 + 界面同色系三阶蓝色 MIDI 音符条 + 柔白播放头
    fg_q = QImage(s, s, QImage.Format.Format_RGBA8888)
    fg_q.fill(Qt.GlobalColor.transparent)
    p = QPainter(fg_q)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    for gy in (284.0, 436.0, 588.0, 740.0):
        p.setPen(QPen(QColor(125, 178, 255, 22), 3.0))
        p.drawLine(QPointF(164.0, gy), QPointF(860.0, gy))

    bars = (
        (212.0, 610.0, 300.0, 110.0, "#3b6fc2", "#284e8e"),
        (364.0, 458.0, 316.0, 110.0, "#64a2ff", "#3e7be0"),
        (512.0, 306.0, 300.0, 110.0, "#9bc6ff", "#5b9dff"),
    )
    for bx, by, bw, bh, c0, c1 in bars:
        bar_path = QPainterPath()
        bar_path.addRoundedRect(QRectF(bx, by, bw, bh), 30.0, 30.0)
        g = QLinearGradient(bx, by, bx, by + bh)
        g.setColorAt(0.0, QColor(c0))
        g.setColorAt(1.0, QColor(c1))
        p.fillPath(bar_path, g)
        p.save()
        p.setClipPath(bar_path)
        p.setPen(QPen(QColor(233, 237, 245, 120), 6.0))
        p.drawLine(QPointF(bx + 18.0, by + 3.0), QPointF(bx + bw - 18.0, by + 3.0))
        p.restore()

    px = 468.0
    # 播放头底层深海暗边隔离，确保竖线穿过中轨音符块时利落清晰
    p.setPen(QPen(QColor(9, 12, 18, 175), 26.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.drawLine(QPointF(px, 214.0), QPointF(px, 816.0))

    pg = QLinearGradient(0, 180.0, 0, 840.0)
    pg.setColorAt(0.0, QColor(238, 243, 255, 245))
    pg.setColorAt(0.65, QColor(218, 231, 255, 215))
    pg.setColorAt(1.0, QColor(125, 178, 255, 70))
    p.setPen(QPen(QBrush(pg), 14.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.drawLine(QPointF(px, 214.0), QPointF(px, 816.0))

    cap = QPainterPath()
    cap.moveTo(px - 36.0, 176.0)
    cap.lineTo(px + 36.0, 176.0)
    cap.lineTo(px + 36.0, 212.0)
    cap.lineTo(px, 248.0)
    cap.lineTo(px - 36.0, 212.0)
    cap.closeSubpath()
    p.fillPath(cap, QColor("#eef3ff"))
    p.end()

    # 3. 轻柔投影合成并裁切在圆角底内
    base = _qimg_to_pil(base_q)
    fg = _qimg_to_pil(fg_q)
    fg_alpha = fg.split()[3]
    sh_alpha = fg_alpha.point(lambda v: int(v * 0.58))
    shadow = Image.new("RGBA", (s, s), (4, 8, 16, 0))
    shadow.putalpha(sh_alpha)
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=26))
    shifted = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    shifted.paste(shadow, (0, 24))

    base_alpha = base.split()[3]
    blank = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    out = Image.alpha_composite(base, Image.composite(shifted, blank, base_alpha))
    out = Image.alpha_composite(out, fg)

    if size != s:
        out = out.resize((size, size), Image.Resampling.LANCZOS)
    return out


def write_icons() -> tuple[pathlib.Path, pathlib.Path]:
    ICON_DIR.mkdir(parents=True, exist_ok=True)
    png = generate_icon(BASE)
    png.save(PNG_PATH, format="PNG")

    ico_base = generate_icon(256)
    ico_base.save(ICO_PATH, format="ICO", sizes=ICO_SIZES)
    return PNG_PATH, ICO_PATH


def main() -> int:
    png, ico = write_icons()
    print(f"PNG: {png} ({png.stat().st_size} bytes)")
    print(f"ICO: {ico} ({ico.stat().st_size} bytes, sizes={[s[0] for s in ICO_SIZES]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
