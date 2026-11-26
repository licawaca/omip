"""界面主题：深海午夜黑曜石暗色体系（原版经典配色恢复）+ 全局 QSS。

设计要点：
- **深海黑曜石四级暗色**：``#0b0e14`` → ``#11151d`` → ``#171c27`` → ``#1f2634``，
  卡片、输入、悬浮逐层自然提亮，既显黑又有通透层次。
- **利落功能高亮**：纯扁平经典蓝 ``#5b9dff`` / ``#7db2ff`` 与语义状态色（绿 / 琥珀 / 红），
  无立体渐变、清晰易读。
- **低饱和高区分度 8 色音轨调色板**：钢琴卷帘与分轨面板共用。
"""

from __future__ import annotations

from PySide6.QtGui import QFont, QFontMetrics

FONT_FAMILY = '"Microsoft YaHei UI", "Segoe UI", sans-serif'
FONT_MONO = '"Cascadia Mono", "JetBrains Mono", Consolas, monospace'


def app_font() -> QFont:
    """全局字体（与 STYLESHEET 里 ``QWidget { font-family / font-size }`` 一致）。

    控件在创建时还没有被 polish，``widget.fontMetrics()`` 拿到的是 Qt 默认字体，
    而 QSS 生效后是 13px 雅黑。提前算文本宽度时用这个函数，避免算小。
    """
    font = QFont("Microsoft YaHei UI")
    font.setPixelSize(13)
    return font


APP_FONT_METRICS = QFontMetrics(app_font())

RADIUS = {"sm": 4, "md": 6, "lg": 10, "pill": 999}

COLORS = {
    # ── 背景层级（原版深海黑曜石暗色） ──
    "bg": "#0b0e14",
    "surface": "#11151d",
    "surface2": "#171c27",
    "surface3": "#1f2634",
    "surface4": "#28303f",
    # ── 边框 / 文本 ──
    "border": "#232b3a",
    "border_strong": "#33405a",
    "text": "#e9edf5",
    "text_dim": "#a8b2c2",
    "text_muted": "#6f7a8c",
    # ── 强调色（原版通透蓝） ──
    "accent": "#5b9dff",
    "accent_hover": "#7db2ff",
    "accent_dim": "#1e3a6e",
    "accent_soft": "rgba(91, 157, 255, 0.14)",
    # ── 主按钮专用 ──
    "primary_bg": "#5b9dff",
    "primary_border": "#5b9dff",
    "primary_hover": "#7db2ff",
    "primary_hover_border": "#7db2ff",
    "primary_pressed": "#1e3a6e",
    "primary_fg": "#ffffff",
    "primary_text": "#e9edf5",
    # ── 状态色 ──
    "success": "#3ddc97",
    "success_dim": "rgba(61, 220, 151, 0.14)",
    "warning": "#f5c451",
    "warning_dim": "rgba(245, 196, 81, 0.14)",
    "danger": "#ff6b6b",
    "danger_dim": "rgba(255, 107, 107, 0.14)",
    # ── 画布 / 波形 / 钢琴卷帘 ──
    "waveform": "#47566f",
    "waveform_dim": "#333e52",
    "playhead": "#7db2ff",
    "selection": "rgba(91, 157, 255, 0.22)",
    "piano_white": "#eef1f7",
    "piano_black": "#12161f",
    "piano_grid": "#1b2230",
}

# 音轨调色板：钢琴卷帘与乐器面板共用（清晰区分多轨）
TRACK_PALETTE = [
    "#5b9dff",
    "#3ddc97",
    "#f5c451",
    "#a78bfa",
    "#f472b6",
    "#38bdf8",
    "#fb923c",
    "#22d3ee",
]

STYLESHEET = f"""
QWidget {{
    background-color: transparent;
    color: {COLORS["text"]};
    font-family: {FONT_FAMILY};
    font-size: 13px;
}}

QMainWindow, QDialog {{
    background-color: {COLORS["bg"]};
}}

/* ── 侧边导航 ── */
#sidebar {{
    background-color: {COLORS["surface"]};
    border-right: 1px solid {COLORS["border"]};
}}

#brandTitle {{
    color: {COLORS["text"]};
    font-size: 18px;
    font-weight: 700;
    letter-spacing: 1px;
}}

#brandSub {{
    color: {COLORS["text_muted"]};
    font-size: 11px;
}}

#brandVer {{
    color: {COLORS["text_muted"]};
    font-family: {FONT_MONO};
    font-size: 11px;
}}

#sidebarButton {{
    background-color: transparent;
    border: none;
    border-left: 3px solid transparent;
    border-radius: {RADIUS["md"]}px;
    padding: 9px 14px;
    text-align: left;
    color: {COLORS["text_dim"]};
    font-size: 13px;
}}
#sidebarButton:hover {{
    background-color: {COLORS["surface2"]};
    color: {COLORS["text"]};
}}
#sidebarButton:checked {{
    background-color: {COLORS["surface2"]};
    border-left: 3px solid {COLORS["accent"]};
    color: {COLORS["accent"]};
    font-weight: 600;
}}

/* ── 卡片 ── */
#card {{
    background-color: {COLORS["surface"]};
    border: 1px solid {COLORS["border"]};
    border-radius: {RADIUS["lg"]}px;
}}

#cardHeader {{
    background-color: {COLORS["surface2"]};
    border-bottom: 1px solid {COLORS["border"]};
    border-top-left-radius: {RADIUS["lg"] - 1}px;
    border-top-right-radius: {RADIUS["lg"] - 1}px;
    padding: 8px 12px;
    font-weight: 600;
}}

/* ── 顶部播放控制栏 ── */
#transportBar {{
    background-color: {COLORS["surface"]};
    border-bottom: 1px solid {COLORS["border"]};
}}
#transportBar QPushButton#primary {{
    background-color: {COLORS["surface2"]};
    border: 1px solid {COLORS["accent"]};
    color: #ffffff;
    font-weight: 600;
}}
#transportBar QPushButton#primary:hover {{
    background-color: {COLORS["accent_dim"]};
    border-color: {COLORS["accent_hover"]};
    color: #ffffff;
}}
#transportBar QPushButton#primary:pressed {{
    background-color: {COLORS["accent"]};
    border-color: {COLORS["accent"]};
    color: #ffffff;
}}
#transportBar QPushButton#primary:disabled {{
    background-color: {COLORS["surface"]};
    border-color: {COLORS["border"]};
    color: {COLORS["text_muted"]};
}}

/* ── 按钮 ── */
QPushButton {{
    background-color: {COLORS["surface2"]};
    border: 1px solid {COLORS["border"]};
    border-radius: {RADIUS["md"]}px;
    padding: 7px 14px;
    color: {COLORS["text"]};
}}
QPushButton:hover {{
    background-color: {COLORS["surface3"]};
    border-color: {COLORS["border_strong"]};
}}
QPushButton:pressed {{
    background-color: {COLORS["accent_dim"]};
    border-color: {COLORS["accent_dim"]};
}}
QPushButton:disabled {{
    background-color: {COLORS["surface"]};
    color: {COLORS["text_muted"]};
    border-color: {COLORS["border"]};
}}
QPushButton#primary {{
    background-color: {COLORS["accent"]};
    border: 1px solid {COLORS["accent"]};
    color: #ffffff;
    font-weight: 600;
}}
QPushButton#primary:hover {{
    background-color: {COLORS["accent_hover"]};
    border-color: {COLORS["accent_hover"]};
    color: #ffffff;
}}
QPushButton#primary:pressed {{
    background-color: {COLORS["accent_dim"]};
    border-color: {COLORS["accent_dim"]};
    color: #ffffff;
}}
QPushButton#primary:disabled {{
    background-color: {COLORS["surface3"]};
    border-color: {COLORS["surface3"]};
    color: {COLORS["text_muted"]};
}}
QPushButton#danger {{
    background-color: transparent;
    border-color: {COLORS["danger"]};
    color: {COLORS["danger"]};
}}
QPushButton#danger:hover {{
    background-color: {COLORS["danger_dim"]};
    border-color: {COLORS["danger"]};
}}
QPushButton#danger:pressed {{
    background-color: {COLORS["danger"]};
    border-color: {COLORS["danger"]};
    color: #ffffff;
}}
QPushButton#ghost {{
    background-color: transparent;
    border-color: transparent;
    color: {COLORS["text_dim"]};
}}
QPushButton#ghost:hover {{
    background-color: {COLORS["surface2"]};
    color: {COLORS["text"]};
}}
QPushButton#ghost:pressed {{
    background-color: {COLORS["surface3"]};
}}
QPushButton#selectAllBtn {{
    background-color: {COLORS["surface2"]};
    border: 1px solid {COLORS["border"]};
    border-radius: {RADIUS["md"]}px;
    color: {COLORS["text"]};
    padding: 7px 12px;
    font-weight: 600;
}}
QPushButton#selectAllBtn:hover {{
    background-color: {COLORS["surface3"]};
    border-color: {COLORS["accent"]};
    color: {COLORS["accent_hover"]};
}}
QPushButton#selectAllBtn:pressed {{
    background-color: {COLORS["accent_dim"]};
    border-color: {COLORS["accent"]};
    color: #ffffff;
}}
QPushButton#selectAllBtn:disabled {{
    background-color: {COLORS["surface"]};
    border-color: {COLORS["border"]};
    color: {COLORS["text_muted"]};
}}

/* ── 行内小按钮（音轨行的播放 / 下载 / 勾选） ── */
#rowMiniBtn, #filePlayBtn {{
    padding: 2px 4px;
    border-radius: {RADIUS["sm"]}px;
    min-height: 16px;
}}
QCheckBox#rowMiniBtn {{
    padding: 1px 2px;
    min-height: 16px;
}}
QCheckBox#rowMiniBtn::indicator {{
    width: 12px;
    height: 12px;
}}
#rowMiniBtn:hover, #filePlayBtn:hover {{
    border-color: {COLORS["border_strong"]};
    color: {COLORS["text"]};
}}
#rowMiniBtn:checked, #filePlayBtn:checked {{
    background-color: {COLORS["accent_dim"]};
    border-color: {COLORS["accent"]};
    color: {COLORS["text"]};
}}

/* ── 音轨行 DAW 风格 M / S 固定方钮（24×22，点亮前后零变化） ── */
QPushButton#stemMuteBtn, QPushButton#stemSoloBtn {{
    background-color: {COLORS["surface2"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 4px;
    color: {COLORS["text_dim"]};
    padding: 0;
    min-width: 22px;
    max-width: 22px;
    min-height: 20px;
    max-height: 20px;
    font-weight: 700;
}}
QPushButton#stemMuteBtn:hover, QPushButton#stemSoloBtn:hover {{
    background-color: {COLORS["surface3"]};
    border-color: {COLORS["border_strong"]};
    color: {COLORS["text"]};
}}
QPushButton#stemMuteBtn:checked {{
    background-color: #C94A4A;
    border-color: #C94A4A;
    color: #ffffff;
}}
QPushButton#stemSoloBtn:checked {{
    background-color: #D99B26;
    border-color: #D99B26;
    color: #111827;
}}

/* ── 顶部循环键 ── */
QPushButton#loopBtn:checked {{
    background-color: {COLORS["accent_dim"]};
    border-color: {COLORS["accent"]};
    color: {COLORS["text"]};
}}
QPushButton#loopBtn:checked:hover {{
    border-color: {COLORS["accent_hover"]};
}}

/* ── 折叠面板标题按钮（设置页高级参数） ── */
#collapseButton {{
    background-color: {COLORS["surface2"]};
    border: 1px solid {COLORS["border"]};
    border-radius: {RADIUS["md"]}px;
    padding: 7px 12px;
    text-align: left;
    color: {COLORS["text"]};
    font-weight: 600;
}}
#collapseButton:hover {{
    background-color: {COLORS["surface3"]};
    border-color: {COLORS["border_strong"]};
}}

/* ── 输入控件 ── */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit {{
    background-color: {COLORS["surface2"]};
    border: 1px solid {COLORS["border"]};
    border-radius: {RADIUS["md"]}px;
    padding: 6px 8px;
    color: {COLORS["text"]};
    selection-background-color: {COLORS["accent_dim"]};
}}
QSpinBox, QDoubleSpinBox {{
    font-family: {FONT_MONO};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{
    border-color: {COLORS["accent"]};
}}
QComboBox QAbstractItemView {{
    background-color: {COLORS["surface2"]};
    border: 1px solid {COLORS["border"]};
    selection-background-color: {COLORS["accent_dim"]};
}}
QComboBox:disabled, QLineEdit:disabled {{
    background-color: {COLORS["surface"]};
    color: {COLORS["text_muted"]};
}}

/* ── 进度条 ── */
QProgressBar {{
    background-color: {COLORS["surface2"]};
    border: 1px solid {COLORS["border"]};
    border-radius: {RADIUS["sm"]}px;
    text-align: center;
    color: {COLORS["text_dim"]};
    height: 16px;
}}
QProgressBar::chunk {{
    background-color: {COLORS["accent"]};
    border-radius: 3px;
}}
QProgressBar#indeterminate::chunk {{
    background-color: {COLORS["accent"]};
}}

/* ── 滑块 ── */
QSlider::groove:horizontal {{
    background-color: {COLORS["surface3"]};
    height: 4px;
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background-color: {COLORS["accent"]};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background-color: {COLORS["text"]};
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}
QSlider::handle:horizontal:hover {{
    background-color: {COLORS["accent"]};
}}
QSlider::groove:vertical {{
    background-color: {COLORS["surface3"]};
    width: 4px;
    border-radius: 2px;
}}
QSlider::sub-page:vertical {{
    background-color: {COLORS["accent"]};
    border-radius: 2px;
}}
QSlider::handle:vertical {{
    background-color: {COLORS["text"]};
    width: 14px;
    height: 14px;
    margin: 0 -5px;
    border-radius: 7px;
}}
QSlider::handle:vertical:hover {{
    background-color: {COLORS["accent"]};
}}

/* ── 滚动条 ── */
QScrollBar:vertical {{
    background-color: {COLORS["surface2"]};
    width: 8px;
    margin: 0;
}}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    width: 0px;
    height: 0px;
    background: transparent;
}}
QScrollBar::handle:vertical {{
    background-color: {COLORS["surface4"]};
    border-radius: 4px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{
    background-color: {COLORS["border_strong"]};
}}
QScrollBar:horizontal {{
    background-color: {COLORS["surface2"]};
    height: 8px;
    margin: 0;
}}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: transparent;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0px;
    height: 0px;
    background: transparent;
}}
QScrollBar::handle:horizontal {{
    background-color: {COLORS["surface4"]};
    border-radius: 4px;
    min-width: 28px;
}}
QScrollBar::handle:horizontal:hover {{
    background-color: {COLORS["border_strong"]};
}}

/* ── 分组框 ── */
QGroupBox {{
    background-color: {COLORS["surface"]};
    border: 1px solid {COLORS["border"]};
    border-radius: {RADIUS["lg"]}px;
    margin-top: 14px;
    padding-top: 10px;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
    color: {COLORS["text_dim"]};
}}

/* ── 标签 ── */
QLabel#title {{
    font-size: 18px;
    font-weight: 700;
    color: {COLORS["text"]};
}}
QLabel#h2 {{
    font-size: 13px;
    font-weight: 600;
    color: {COLORS["text"]};
}}
QLabel#subtitle {{
    color: {COLORS["text_dim"]};
    font-size: 12px;
}}
QLabel#muted {{
    color: {COLORS["text_muted"]};
}}
QLabel#resHint {{
    color: {COLORS["text_dim"]};
    font-size: 12px;
}}
QLabel#tierBadge {{
    background-color: {COLORS["surface3"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 6px;
    padding: 1px 7px;
    color: {COLORS["text_dim"]};
    font-size: 11px;
    font-weight: 600;
}}
QLabel#tierBadgeRec {{
    background-color: {COLORS["accent_soft"]};
    border: 1px solid {COLORS["accent"]};
    border-radius: 6px;
    padding: 1px 7px;
    color: {COLORS["accent_hover"]};
    font-size: 11px;
    font-weight: 600;
}}
QLabel#tierBadgeWarn {{
    background-color: {COLORS["warning_dim"]};
    border: 1px solid {COLORS["warning"]};
    border-radius: 6px;
    padding: 1px 7px;
    color: {COLORS["warning"]};
    font-size: 11px;
    font-weight: 600;
}}
QLabel#tierBadgeActive {{
    background-color: {COLORS["success_dim"]};
    border: 1px solid {COLORS["success"]};
    border-radius: 6px;
    padding: 1px 7px;
    color: {COLORS["success"]};
    font-size: 11px;
    font-weight: 600;
}}
#bundleCard {{
    background-color: {COLORS["surface2"]};
    border: 1px solid {COLORS["border_strong"]};
    border-radius: {RADIUS["lg"]}px;
}}
QLabel#sectionTitle {{
    color: {COLORS["text"]};
    font-size: 13px;
    font-weight: 700;
    padding-top: 6px;
}}
QLabel#success {{
    color: {COLORS["success"]};
}}
QLabel#warning {{
    color: {COLORS["warning"]};
}}
QLabel#danger {{
    color: {COLORS["danger"]};
}}
QLabel#mono {{
    font-family: {FONT_MONO};
    font-size: 12px;
    color: {COLORS["text_dim"]};
}}

/* ── 工作台：文件名 / 文件行 / 状态条 ── */
QLabel#fileName {{
    color: {COLORS["text"]};
    font-weight: 600;
}}
QLabel#statusItem {{
    color: {COLORS["text_dim"]};
    font-size: 12px;
}}
QWidget#fileRow {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: {RADIUS["md"]}px;
}}
QWidget#fileRow:hover {{
    background-color: {COLORS["surface2"]};
}}
QWidget#fileRowActive {{
    background-color: {COLORS["surface2"]};
    border: 1px solid {COLORS["accent_dim"]};
    border-radius: {RADIUS["md"]}px;
}}
QWidget#trackRow {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: {RADIUS["md"]}px;
}}
QWidget#trackRow:hover {{
    background-color: {COLORS["surface2"]};
}}
QWidget#trackRowActive {{
    background-color: {COLORS["surface2"]};
    border: 1px solid {COLORS["accent"]};
    border-radius: {RADIUS["md"]}px;
}}

/* ── 状态栏 / 工具提示 ── */
QStatusBar {{
    background-color: {COLORS["surface"]};
    border-top: 1px solid {COLORS["border"]};
    color: {COLORS["text_dim"]};
}}
QStatusBar QLabel {{
    color: {COLORS["text_dim"]};
}}

QToolTip {{
    background-color: {COLORS["surface3"]};
    color: {COLORS["text"]};
    border: 1px solid {COLORS["border"]};
    border-radius: {RADIUS["md"]}px;
    padding: 4px 6px;
}}

/* ── 标签页 ── */
QTabWidget::pane {{
    border: 1px solid {COLORS["border"]};
    border-radius: {RADIUS["lg"]}px;
    top: -1px;
}}
QTabBar::tab {{
    background-color: {COLORS["surface"]};
    border: 1px solid {COLORS["border"]};
    border-bottom: none;
    border-top-left-radius: {RADIUS["md"]}px;
    border-top-right-radius: {RADIUS["md"]}px;
    padding: 7px 14px;
    color: {COLORS["text_dim"]};
}}
QTabBar::tab:selected {{
    background-color: {COLORS["surface2"]};
    color: {COLORS["text"]};
}}
"""
