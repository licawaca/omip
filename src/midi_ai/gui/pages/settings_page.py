"""设置页：设备 / SoundFont / 输出目录 / 转写阈值 / 后处理。"""

from __future__ import annotations

import pathlib
import shutil

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...config import (
    DEFAULT_SOUNDFONT,
    OUTPUT_DIR,
    USER_FONT_DIR,
    resolve_soundfont,
)
from ...core.gpu import current_device_label, is_cuda_probe_cached, resolve_device
from ..state import AppState


class _SoundFontCheckSignals(QObject):
    done = Signal(bool, str)


class _DeviceHintSignals(QObject):
    ready = Signal(str, str)


class _DeviceHintWorker(QRunnable):
    def __init__(self, req: str, signals: _DeviceHintSignals):
        super().__init__()
        self._req = req
        self._signals = signals

    def run(self) -> None:
        try:
            device, note = resolve_device(self._req)
            if device == "cuda":
                text = current_device_label("cuda")
            elif self._req == "auto":
                text = current_device_label("auto")
            else:
                text = "当前设备：CPU"
                if note:
                    text += f"（{note}，已自动切换）"
        except Exception:  # noqa: BLE001
            text = ""
        try:
            self._signals.ready.emit(self._req, text)
        except RuntimeError:
            pass


class _SoundFontCheckWorker(QRunnable):
    """后台校验 SoundFont（SF3 加载耗时数秒，不能卡 UI 线程）。"""

    def __init__(self, path: str):
        super().__init__()
        self._path = path
        self.signals = _SoundFontCheckSignals()

    def run(self) -> None:
        try:
            from ...core.playback import validate_soundfont  # noqa: PLC0415

            ok, message = validate_soundfont(self._path)
        except Exception as exc:  # noqa: BLE001
            ok, message = False, f"{type(exc).__name__}: {exc}"
        try:
            self.signals.done.emit(ok, message)
        except RuntimeError:
            pass


class SettingsPage(QWidget):
    def __init__(self, state: AppState, parent: QWidget | None = None):
        super().__init__(parent)
        self._state = state
        self._dead = False
        self._alive = [True]
        self._saving = False
        self._device_hint_inflight = False
        self._sf_workers: set[_SoundFontCheckWorker] = set()
        self._device_hint_signals = _DeviceHintSignals(self)
        self._device_hint_signals.ready.connect(self._on_device_hint_ready)
        alive = self._alive
        self.destroyed.connect(lambda *_args: alive.__setitem__(0, False))

        title = QLabel("设置")
        title.setObjectName("title")

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)

        self._device = QComboBox()
        self._device.addItem("自动（优先 CUDA）", "auto")
        self._device.addItem("CUDA GPU", "cuda")
        self._device.addItem("CPU", "cpu")
        form.addRow("计算设备", self._device)
        # 设备提示：auto 探针失败时明确告知已无感切到 CPU，避免用户以为仍在用 GPU。
        self._device_hint = QLabel("")
        self._device_hint.setObjectName("muted")
        self._device_hint.setWordWrap(True)
        form.addRow("", self._device_hint)

        sf_row = QHBoxLayout()
        self._soundfont = QLineEdit()
        self._soundfont.setPlaceholderText(str(DEFAULT_SOUNDFONT))
        self._sf_browse = QPushButton("浏览…")
        self._sf_browse.setFixedWidth(76)
        self._sf_check = QPushButton("校验")
        self._sf_check.setFixedWidth(64)
        sf_row.addWidget(self._soundfont, 1)
        sf_row.addWidget(self._sf_browse)
        sf_row.addWidget(self._sf_check)
        form.addRow("SoundFont", sf_row)
        self._sf_status = QLabel("")
        self._sf_status.setObjectName("muted")
        self._sf_status.setWordWrap(True)
        form.addRow("", self._sf_status)

        out_row = QHBoxLayout()
        self._output = QLineEdit()
        self._output.setPlaceholderText(str(OUTPUT_DIR))
        self._out_browse = QPushButton("浏览…")
        self._out_browse.setFixedWidth(76)
        out_row.addWidget(self._output, 1)
        out_row.addWidget(self._out_browse)
        form.addRow("输出目录", out_row)

        self._onset = QDoubleSpinBox()
        self._onset.setRange(0.01, 0.99)
        self._onset.setSingleStep(0.05)
        self._onset.setDecimals(2)
        form.addRow("起始阈值 onset", self._onset)

        self._frame = QDoubleSpinBox()
        self._frame.setRange(0.01, 0.99)
        self._frame.setSingleStep(0.05)
        self._frame.setDecimals(2)
        form.addRow("帧阈值 frame", self._frame)

        self._min_len = QDoubleSpinBox()
        self._min_len.setRange(10, 1000)
        self._min_len.setSingleStep(10)
        self._min_len.setDecimals(1)
        form.addRow("最小音符长度 (ms)", self._min_len)

        # 高级转写参数（P0-10：影响音符完整性的关键参数可显式调整）
        # 默认折叠：第一屏只保留设备、目录与基础阈值，降低使用门槛
        self._adv_toggle = QToolButton()
        self._adv_toggle.setObjectName("collapseButton")
        self._adv_toggle.setCheckable(True)
        self._adv_toggle.setChecked(False)
        self._adv_toggle.setText("▸ 高级转写参数")
        self._adv_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._adv_toggle.setToolTip("分段 / 合并等底层算法参数，一般保持默认即可")
        self._adv_toggle.toggled.connect(self._on_adv_toggled)
        form.addRow(self._adv_toggle)

        adv = QWidget()
        adv_form = QFormLayout()
        adv_form.setContentsMargins(0, 0, 0, 0)
        self._segment_size = QDoubleSpinBox()
        self._segment_size.setRange(4.0, 64.0)
        self._segment_size.setSingleStep(2.0)
        self._segment_size.setDecimals(1)
        self._segment_size.setSuffix(" s")
        adv_form.addRow("分段长度", self._segment_size)

        self._segment_hop = QDoubleSpinBox()
        self._segment_hop.setRange(2.0, 32.0)
        self._segment_hop.setSingleStep(2.0)
        self._segment_hop.setDecimals(1)
        self._segment_hop.setSuffix(" s")
        adv_form.addRow("分段步长", self._segment_hop)

        self._discard_half = QCheckBox("丢弃分段后半段（旧兼容选项，一般关闭）")
        adv_form.addRow("", self._discard_half)
        self._merge_incomplete = QCheckBox("合并跨分段不完整音符")
        adv_form.addRow("", self._merge_incomplete)
        adv.setLayout(adv_form)
        adv.setVisible(False)
        self._adv_content = adv
        form.addRow(adv)

        self._postprocess = QCheckBox("启用 MIDI 后处理")
        form.addRow("后处理", self._postprocess)

        self._pp_form = QFormLayout()
        self._min_dur = QDoubleSpinBox()
        self._min_dur.setRange(0.01, 1.0)
        self._min_dur.setSingleStep(0.01)
        self._min_dur.setDecimals(2)
        self._pp_form.addRow("最短音符 (s)", self._min_dur)

        self._merge_gap = QDoubleSpinBox()
        self._merge_gap.setRange(0.0, 0.5)
        self._merge_gap.setSingleStep(0.01)
        self._merge_gap.setDecimals(2)
        self._pp_form.addRow("合并间隙 (s)", self._merge_gap)

        self._target_vel = QSpinBox()
        self._target_vel.setRange(20, 127)
        self._pp_form.addRow("目标力度", self._target_vel)

        self._quantize = QCheckBox("量化到 1/32 网格")
        self._pp_form.addRow("量化", self._quantize)

        self._status = QLabel("")
        self._status.setObjectName("muted")

        # 与模型页一致：外层最大宽度 880 居中，避免宽屏下输入框横跨整屏
        container = QWidget()
        container.setMaximumWidth(880)
        cl = QVBoxLayout(container)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(8)
        cl.addWidget(title)
        cl.addLayout(form)
        cl.addLayout(self._pp_form)
        cl.addWidget(self._status)
        cl.addStretch(1)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 20)
        outer.addWidget(
            container, 1, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop
        )

        self._sf_browse.clicked.connect(self._browse_soundfont)
        self._sf_check.clicked.connect(self._check_soundfont)
        self._out_browse.clicked.connect(self._browse_output)

        self._device.currentIndexChanged.connect(self._on_device_changed)
        self._soundfont.textChanged.connect(lambda _: self._save())
        self._output.textChanged.connect(lambda _: self._save())
        self._onset.valueChanged.connect(lambda _: self._save())
        self._frame.valueChanged.connect(lambda _: self._save())
        self._min_len.valueChanged.connect(lambda _: self._save())
        self._segment_size.valueChanged.connect(lambda _: self._save())
        self._segment_hop.valueChanged.connect(lambda _: self._save())
        self._discard_half.toggled.connect(lambda _: self._save())
        self._merge_incomplete.toggled.connect(lambda _: self._save())
        self._postprocess.toggled.connect(lambda _: self._save())
        self._min_dur.valueChanged.connect(lambda _: self._save())
        self._merge_gap.valueChanged.connect(lambda _: self._save())
        self._target_vel.valueChanged.connect(lambda _: self._save())
        self._quantize.toggled.connect(lambda _: self._save())

        self.load_from_state()

    # ------------------------------------------------------------------
    def _on_adv_toggled(self, checked: bool) -> None:
        self._adv_content.setVisible(checked)
        self._adv_toggle.setText("▾ 高级转写参数" if checked else "▸ 高级转写参数")

    _LOAD_WIDGETS = (
        "_device", "_soundfont", "_output", "_onset", "_frame", "_min_len",
        "_segment_size", "_segment_hop", "_discard_half", "_merge_incomplete",
        "_postprocess", "_min_dur", "_merge_gap", "_target_vel", "_quantize",
    )

    def load_from_state(self) -> None:
        if self._saving:
            return
        s = self._state.settings
        # 加载时屏蔽信号，避免 setValue 触发 _save() 用控件默认值覆盖真实设置
        for name in self._LOAD_WIDGETS:
            getattr(self, name).blockSignals(True)
        try:
            self._device.setCurrentIndex(max(0, self._device.findData(s.device)))
            self._soundfont.setText(s.soundfont or str(DEFAULT_SOUNDFONT))
            self._output.setText(s.output_dir or str(OUTPUT_DIR))
            self._onset.setValue(s.onset_threshold)
            self._frame.setValue(s.frame_threshold)
            self._min_len.setValue(s.minimum_note_length)
            self._segment_size.setValue(s.segment_size)
            self._segment_hop.setValue(s.segment_hop)
            self._discard_half.setChecked(s.discard_second_half)
            self._merge_incomplete.setChecked(s.merge_incomplete)
            self._postprocess.setChecked(s.use_postprocess)
            self._min_dur.setValue(s.postprocess.min_note_duration)
            self._merge_gap.setValue(s.postprocess.merge_gap)
            self._target_vel.setValue(s.postprocess.target_velocity)
            self._quantize.setChecked(s.postprocess.quantize)
        finally:
            for name in self._LOAD_WIDGETS:
                getattr(self, name).blockSignals(False)
        self._refresh_sf_status()
        self._refresh_device_hint()

    def _on_device_changed(self, _index: int = 0) -> None:
        self._save()
        self._refresh_device_hint()

    def _on_destroyed(self, *_args) -> None:
        self._dead = True
        self._alive[0] = False

    def _on_device_hint_ready(self, req: str, text: str) -> None:
        self._device_hint_inflight = False
        if self._dead or not self._alive[0]:
            return
        if req == str(self._device.currentData() or "auto"):
            self._device_hint.setText(text)
        else:
            self._refresh_device_hint()

    def _refresh_device_hint(self) -> None:
        """刷新设备提示行：冷启动不阻塞主线程，探针缓存命中后立即同步显示。"""
        if self._dead or not self._alive[0]:
            return
        req = str(self._device.currentData() or "auto")
        if not is_cuda_probe_cached() and req in ("auto", "cuda"):
            if not self._device_hint.text():
                self._device_hint.setText("当前设备：检测中…")
            if self._device_hint_inflight:
                return
            self._device_hint_inflight = True
            QThreadPool.globalInstance().start(_DeviceHintWorker(req, self._device_hint_signals))
            return
        try:
            device, note = resolve_device(req)
            if device == "cuda":
                text = current_device_label("cuda")
            elif req == "auto":
                text = current_device_label("auto")
            else:
                text = "当前设备：CPU"
                if note:
                    text += f"（{note}，已自动切换）"
        except Exception:  # noqa: BLE001 - 探针异常不影响设置页
            text = ""
        self._device_hint.setText(text)

    def _save(self) -> None:
        if self._saving:
            return
        self._saving = True
        try:
            self._state.update_settings(
                persist=True,
                device=self._device.currentData(),
                soundfont=self._soundfont.text().strip(),
                output_dir=self._output.text().strip(),
                onset_threshold=self._onset.value(),
                frame_threshold=self._frame.value(),
                minimum_note_length=self._min_len.value(),
                segment_size=self._segment_size.value(),
                segment_hop=self._segment_hop.value(),
                discard_second_half=self._discard_half.isChecked(),
                merge_incomplete=self._merge_incomplete.isChecked(),
                use_postprocess=self._postprocess.isChecked(),
                postprocess=self._state.settings.postprocess.__class__(
                    remove_short=self._state.settings.postprocess.remove_short,
                    min_note_duration=self._min_dur.value(),
                    merge_overlaps=self._state.settings.postprocess.merge_overlaps,
                    merge_gap=self._merge_gap.value(),
                    normalize_velocity=self._state.settings.postprocess.normalize_velocity,
                    target_velocity=self._target_vel.value(),
                    velocity_floor=self._state.settings.postprocess.velocity_floor,
                    quantize=self._quantize.isChecked(),
                    quantize_grid=self._state.settings.postprocess.quantize_grid,
                    min_pitch=self._state.settings.postprocess.min_pitch,
                    max_pitch=self._state.settings.postprocess.max_pitch,
                ),
            )
            self._status.setText("已保存")
        finally:
            self._saving = False

    def _sf_target(self) -> pathlib.Path:
        """当前设置里实际会用的 SoundFont 路径。"""
        configured = self._soundfont.text().strip()
        try:
            if configured and pathlib.Path(configured).is_file():
                return pathlib.Path(configured)
        except OSError:
            pass
        resolved = resolve_soundfont(configured or None)
        return resolved or DEFAULT_SOUNDFONT

    def _refresh_sf_status(self) -> None:
        configured = self._soundfont.text().strip()
        try:
            if not configured or configured == str(DEFAULT_SOUNDFONT):
                if DEFAULT_SOUNDFONT.is_file():
                    self._sf_status.setText(f"使用默认音色：{DEFAULT_SOUNDFONT.name}")
                else:
                    self._sf_status.setText("⚠ 默认音色缺失，请在「浏览…」里导入 SoundFont")
            elif not pathlib.Path(configured).is_file():
                fallback = resolve_soundfont(configured)
                name = fallback.name if fallback else "（无可用音色）"
                self._sf_status.setText(f"⚠ 配置的 SoundFont 缺失，将改用：{name}")
            else:
                size_mb = pathlib.Path(configured).stat().st_size / 1024 / 1024
                self._sf_status.setText(
                    f"已选择：{pathlib.Path(configured).name}（{size_mb:.1f} MB），可点「校验」实测加载"
                )
        except OSError:
            self._sf_status.setText("⚠ SoundFont 路径无效或不可访问")

    def _browse_soundfont(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择 SoundFont", "", "SoundFont (*.sf2 *.sf3)")
        if not path:
            return
        src = pathlib.Path(path)
        chosen = src
        try:
            USER_FONT_DIR.mkdir(parents=True, exist_ok=True)
            dst = USER_FONT_DIR / src.name
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            chosen = dst
            note = f"已导入到 {USER_FONT_DIR}"
        except Exception as exc:  # noqa: BLE001
            note = f"导入失败（改用原路径）：{type(exc).__name__}: {exc}"
        self._soundfont.blockSignals(True)
        try:
            self._soundfont.setText(str(chosen))
        finally:
            self._soundfont.blockSignals(False)
        self._save()
        self._sf_status.setText(note)

    def _check_soundfont(self) -> None:
        self._sf_status.setText("校验中…（SF3 首次加载需要几秒）")
        self._sf_check.setEnabled(False)
        worker = _SoundFontCheckWorker(str(self._sf_target()))
        self._sf_workers.add(worker)
        worker.signals.setParent(self)
        worker.signals.done.connect(self._on_sf_checked)
        QThreadPool.globalInstance().start(worker)

    def _on_sf_checked(self, ok: bool, message: str) -> None:
        if self._dead or not self._alive[0]:
            return
        self._sf_check.setEnabled(True)
        self._sf_status.setText(("✓ " if ok else "✗ ") + message)

    def _browse_output(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择输出目录", str(pathlib.Path(OUTPUT_DIR)))
        if path:
            self._output.setText(path)
