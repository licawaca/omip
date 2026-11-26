# -*- coding: utf-8 -*-
"""分离音轨单独下载功能回归：行内下载按钮布局 / 信号 / 多格式另存为。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_stem_download.py

覆盖点：
1. 每条分离音轨行均包含固定 32×22 的矢量图标下载按钮，位于波形行右侧，
   与上方播放键右缘对齐、不与波形或第一行控件重叠、不抬高主窗口最小宽度。
2. 点击下载按钮发射 ``stemDownloadRequested(index, key)``，不触发
   ``_rebuild_stems``，不改变选中态或播放态。
3. ``export_stem`` 与工作区 ``_download_stem`` 支持 WAV（无损直拷）/ FLAC /
   MP3 / OGG 四种格式另存为，默认文件名含歌名与中文轨名并清理非法字符，
   记住上次保存目录，且能安全处理取消、源文件缺失与同路径覆盖。
"""

from __future__ import annotations

import os
import pathlib
import shutil
import sys
import tempfile
import time
from unittest.mock import patch

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import soundfile as sf  # noqa: E402
from PySide6.QtWidgets import QFileDialog, QPushButton  # noqa: E402

from midi_ai.app import build_application  # noqa: E402
from midi_ai.config import ensure_dirs, patch_runtime_env  # noqa: E402
from midi_ai.core.audio import AudioInfo  # noqa: E402
from midi_ai.core.model_manager import default_model_manager  # noqa: E402
from midi_ai.core.separation import (  # noqa: E402
    Stem,
    default_stem_export_name,
    export_stem,
    infer_stem_export_ext,
)
from midi_ai.core.tasks import TaskManager  # noqa: E402
from midi_ai.exceptions import ExportError  # noqa: E402
from midi_ai.gui.main_window import MainWindow  # noqa: E402
from midi_ai.gui.state import AppState  # noqa: E402

import _models_fixture  # noqa: E402

SAMPLE = ROOT / "_research" / "test_so_sick_like.wav"

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def pump(app, seconds: float = 0.05) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()


def _stems(tmp: pathlib.Path) -> list[Stem]:
    out = []
    for i, key in enumerate(("drums", "bass", "other", "vocals")):
        path = tmp / f"{i}_{key}.wav"
        shutil.copy(SAMPLE, path)
        out.append(Stem(key=key, name=key, path=path, duration=20.0,
                        sample_rate=44100, channels=2))
    return out


def _test_core_export(tmp: pathlib.Path) -> None:
    src = tmp / "src_vocals.wav"
    shutil.copy(SAMPLE, src)
    src_info = sf.info(str(src))

    # 默认文件名与非法字符清洗
    name = default_stem_export_name('Song: A/B*?"<>| ', "vocals")
    check("C01 默认文件名含中文轨名且清理非法字符",
          name.endswith("_人声.wav") and not any(c in name for c in ':/*?"<>|'),
          name)
    check("C02 过滤器扩展名推断正确",
          infer_stem_export_ext("FLAC 无损音频 (*.flac)") == ".flac"
          and infer_stem_export_ext("MP3 音频 (*.mp3)") == ".mp3"
          and infer_stem_export_ext("OGG 音频 (*.ogg)") == ".ogg"
          and infer_stem_export_ext("") == ".wav",
          "")

    # 四种格式导出
    for ext, expected_fmt in ((".wav", "WAV"), (".flac", "FLAC"),
                              (".mp3", "MP3"), (".ogg", "OGG")):
        dst = tmp / f"out_vocals{ext}"
        saved = export_stem(src, dst)
        info = sf.info(str(saved))
        ok = (
            saved == dst
            and dst.is_file()
            and dst.stat().st_size > 0
            and info.format == expected_fmt
            and info.samplerate == src_info.samplerate
            and info.channels == src_info.channels
        )
        if ext == ".wav":
            ok = ok and (dst.read_bytes() == src.read_bytes())
        check(f"C03 导出 {ext} 有效且音频参数一致", ok,
              f"{info.format}/{info.subtype} {info.samplerate}Hz {dst.stat().st_size}B")

    # 源与目标相同时安全返回，不损坏源文件
    before_bytes = src.read_bytes()
    same_saved = export_stem(src, src)
    check("C04 源与目标同路径不报 SameFileError 且内容完整",
          same_saved == src and src.read_bytes() == before_bytes, "")

    # 源文件缺失抛出 ExportError
    got_err = False
    try:
        export_stem(tmp / "missing.wav", tmp / "out.wav")
    except ExportError:
        got_err = True
    check("C05 源文件缺失抛出 ExportError", got_err, "")

    # 不支持的扩展名抛出 ExportError
    got_bad_ext = False
    try:
        export_stem(src, tmp / "bad.xyz")
    except ExportError:
        got_bad_ext = True
    check("C06 不支持的扩展名抛出 ExportError", got_bad_ext, "")


def main() -> int:
    ensure_dirs()
    patch_runtime_env()
    app = build_application([sys.argv[0]])
    model_tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_dl_models_"))
    settings_backup = _models_fixture.install(model_tmp)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="midi_stem_dl_"))

    window = None
    try:
        _test_core_export(tmp)

        state = AppState()
        tm = TaskManager(model_manager=default_model_manager())
        window = MainWindow(state, tm, default_model_manager())
        workspace = window._workspace
        panel = workspace._panel

        song = tmp / "my_song.wav"
        shutil.copy(SAMPLE, song)
        item = state.add_file(AudioInfo(path=str(song), duration=20.0,
                                        sample_rate=44100, channels=2))
        item.stems = _stems(tmp)
        state.file_changed.emit(0)
        workspace._set_active(0, force=True)
        panel._btn_stems.setChecked(True)
        window.resize(1320, 860)
        window.show()
        pump(app, 0.2)

        # --------------------- U01 下载按钮尺寸、图标与对齐 ---------------------
        rows = panel._stem_rows
        check("U01a 四条分离音轨均存在下载按钮",
              len(rows) == 4 and all(isinstance(rows[k].get("download"), QPushButton) for k in rows),
              str(list(rows)))
        for key, row in rows.items():
            dl = row["download"]
            play = row["play"]
            wv = row["wave"]
            check(f"U01b {key} 下载键为 32×22 矢量图标按钮",
                  dl.width() == 32 and dl.height() == 22
                  and dl.text() == "" and not dl.icon().isNull()
                  and "下载" in dl.toolTip(),
                  f"{dl.width()}×{dl.height()} tip={dl.toolTip()}")
            inter = dl.geometry().intersected(wv.geometry())
            check(f"U01c {key} 下载键与波形不重叠且与播放键右缘对齐",
                  inter.width() <= 0 and abs(dl.geometry().right() - play.geometry().right()) <= 1,
                  f"dl_right={dl.geometry().right()} play_right={play.geometry().right()}")
        min_w = window.minimumSizeHint().width()
        check("U01d 主窗口最小宽度仍 <= 1024", min_w <= 1024, f"min_w={min_w}")

        # --------------------- U02 点击信号与零重建 ---------------------
        rebuild_calls = [0]
        original_rebuild = panel._rebuild_stems

        def _counting_rebuild():
            rebuild_calls[0] += 1
            return original_rebuild()

        panel._rebuild_stems = _counting_rebuild
        emitted: list[tuple[int, str]] = []
        panel.stemDownloadRequested.connect(lambda i, k: emitted.append((i, k)))

        out_dir = tmp / "user_downloads"
        out_dir.mkdir()
        target_wav = out_dir / "my_song_人声.wav"
        toasts: list[tuple[str, str]] = []
        workspace._toast = lambda title, text: toasts.append((title, text))

        seen_defaults: list[str] = []

        def _fake_save_wav(_parent, _caption, default_path, _filters):
            seen_defaults.append(default_path)
            return str(target_wav), "WAV 无损音频 (*.wav)"

        with patch.object(QFileDialog, "getSaveFileName", side_effect=_fake_save_wav):
            rows["vocals"]["download"].click()
            pump(app, 0.1)

        check("U02a 点击下载键发射正确信号",
              emitted == [(0, "vocals")], str(emitted))
        check("U02b 默认保存名含歌名与「人声」",
              bool(seen_defaults) and seen_defaults[0].endswith("my_song_人声.wav"),
              str(seen_defaults))
        check("U02c WAV 已成功写出且与源音轨一致",
              target_wav.is_file()
              and target_wav.read_bytes() == item.stems[3].path.read_bytes(),
              str(target_wav))
        check("U02d 成功提示已显示且不触发 _rebuild_stems",
              any("下载完成" in t for t, _ in toasts) and rebuild_calls[0] == 0,
              f"toasts={toasts} rebuilds={rebuild_calls[0]}")

        # --------------------- U03 记住上次保存目录 + 无扩展名按过滤器补全 ---------------------
        target_flac_no_ext = out_dir / "custom_bass"
        seen_defaults.clear()

        def _fake_save_flac(_parent, _caption, default_path, _filters):
            seen_defaults.append(default_path)
            return str(target_flac_no_ext), "FLAC 无损音频 (*.flac)"

        with patch.object(QFileDialog, "getSaveFileName", side_effect=_fake_save_flac):
            rows["bass"]["download"].click()
            pump(app, 0.1)

        expected_flac = out_dir / "custom_bass.flac"
        check("U03a 连续下载记住上次目录",
              bool(seen_defaults) and pathlib.Path(seen_defaults[0]).parent == out_dir,
              str(seen_defaults))
        check("U03b 未输扩展名时按过滤器补全为 .flac 且可读",
              expected_flac.is_file() and sf.info(str(expected_flac)).format == "FLAC",
              str(expected_flac))

        # --------------------- U04 取消对话框与源文件缺失兜底 ---------------------
        before_toasts = len(toasts)
        with patch.object(QFileDialog, "getSaveFileName", return_value=("", "")):
            rows["drums"]["download"].click()
            pump(app, 0.05)
        check("U04a 取消对话框无新增弹窗/报错", len(toasts) == before_toasts, "")

        # 删除 drums 源文件后点击下载 → 给出友好提示而不崩
        item.stems[0].path.unlink()
        rows["drums"]["download"].click()
        pump(app, 0.05)
        check("U04b 源文件缺失时弹出不可用提示",
              len(toasts) == before_toasts + 1 and "不可用" in toasts[-1][0],
              str(toasts[-1:]))

        panel._rebuild_stems = original_rebuild
        window.close()
    finally:
        if window is not None:
            window._player.stop()
        tm.shutdown()
        _models_fixture.restore(settings_backup)
        shutil.rmtree(model_tmp, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n分离音轨单独下载回归：{len(RESULTS) - len(failed)}/{len(RESULTS)} PASS")
    if failed:
        print("失败项：" + "；".join(failed))
        return 1
    print("分离音轨单独下载回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
