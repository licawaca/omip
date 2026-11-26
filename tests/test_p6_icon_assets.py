"""P6 图标资源回归：应用图标文件生成与打包/窗口绑定校验。

    set QT_QPA_PLATFORM=offscreen
    python tests/test_p6_icon_assets.py

覆盖点：
- ``src/midi_ai/resources/icons/app_icon.png`` 为 256×256 RGBA、
  圆角透明底、主色为 #18181b / #c4c4cc。
- ``app_icon.ico`` 含 16/32/48/64/128/256 六档尺寸。
- ``tools/make_icon.py`` 可重复生成任意尺寸。
- ``build/installer.iss`` 与 ``build/build_installer.ps1`` 绑定并校验该 ico。
- ``app.py`` 设置 AppUserModelID 并调用 ``setWindowIcon``。
"""

from __future__ import annotations

import importlib.util
import os
import sys
import pathlib

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_v, None)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image  # noqa: E402
import numpy as np  # noqa: E402

ICON_DIR = ROOT / "src" / "midi_ai" / "resources" / "icons"
PNG = ICON_DIR / "app_icon.png"
ICO = ICON_DIR / "app_icon.ico"
MAKE_ICON = ROOT / "tools" / "make_icon.py"

EXPECTED_SIZES = {(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)}

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def _load_make_icon():
    spec = importlib.util.spec_from_file_location("midi_make_icon", MAKE_ICON)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    # ---------------------------------------------------------------- S01 PNG
    check("S01a app_icon.png 存在", PNG.is_file(), str(PNG))
    if PNG.is_file():
        img = Image.open(PNG).convert("RGBA")
        check("S01b PNG 为 256×256", img.size == (256, 256), str(img.size))
        check("S01c 四角透明（圆角底）", img.getpixel((0, 0))[3] == 0,
              str(img.getpixel((0, 0))))
        bg_px = img.getpixel((48, 48))[:3]
        check(
            "S01d 背景为深海黑曜石暗蓝调",
            max(bg_px) <= 65 and bg_px[2] >= bg_px[0],
            str(bg_px),
        )
        arr = np.asarray(img)
        rgb = arr[:, :, :3].astype(np.int32)
        alpha_mask = arr[:, :, 3] > 200
        # 前景含与界面 #5b9dff 一致的蓝色音符条与柔白播放头像素
        accent_blue = int(((rgb[:, :, 2] >= 180) & (rgb[:, :, 2] > rgb[:, :, 0] + 40) & alpha_mask).sum())
        bright_head = int(((rgb.min(axis=2) >= 200) & alpha_mask).sum())
        check(
            "S01e 含界面同色系天蓝音符条与柔白播放头",
            accent_blue >= 4000 and bright_head >= 400,
            f"blue_px={accent_blue} bright_px={bright_head}",
        )

    # ---------------------------------------------------------------- S02 ICO
    check("S02a app_icon.ico 存在", ICO.is_file(), str(ICO))
    if ICO.is_file():
        ico = Image.open(ICO)
        sizes = set(ico.info.get("sizes", []))
        check("S02b ICO 含全部尺寸档", sizes == EXPECTED_SIZES, str(sorted(sizes)))

    # ------------------------------------------------------- S03 生成脚本可复现
    if MAKE_ICON.is_file():
        mod = _load_make_icon()
        small = mod.generate_icon(64)
        check("S03a generate_icon(64) 尺寸正确", small.size == (64, 64), str(small.size))
        small_arr = np.asarray(small)
        check("S03b 生成图含透明像素", bool((small_arr[:, :, 3] == 0).any()))

    # ------------------------------------------------------- S04 打包与窗口绑定
    iss_text = (ROOT / "build" / "installer.iss").read_text(encoding="utf-8")
    check("S04a installer.iss 绑定 app_icon.ico",
          "SetupIconFile=" in iss_text and "app_icon.ico" in iss_text)
    ps1_text = (ROOT / "build" / "build_installer.ps1").read_text(encoding="utf-8")
    check("S04b build_installer.ps1 嵌入并校验图标",
          "/win32icon:" in ps1_text and r"src\midi_ai\resources\icons\app_icon.ico" in ps1_text)

    app_text = (ROOT / "src" / "midi_ai" / "app.py").read_text(encoding="utf-8")
    check("S04c app.py 设置 AppUserModelID",
          "SetCurrentProcessExplicitAppUserModelID" in app_text)
    check("S04d app.py 设置窗口图标", "setWindowIcon" in app_text)

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\nP6 图标资源：{len(RESULTS) - len(failed)}/{len(RESULTS)} PASS")
    if failed:
        print("失败项：" + "；".join(failed))
        return 1
    print("P6 图标资源回归：PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
