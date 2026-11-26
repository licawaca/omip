"""MIDI AI Studio 启动脚本（开发用）。

    python main.py
    python main.py --selftest [--audio x.wav] [--engine transkun|mr_mt3|basic_pitch]
"""

from __future__ import annotations

import os
import sys

# 死代理清理：避免本机网络代理干扰本地推理
for _var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_var, None)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))


def main() -> int:
    # 发布版是 GUI 子系统，没有控制台；自检参数下挂回父控制台便于排障。
    from midi_ai.console import attach_console, is_selftest_invocation  # noqa: PLC0415

    if is_selftest_invocation(sys.argv):
        attach_console()

    # 自检走无 GUI 路径，避免加载 PySide6/Qt 插件
    if "--selftest" in sys.argv[1:]:
        from midi_ai.selftest import run_selftest  # noqa: PLC0415

        return run_selftest([a for a in sys.argv[1:] if a != "--selftest"])
    if "--gui-selftest" in sys.argv[1:]:
        from midi_ai.selftest import run_gui_selftest  # noqa: PLC0415

        return run_gui_selftest([a for a in sys.argv[1:] if a != "--gui-selftest"])
    from midi_ai.app import main as app_main  # noqa: PLC0415

    return app_main()


if __name__ == "__main__":
    raise SystemExit(main())
