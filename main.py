"""omip 启动脚本（开发/无头后端启动与离线自检）。

    python main.py --server [--host 127.0.0.1] [--port 0]
    python main.py --selftest [--audio x.wav] [--engine transkun|aria_amt]
"""

from __future__ import annotations

import os
import sys

# 死代理清理：避免本机网络代理干扰本地推理
for _var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_var, None)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))


def main() -> int:
    # 自检或服务模式确保挂载父控制台便于排障
    from midi_ai.console import attach_console, is_selftest_invocation  # noqa: PLC0415

    if is_selftest_invocation(sys.argv):
        attach_console()

    args = sys.argv[1:]
    if "--selftest" in args:
        from midi_ai.selftest import run_selftest  # noqa: PLC0415

        return run_selftest([a for a in args if a != "--selftest"])

    from midi_ai.server.__main__ import main as server_main  # noqa: PLC0415

    server_args = [a for a in args if a != "--server"]
    return server_main(server_args)


if __name__ == "__main__":
    raise SystemExit(main())
