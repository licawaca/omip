"""独立 Python AI 后端启动入口（``python -m midi_ai.server``）。"""

from __future__ import annotations

import argparse
import json
import secrets
import socket
import sys

import uvicorn

from ..config import patch_runtime_env
from ..logging_setup import get_logger, setup_logging
from .app import create_app

log = get_logger("server.main")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (AttributeError, OSError, ValueError):
                pass

    setup_logging()

    parser = argparse.ArgumentParser(description="omip 独立 Python AI 后端")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--token", default="")
    args = parser.parse_args(argv)

    patch_runtime_env()
    token = args.token.strip() or secrets.token_urlsafe(32)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((args.host, int(args.port)))
    actual_port = int(sock.getsockname()[1])
    sock.listen(128)
    sock.setblocking(False)

    server_holder: list[uvicorn.Server] = []

    def _request_shutdown() -> None:
        if server_holder:
            server_holder[0].should_exit = True

    app = create_app(token=token, shutdown_cb=_request_shutdown, persist_session=True)
    config = uvicorn.Config(
        app,
        host=args.host,
        port=actual_port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    server_holder.append(server)

    # 仅输出监听主机与端口，绝不把会话 Token 打印到 stdout/日志
    sys.stdout.write(
        "OMIP_SERVER_READY " + json.dumps({"host": args.host, "port": actual_port}) + "\n"
    )
    sys.stdout.flush()
    log.info("omip AI 后端监听于 http://%s:%d", args.host, actual_port)

    try:
        server.run(sockets=[sock])
    finally:
        try:
            sock.close()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
