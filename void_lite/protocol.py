"""
Wire protocol between Nuke (void_client) and the daemon.

Transport: TCP socket on 127.0.0.1, line-delimited JSON. Each frame is one
JSON object followed by '\\n'. Requests are sent on the connection;
the server may write 0..N progress frames and exactly one terminal frame
({"status": "done", ...} or {"status": "error", "error": "..."}).

This module is dependency-free so both sides (Nuke's python and the daemon's
venv) can import it without dragging in torch.
"""

from __future__ import annotations

import json
import socket
from typing import Iterator

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 11500
PROTOCOL_VERSION = 1


# Request "op" values
OP_PING        = "ping"
OP_STATUS      = "status"
OP_LOAD_MODEL  = "load_model"
OP_UNLOAD      = "unload_model"
OP_INFER       = "infer"
OP_CANCEL      = "cancel"          # sent on a SEPARATE connection, hits the active job

# Response keys
KEY_STATUS = "status"     # "progress" | "done" | "error"
KEY_ERROR  = "error"
KEY_MSG    = "msg"
KEY_FRAC   = "frac"       # float 0..1


def send_request(sock: socket.socket, payload: dict) -> None:
    sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))


def recv_responses(sock: socket.socket) -> Iterator[dict]:
    """Yield JSON frames until the connection closes or a terminal frame arrives."""
    buf = b""
    while True:
        chunk = sock.recv(65536)
        if not chunk:
            return
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            if not line.strip():
                continue
            try:
                obj = json.loads(line.decode("utf-8"))
            except json.JSONDecodeError as e:
                yield {KEY_STATUS: "error", KEY_ERROR: f"bad json from daemon: {e}"}
                return
            yield obj
            if obj.get(KEY_STATUS) in ("done", "error"):
                return


def connect(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
            timeout: float = 5.0) -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect((host, port))
    s.settimeout(None)  # blocking after handshake
    return s
