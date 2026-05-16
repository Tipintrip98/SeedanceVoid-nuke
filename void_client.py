"""
void_client.py — runs in NUKE's python, talks to the void_lite daemon.

Public API (used by seedance_void_core.run_void_native):

    ensure_daemon(daemon_python, daemon_repo) -> None
    status() -> dict
    load_model(cogvideox_dir, void_ckpt, second_pass_ckpt="") -> dict
    unload_model() -> None
    infer(video_dir, mask_dir, out_dir, prompt="", on_progress=None,
          cancel_event=None) -> dict
    cancel() -> None

Auto-launch: ensure_daemon() pings the daemon; if it's not up, spawns it as
a background subprocess via the given python.exe and waits up to 30s for the
port to open.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from threading import Event
from typing import Callable, Optional

# void_lite/protocol.py is plain stdlib — Nuke's python can import it directly.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from void_lite import protocol as P  # noqa: E402


_DAEMON_PROC: Optional[subprocess.Popen] = None


# ---------------------------------------------------------------------------
# Connection helpers
# ---------------------------------------------------------------------------

def _connect(timeout: float = 5.0) -> socket.socket:
    return P.connect(timeout=timeout)


def _port_open(host: str = P.DEFAULT_HOST, port: int = P.DEFAULT_PORT) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.5)
    try:
        s.connect((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

def ensure_daemon(daemon_python: str, daemon_repo: str,
                  timeout: float = 30.0,
                  log: Callable[[str], None] = print) -> None:
    """If the daemon isn't responding, spawn it in the background."""
    if _port_open():
        log("daemon already running")
        return

    if not os.path.isfile(daemon_python):
        raise FileNotFoundError(f"daemon python not found: {daemon_python}")
    if not os.path.isdir(os.path.join(daemon_repo, "void_lite")):
        raise FileNotFoundError(f"void_lite not found under {daemon_repo}")

    log(f"launching daemon: {daemon_python} -m void_lite.daemon")
    env = os.environ.copy()
    env["PYTHONPATH"] = daemon_repo + os.pathsep + env.get("PYTHONPATH", "")

    creationflags = 0
    if sys.platform == "win32":
        # Detach so Nuke can exit without killing the daemon.
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | 0x00000008  # DETACHED_PROCESS

    global _DAEMON_PROC
    _DAEMON_PROC = subprocess.Popen(
        [daemon_python, "-m", "void_lite.daemon"],
        cwd=daemon_repo, env=env,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )

    t0 = time.time()
    while time.time() - t0 < timeout:
        if _port_open():
            log("daemon up"); return
        time.sleep(0.5)
    raise TimeoutError(f"daemon did not open port {P.DEFAULT_PORT} within {timeout:.0f}s")


def status() -> dict:
    s = _connect()
    try:
        P.send_request(s, {"op": P.OP_STATUS})
        for resp in P.recv_responses(s):
            return resp
    finally:
        s.close()
    return {"status": "error", "error": "no response"}


def load_model(cogvideox_dir: str, void_ckpt: str, void_repo: str,
               second_pass_ckpt: str = "",
               config: Optional[dict] = None,
               on_progress: Optional[Callable[[str], None]] = None) -> dict:
    s = _connect(timeout=10)
    try:
        P.send_request(s, {
            "op": P.OP_LOAD_MODEL,
            "cogvideox_dir": cogvideox_dir,
            "void_ckpt": void_ckpt,
            "void_repo": void_repo,
            "second_pass_ckpt": second_pass_ckpt,
            "config": config or {},
        })
        last = {}
        for resp in P.recv_responses(s):
            last = resp
            if resp.get(P.KEY_STATUS) == "progress" and on_progress:
                on_progress(resp.get(P.KEY_MSG, ""))
            elif resp.get(P.KEY_STATUS) == "error":
                raise RuntimeError(resp.get(P.KEY_ERROR, "load failed"))
        return last
    finally:
        s.close()


def unload_model() -> None:
    s = _connect()
    try:
        P.send_request(s, {"op": P.OP_UNLOAD})
        for _ in P.recv_responses(s):
            pass
    finally:
        s.close()


def infer(video_dir: str, mask_dir: str, out_dir: str,
          prompt: str = "",
          on_progress: Optional[Callable[[str, float], None]] = None,
          cancel_event: Optional[Event] = None,
          auto_degrade: bool = True) -> dict:
    """Blocking call. Streams progress; on cancel_event sends OP_CANCEL on a
    side channel and lets the daemon clean up."""
    s = _connect(timeout=10)
    cancel_sent = False
    try:
        P.send_request(s, {
            "op": P.OP_INFER,
            "video_dir": video_dir,
            "mask_dir":  mask_dir,
            "out_dir":   out_dir,
            "prompt":    prompt,
            "auto_degrade": auto_degrade,
        })
        s.settimeout(1.0)
        buf = b""
        last: dict = {}
        while True:
            if cancel_event is not None and cancel_event.is_set() and not cancel_sent:
                _send_cancel()
                cancel_sent = True
            try:
                chunk = s.recv(65536)
            except socket.timeout:
                continue
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip(): continue
                import json
                obj = json.loads(line)
                last = obj
                st = obj.get(P.KEY_STATUS)
                if st == "progress" and on_progress:
                    on_progress(obj.get(P.KEY_MSG, ""), obj.get(P.KEY_FRAC, 0.0))
                elif st == "error":
                    raise RuntimeError(obj.get(P.KEY_ERROR, "infer failed"))
                elif st == "done":
                    return obj
        return last
    finally:
        s.close()


def _send_cancel() -> None:
    try:
        s = _connect(timeout=2)
        P.send_request(s, {"op": P.OP_CANCEL})
        for _ in P.recv_responses(s):
            pass
        s.close()
    except Exception:
        pass


def cancel() -> None:
    _send_cancel()
