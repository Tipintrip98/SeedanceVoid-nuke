"""
void_lite daemon — single-process, single-job TCP server.

Listens on 127.0.0.1:11500. One inference at a time (enforced with a lock).
Accepts JSON line-delimited requests; streams JSON line-delimited responses.

Run with:
    python -m void_lite.daemon  [--host 127.0.0.1] [--port 11500]

Lifetime: the daemon is meant to live as long as the user is doing VOID work.
Nuke's client auto-launches it the first time and reuses it across runs.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import time
import traceback
from typing import Optional

from . import memory as mem
from . import model as model_mod
from . import pipeline
from . import protocol as P


_JOB_LOCK = threading.Lock()
_CURRENT_CANCEL: Optional[threading.Event] = None
_CURRENT_CANCEL_LOCK = threading.Lock()


def _send(sock: socket.socket, obj: dict) -> None:
    try:
        sock.sendall((json.dumps(obj) + "\n").encode("utf-8"))
    except (BrokenPipeError, ConnectionResetError):
        pass


def _recv_one(sock: socket.socket) -> Optional[dict]:
    buf = b""
    sock.settimeout(60)
    while b"\n" not in buf:
        chunk = sock.recv(65536)
        if not chunk: return None
        buf += chunk
    line = buf.split(b"\n", 1)[0]
    return json.loads(line.decode("utf-8"))


def handle_status(sock):
    _send(sock, {
        P.KEY_STATUS: "done",
        "loaded":         model_mod.is_loaded(),
        "vram_total_gb":  mem.query_vram_total_gb(),
        "vram_free_gb":   mem.query_vram_free_gb(),
        "protocol":       P.PROTOCOL_VERSION,
    })


def handle_ping(sock):
    _send(sock, {P.KEY_STATUS: "done", "pong": True})


def handle_load(sock, req: dict):
    if not _JOB_LOCK.acquire(blocking=False):
        _send(sock, {P.KEY_STATUS: "error", P.KEY_ERROR: "another job is running"}); return
    try:
        cfg_in = req.get("config", {})
        if cfg_in:
            cfg = mem.InferenceConfig(**{**mem.auto_config().to_json(), **cfg_in})
        else:
            cfg = mem.auto_config()

        def log(msg: str): _send(sock, {P.KEY_STATUS: "progress", P.KEY_MSG: msg})

        model_mod.load(
            cogvideox_dir=req["cogvideox_dir"],
            void_ckpt=req["void_ckpt"],
            void_repo=req["void_repo"],
            second_pass_ckpt=req.get("second_pass_ckpt", ""),
            cfg=cfg, log=log)
        _send(sock, {P.KEY_STATUS: "done", "config": cfg.to_json()})
    except Exception as e:
        _send(sock, {P.KEY_STATUS: "error",
                     P.KEY_ERROR: f"{type(e).__name__}: {e}",
                     "traceback": traceback.format_exc()})
    finally:
        _JOB_LOCK.release()


def handle_unload(sock):
    model_mod.unload()
    _send(sock, {P.KEY_STATUS: "done"})


def handle_infer(sock, req: dict):
    if not _JOB_LOCK.acquire(blocking=False):
        _send(sock, {P.KEY_STATUS: "error", P.KEY_ERROR: "another job is running"}); return

    cancel = threading.Event()
    with _CURRENT_CANCEL_LOCK:
        global _CURRENT_CANCEL
        _CURRENT_CANCEL = cancel

    try:
        if not model_mod.is_loaded():
            _send(sock, {P.KEY_STATUS: "error",
                         P.KEY_ERROR: "no model loaded — call load_model first"})
            return

        def prog(msg: str, frac: float):
            _send(sock, {P.KEY_STATUS: "progress", P.KEY_MSG: msg, P.KEY_FRAC: frac})

        auto_degrade = bool(req.get("auto_degrade", True))
        attempts = 0
        last_err: Optional[Exception] = None
        while True:
            attempts += 1
            try:
                out = pipeline.run(
                    video_dir=req["video_dir"],
                    mask_dir=req["mask_dir"],
                    out_dir=req["out_dir"],
                    prompt=req.get("prompt", ""),
                    cancel_event=cancel,
                    progress=prog,
                )
                _send(sock, {P.KEY_STATUS: "done", "out_dir": out,
                             "config": model_mod.get().cfg.to_json(),
                             "attempts": attempts})
                return
            except pipeline.OutOfMemoryError as e:
                last_err = e
                if not auto_degrade:
                    raise
                current = model_mod.get().cfg
                next_cfg = mem.degrade(current)
                if next_cfg is None:
                    raise RuntimeError(
                        "OOM and no further degrade step available — "
                        "VRAM is genuinely insufficient")
                prog(f"OOM at {current.resolution}px / {current.chunk_frames}f → "
                     f"retrying at {next_cfg.resolution}px / {next_cfg.chunk_frames}f", 0.0)
                model_mod.load(
                    cogvideox_dir=model_mod.get().cogvideox_dir,
                    void_ckpt=model_mod.get().void_ckpt,
                    void_repo=model_mod.get().void_repo,
                    second_pass_ckpt=model_mod.get().second_pass_ckpt,
                    cfg=next_cfg, log=lambda m: prog(m, 0.0))
    except Exception as e:
        _send(sock, {P.KEY_STATUS: "error",
                     P.KEY_ERROR: f"{type(e).__name__}: {e}",
                     "traceback": traceback.format_exc()})
    finally:
        with _CURRENT_CANCEL_LOCK:
            _CURRENT_CANCEL = None
        _JOB_LOCK.release()


def handle_cancel(sock):
    with _CURRENT_CANCEL_LOCK:
        if _CURRENT_CANCEL is None:
            _send(sock, {P.KEY_STATUS: "done", "was_running": False}); return
        _CURRENT_CANCEL.set()
    _send(sock, {P.KEY_STATUS: "done", "was_running": True})


_DISPATCH = {
    P.OP_PING:       lambda s, r: handle_ping(s),
    P.OP_STATUS:     lambda s, r: handle_status(s),
    P.OP_LOAD_MODEL: handle_load,
    P.OP_UNLOAD:     lambda s, r: handle_unload(s),
    P.OP_INFER:      handle_infer,
    P.OP_CANCEL:     lambda s, r: handle_cancel(s),
}


def _serve_conn(conn: socket.socket, addr) -> None:
    try:
        req = _recv_one(conn)
        if req is None:
            return
        op = req.get("op")
        handler = _DISPATCH.get(op)
        if handler is None:
            _send(conn, {P.KEY_STATUS: "error", P.KEY_ERROR: f"unknown op: {op!r}"})
            return
        handler(conn, req)
    except Exception as e:
        _send(conn, {P.KEY_STATUS: "error",
                     P.KEY_ERROR: f"{type(e).__name__}: {e}",
                     "traceback": traceback.format_exc()})
    finally:
        try: conn.close()
        except Exception: pass


def serve(host: str = P.DEFAULT_HOST, port: int = P.DEFAULT_PORT) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(8)
    print(f"void_lite daemon listening on {host}:{port}", flush=True)
    try:
        while True:
            conn, addr = srv.accept()
            t = threading.Thread(target=_serve_conn, args=(conn, addr), daemon=True)
            t.start()
    except KeyboardInterrupt:
        print("\nshutting down", flush=True)
    finally:
        srv.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=P.DEFAULT_HOST)
    ap.add_argument("--port", default=P.DEFAULT_PORT, type=int)
    args = ap.parse_args()
    serve(args.host, args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
