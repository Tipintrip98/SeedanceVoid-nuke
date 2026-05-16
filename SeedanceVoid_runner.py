"""
SeedanceVoid_runner.py — UI glue, local-only (Nuke 15.0v2).

Three entry points wired to the per-tab Generate buttons:

    run_animate(node)   →  Seedance via local ComfyUI session
    run_inpaint(node)   →  VOID predict_v2v.py via subprocess
    run_ollama(node)    →  local Ollama vision model → fills 'oll_output' knob

All run in a QThread so Nuke's UI never blocks.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import traceback
from pathlib import Path

import nuke
from PySide2 import QtCore

import seedance_void_core as core

_WORKERS: dict[str, "Worker"] = {}


# ---------------------------------------------------------------------------
# Thread-safe knob updates
# ---------------------------------------------------------------------------

def _on_main(fn, *args, **kw):
    QtCore.QTimer.singleShot(0, lambda: fn(*args, **kw))

def _set_status(node, text: str):
    def apply():
        try: node['status'].setValue(text)
        except Exception: pass
    _on_main(apply)
    print(f"[SeedanceVoid:{node.name()}] {text}")


# ---------------------------------------------------------------------------
# Disk I/O for input pins
# ---------------------------------------------------------------------------

def _job_dir(node) -> Path:
    base = node['out_dir'].value().strip() or os.path.join(
        os.environ.get("NUKE_TEMP_DIR", tempfile.gettempdir()),
        "seedance_void")
    p = Path(base) / node.name()
    p.mkdir(parents=True, exist_ok=True)
    return p

def _render_input(node, input_index: int, out_path: Path,
                  frames: tuple[int, int] | None = None) -> Path | None:
    """Render the upstream of input_index to disk. None if unconnected."""
    src = node.input(input_index)
    if src is None:
        return None
    file_type = "png" if out_path.suffix.lower() == ".png" else "mov"
    w = nuke.nodes.Write(
        inputs=[src],
        file=out_path.as_posix(),
        file_type=file_type,
        channels="rgba" if file_type == "png" else "rgb",
    )
    try:
        f0, f1 = frames if frames else (nuke.root().firstFrame(),
                                        nuke.root().firstFrame())
        nuke.execute(w, f0, f1)
    finally:
        nuke.delete(w)
    return out_path


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

class Worker(QtCore.QThread):
    done   = QtCore.Signal(str)
    failed = QtCore.Signal(str)

    def __init__(self, node, op: str, params: dict):
        super().__init__()
        self.node, self.op, self.params = node, op, params
        self.cancel = threading.Event()

    def run(self):
        try:
            log = lambda m: _set_status(self.node, m)

            if self.op == 'ollama':
                text = core.auto_prompt_with_ollama(
                    self.params['first'], self.params['last'],
                    duration_s=self.params['duration_s'],
                    model=self.params['model'],
                    url=self.params['url'],
                    log=log)
                self.done.emit("PROMPT::" + text); return

            if self.op == 'animate':
                mp4 = core.run_comfy_workflow(
                    self.params['url'],
                    self.params['workflow'],
                    self.params['first'], self.params['last'],
                    self.params['prompt'],
                    resolution=self.params['resolution'],
                    duration_s=self.params['duration_s'],
                    aspect=self.params['aspect'],
                    seed=self.params['seed'],
                    out_dir=self.params['out_dir'],
                    cancel_event=self.cancel, log=log)
                self.done.emit(mp4); return

            if self.op == 'inpaint_subprocess':
                qm = os.path.join(self.params['out_dir'], "quadmask.mp4")
                core.binary_to_quadmask_mp4(self.params['mask'], qm, log=log)
                mp4 = core.run_void_local(
                    self.params['video'], qm,
                    void_repo=self.params['void_repo'],
                    void_python=self.params['void_python'],
                    cogvideox_dir=self.params['cogvideox'],
                    void_ckpt=self.params['void_ckpt'],
                    second_pass_ckpt=self.params['void_ckpt2'],
                    out_dir=self.params['out_dir'],
                    second_pass=self.params['second_pass'],
                    cancel_event=self.cancel, log=log)
                self.done.emit(mp4); return

            if self.op == 'inpaint_native':
                mp4 = core.run_void_native(
                    self.params['video_png_dir'],
                    self.params['mask_png_dir'],
                    daemon_python=self.params['daemon_python'],
                    daemon_repo=self.params['daemon_repo'],
                    void_repo=self.params['void_repo'],
                    cogvideox_dir=self.params['cogvideox'],
                    void_ckpt=self.params['void_ckpt'],
                    second_pass_ckpt=self.params['void_ckpt2'],
                    out_dir=self.params['out_dir'],
                    auto_degrade=self.params['auto_degrade'],
                    cancel_event=self.cancel, log=log)
                self.done.emit(mp4); return

            raise RuntimeError(f"unknown op {self.op}")
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}\n{traceback.format_exc()}")


def _busy_check(node) -> bool:
    w = _WORKERS.get(node.fullName())
    if w and w.isRunning():
        nuke.message("This node is already running a job. Press Cancel first.")
        return True
    return False

def _start(node, op: str, params: dict, on_done):
    w = Worker(node, op, params)
    w.done.connect(on_done)
    w.failed.connect(lambda err: _on_failure(node, err))
    _WORKERS[node.fullName()] = w
    w.start()


# ---------------------------------------------------------------------------
# Tab entry points
# ---------------------------------------------------------------------------

def run_ollama(node):
    if _busy_check(node): return
    if node.input(0) is None or node.input(1) is None:
        nuke.message("Connect 'first' and 'last' inputs."); return

    jd = _job_dir(node)
    _set_status(node, "rendering keyframes for Ollama")
    first = _render_input(node, 0, jd / "first.png")
    last  = _render_input(node, 1, jd / "last.png")

    _start(node, 'ollama', {
        'first':      str(first),
        'last':       str(last),
        'duration_s': int(node['oll_duration_hint'].value()),
        'model':      node['oll_model'].value().strip() or "qwen2.5vl:7b",
        'url':        node['oll_url'].value().strip() or "http://127.0.0.1:11434",
    }, lambda payload: _apply_prompt(node, payload))


def _apply_prompt(node, payload: str):
    text = payload.split("PROMPT::", 1)[1] if payload.startswith("PROMPT::") else payload
    node['oll_output'].setValue(text)
    _set_status(node, "prompt ready (copy to Animate tab)")


def run_animate(node):
    if _busy_check(node): return
    if node.input(0) is None or node.input(1) is None:
        nuke.message("Animate needs 'first' and 'last' inputs."); return
    wf = node['anim_workflow'].value().strip()
    if not wf or not os.path.isfile(wf):
        nuke.message("Set 'Workflow JSON' to a Comfy API-format workflow file."); return
    prompt = node['anim_prompt'].value().strip()
    if not prompt:
        nuke.message("Write a prompt in the Animate tab (or use Auto-prompt)."); return

    jd = _job_dir(node)
    _set_status(node, "rendering keyframes")
    first = _render_input(node, 0, jd / "first.png")
    last  = _render_input(node, 1, jd / "last.png")

    _start(node, 'animate', {
        'url':        node['anim_comfy_url'].value().strip() or "http://127.0.0.1:8188",
        'workflow':   wf,
        'first':      str(first),
        'last':       str(last),
        'prompt':     prompt,
        'resolution': node['anim_resolution'].value(),
        'duration_s': int(node['anim_duration'].value()),
        'aspect':     node['anim_aspect'].value(),
        'seed':       int(node['anim_seed'].value()),
        'out_dir':    str(jd),
    }, lambda mp4: _on_success(node, mp4))


def _render_input_pngseq(node, input_index: int, out_dir: Path,
                         frames: tuple[int, int]) -> Path:
    """Render upstream of input_index as a PNG sequence into out_dir."""
    src = node.input(input_index)
    if src is None:
        raise RuntimeError(f"input {input_index} is not connected")
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = (out_dir / "%06d.png").as_posix()
    w = nuke.nodes.Write(inputs=[src], file=pattern, file_type="png", channels="rgba")
    try:
        nuke.execute(w, frames[0], frames[1])
    finally:
        nuke.delete(w)
    return out_dir


def run_inpaint(node):
    if _busy_check(node): return
    if node.input(0) is None or node.input(2) is None:
        nuke.message("Inpaint needs 'first' (source clip) and 'mask' inputs."); return

    backend = node['void_backend'].value()        # "Native (low-mem)" | "Subprocess (full)"
    is_native = backend.startswith("Native")

    # Required paths shared by both backends (incl. Netflix void-model repo
    # itself — both backends need it: subprocess for predict_v2v.py, native
    # for the bundled videox_fun package)
    for k in ('void_cogvideox', 'void_ckpt', 'void_repo'):
        if not node[k].value().strip():
            nuke.message(f"Inpaint tab: '{node[k].label()}' is empty."); return

    if is_native:
        for k in ('void_daemon_python', 'void_daemon_repo'):
            if not node[k].value().strip():
                nuke.message(f"Native backend needs '{node[k].label()}'"); return
    else:
        if not node['void_python'].value().strip():
            nuke.message("Subprocess backend needs 'VOID python.exe'"); return

    jd = _job_dir(node)
    frames = (nuke.root().firstFrame(), nuke.root().lastFrame())

    if is_native:
        # PNG sequences (no mp4 round-trip; quadmask done inside daemon)
        _set_status(node, f"rendering PNG seqs  ({frames[0]}-{frames[1]})")
        video_dir = _render_input_pngseq(node, 0, jd / "video_in", frames)
        mask_dir  = _render_input_pngseq(node, 2, jd / "mask_in",  frames)
        _start(node, 'inpaint_native', {
            'video_png_dir':  str(video_dir),
            'mask_png_dir':   str(mask_dir),
            'out_dir':        str(jd),
            'daemon_python':  node['void_daemon_python'].value().strip(),
            'daemon_repo':    node['void_daemon_repo'].value().strip(),
            'void_repo':      node['void_repo'].value().strip(),
            'cogvideox':      node['void_cogvideox'].value().strip(),
            'void_ckpt':      node['void_ckpt'].value().strip(),
            'void_ckpt2':     node['void_ckpt2'].value().strip(),
            'auto_degrade':   bool(node['void_auto_degrade'].value()),
        }, lambda mp4: _on_success(node, mp4))
    else:
        _set_status(node, f"rendering source + mask MOV  ({frames[0]}-{frames[1]})")
        video = _render_input(node, 0, jd / "source.mov", frames)
        mask  = _render_input(node, 2, jd / "mask.mov",   frames)
        _start(node, 'inpaint_subprocess', {
            'video':        str(video),
            'mask':         str(mask),
            'out_dir':      str(jd),
            'void_repo':    node['void_repo'].value().strip(),
            'void_python':  node['void_python'].value().strip(),
            'cogvideox':    node['void_cogvideox'].value().strip(),
            'void_ckpt':    node['void_ckpt'].value().strip(),
            'void_ckpt2':   node['void_ckpt2'].value().strip(),
            'second_pass':  bool(node['void_second_pass'].value()),
        }, lambda mp4: _on_success(node, mp4))


def unload_native(node):
    """Free the daemon's GPU memory (model stays loadable on next run)."""
    try:
        import void_client as vc
        vc.unload_model()
        _set_status(node, "native model unloaded")
    except Exception as e:
        _set_status(node, f"unload failed: {e}")


# ---------------------------------------------------------------------------
# Common
# ---------------------------------------------------------------------------

def _on_success(node, mp4_path: str):
    _set_status(node, f"done — {Path(mp4_path).name}")
    node['last_output'].setValue(mp4_path)
    rr = node.node('result_read')
    if rr:
        rr['file'].setValue(mp4_path)
        rr['reload'].execute()

def _on_failure(node, err: str):
    _set_status(node, "FAILED — see Script Editor")
    print(f"[SeedanceVoid:{node.name()}] FAILED\n{err}")
    nuke.message(f"SeedanceVoid failed:\n\n{err.splitlines()[0]}\n\n(full traceback in Script Editor)")

def cancel(node):
    w = _WORKERS.get(node.fullName())
    if not w or not w.isRunning():
        _set_status(node, "nothing to cancel"); return
    w.cancel.set()
    _set_status(node, "cancel requested")

def open_folder(node):
    jd = _job_dir(node)
    if sys.platform == "win32":
        os.startfile(str(jd))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(jd)])
    else:
        subprocess.Popen(["xdg-open", str(jd)])

def clear_result(node):
    rr = node.node('result_read')
    if rr: rr['file'].setValue("")
    node['last_output'].setValue("")
    _set_status(node, "cleared")
