"""
seedance_void_core.py — LOCAL-ONLY backends for the SeedanceVoid Nuke gizmo.

Three independent operations, all assuming services live on this machine:

    auto_prompt_with_ollama(first_path, last_path, duration_s, model, url) -> str
    run_comfy_workflow(comfy_url, workflow_path, first_path, last_path,
                       prompt, resolution, duration_s, aspect, seed,
                       out_dir, cancel_event, log) -> mp4_path
    run_void_local(source_mp4, mask_mp4, void_repo, void_python,
                   cogvideox_dir, void_ckpt, out_dir, cancel_event, log) -> mp4_path

No cloud APIs, no auth tokens, no API keys. Only HTTP to localhost.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from threading import Event
from typing import Callable, Optional

import requests

ProgressFn = Callable[[str], None]
def _noop(msg: str) -> None: pass


def _new_job_dir(out_dir: str, prefix: str) -> Path:
    job = Path(out_dir) / f"{prefix}_{uuid.uuid4().hex[:8]}"
    job.mkdir(parents=True, exist_ok=True)
    return job

def _download(url: str, dst: Path, log: ProgressFn) -> Path:
    log(f"downloading -> {dst.name}")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                if chunk:
                    f.write(chunk)
    return dst


# ===========================================================================
# Ollama — local multimodal LLM for auto-prompting
# ===========================================================================
#
# Default model: qwen2.5vl:7b — small enough for 24GB cards, vision-capable.
# Alternatives: llava:13b, gemma3:12b, minicpm-v.
#
# Pull beforehand:   ollama pull qwen2.5vl:7b
# ---------------------------------------------------------------------------

OLLAMA_SYS = (
    "You write prompts for the Seedance 2.0 image-to-video model. "
    "Given a first frame and a last frame, describe in 2-3 sentences a single "
    "continuous {duration}-second camera move and subject motion that smoothly "
    "interpolates between them. Be specific about camera direction, pacing, "
    "and any in-frame action. No lists. Max 80 words. "
    "Respond with the prompt only — no preamble."
)

def auto_prompt_with_ollama(first_path: str,
                            last_path: str,
                            duration_s: int = 5,
                            model: str = "qwen2.5vl:7b",
                            url: str = "http://127.0.0.1:11434",
                            log: ProgressFn = _noop) -> str:
    log(f"Ollama {model} @ {url} → synthesising prompt")
    payload = {
        "model": model,
        "stream": False,
        "prompt": OLLAMA_SYS.format(duration=duration_s),
        "images": [
            base64.b64encode(Path(first_path).read_bytes()).decode("ascii"),
            base64.b64encode(Path(last_path ).read_bytes()).decode("ascii"),
        ],
        "options": {"temperature": 0.7},
    }
    r = requests.post(f"{url.rstrip('/')}/api/generate",
                      json=payload, timeout=300)
    r.raise_for_status()
    text = (r.json().get("response") or "").strip()
    log(f"Ollama returned {len(text)} chars")
    return text


# ===========================================================================
# ComfyUI — local session (default http://127.0.0.1:8188, no auth)
# ===========================================================================

def _upload_image(comfy_url: str, path: str, log: ProgressFn) -> str:
    log(f"uploading {Path(path).name} → Comfy")
    files = {
        "image":     (Path(path).name, open(path, "rb"), "image/png"),
        "overwrite": (None, "true"),
    }
    r = requests.post(f"{comfy_url.rstrip('/')}/upload/image",
                      files=files, timeout=120)
    r.raise_for_status()
    return r.json()["name"]


def _detect_frame_loaders(wf: dict, log: ProgressFn) -> tuple[str, str]:
    loaders = []
    for nid, node in wf.items():
        if node.get("class_type") == "LoadImage":
            title = (node.get("_meta", {}) or {}).get("title", "").lower()
            loaders.append((nid, title))
    if len(loaders) < 2:
        raise RuntimeError(f"workflow needs at least 2 LoadImage nodes, found {len(loaders)}")

    first_id = next((nid for nid, t in loaders if "first" in t), loaders[0][0])
    last_id  = next((nid for nid, t in loaders if "last"  in t),
                    next(nid for nid, _ in loaders if nid != first_id))
    log(f"frame loaders: first={first_id}  last={last_id}")
    return first_id, last_id


def _detect_seedance_node(wf: dict, log: ProgressFn) -> Optional[str]:
    for nid, node in wf.items():
        ct = node.get("class_type", "")
        if "Seedance" in ct or "ByteDance" in ct or "BytePlus" in ct:
            log(f"seedance node: {nid}  ({ct})")
            return nid
    log("warning: no Seedance-class node detected — only image inputs will be patched")
    return None


def _patch_seedance_inputs(node: dict, *, prompt, resolution, duration, aspect, seed):
    inp = node.setdefault("inputs", {})
    for k, v in [
        ("prompt", prompt), ("text", prompt),
        ("resolution", resolution), ("size", resolution),
        ("duration", duration), ("video_duration", duration), ("seconds", duration),
        ("aspect_ratio", aspect), ("ratio", aspect),
        ("seed", seed),
    ]:
        if v is None or v == "" or v == -1:
            continue
        if k in inp:
            inp[k] = v


def run_comfy_workflow(comfy_url: str,
                       workflow_path: str,
                       first_path: str,
                       last_path: str,
                       prompt: str,
                       *,
                       resolution: str = "480p",
                       duration_s: int = 5,
                       aspect: str = "adaptive",
                       seed: int = 1232325143,
                       out_dir: str,
                       cancel_event: Optional[Event] = None,
                       log: ProgressFn = _noop) -> str:
    comfy_url = comfy_url.rstrip("/")
    job_dir   = _new_job_dir(out_dir, "seedance")

    wf_src = json.loads(Path(workflow_path).read_text())
    wf = wf_src.get("prompt", wf_src) if isinstance(wf_src, dict) else wf_src

    first_name = _upload_image(comfy_url, first_path, log)
    last_name  = _upload_image(comfy_url, last_path,  log)

    first_id, last_id = _detect_frame_loaders(wf, log)
    wf[first_id]["inputs"]["image"] = first_name
    wf[last_id ]["inputs"]["image"] = last_name

    sid = _detect_seedance_node(wf, log)
    if sid:
        _patch_seedance_inputs(
            wf[sid],
            prompt=prompt or None,
            resolution=resolution,
            duration=duration_s,
            aspect=aspect,
            seed=seed,
        )

    client_id = str(uuid.uuid4())
    log("POST /prompt")
    r = requests.post(f"{comfy_url}/prompt",
                      headers={"Content-Type": "application/json"},
                      data=json.dumps({"prompt": wf, "client_id": client_id}),
                      timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"Comfy /prompt {r.status_code}: {r.text[:400]}")
    prompt_id = r.json()["prompt_id"]
    log(f"prompt_id = {prompt_id}")

    start = time.time()
    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("cancelled by user")
        time.sleep(3)

        h = requests.get(f"{comfy_url}/history/{prompt_id}", timeout=30).json()
        entry = h.get(prompt_id)
        elapsed = int(time.time() - start)

        if entry is None:
            log(f"[{elapsed:4d}s] queued")
        else:
            status = (entry.get("status") or {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"Comfy error: {status.get('messages')}")
            if status.get("completed") or "outputs" in entry:
                video = _find_video_output(entry["outputs"])
                if not video:
                    raise RuntimeError("Comfy finished but produced no video output")
                params = {
                    "filename":  video["filename"],
                    "subfolder": video.get("subfolder", ""),
                    "type":      video.get("type", "output"),
                }
                url = f"{comfy_url}/view?" + "&".join(
                    f"{k}={requests.utils.quote(str(v))}" for k, v in params.items()
                )
                return str(_download(url, job_dir / video["filename"], log))
            log(f"[{elapsed:4d}s] running")

        if elapsed > 900:
            raise TimeoutError("Comfy job exceeded 15 min")


def _find_video_output(outputs: dict) -> Optional[dict]:
    for nid, slots in outputs.items():
        for key in ("videos", "gifs", "video", "files"):
            blobs = slots.get(key)
            if not blobs: continue
            blob = blobs[0] if isinstance(blobs, list) else blobs
            if isinstance(blob, dict) and "filename" in blob:
                return blob
    for nid, slots in outputs.items():
        for blob in (slots.get("images") or []):
            if isinstance(blob, dict) and blob.get("filename", "").lower().endswith(
                    (".mp4", ".mov", ".webm")):
                return blob
    return None


# ===========================================================================
# VOID — local inference via predict_v2v.py
# ===========================================================================
#
# Realistic local setup:
#   git clone https://github.com/Netflix/void-model
#   hf download alibaba-pai/CogVideoX-Fun-V1.5-5b-InP --local-dir CogVideoX-Fun-V1.5-5b-InP
#   hf download netflix/void-model --local-dir .
#   create a venv with torch+cuda+diffusers+the repo's requirements.txt
#
# The repo uses a config-driven CLI. We:
#   1. lay out a data_rootdir/<seq>/  folder containing 'video.mp4' + 'quadmask_0.mp4'
#   2. invoke predict_v2v.py with --config.* overrides
#   3. pick up the result from save_path/<seq>/...
#
# Mask handling: VOID wants a quadmask MP4 (4 grey levels: 0/63/127/255).
# A binary mask from Nuke gets converted with ffmpeg to a naive quadmask
# (0=inside, 255=outside) — sufficient for static-background removal, but
# you lose interaction-aware physics. Full quality needs the SAM2+SAM3
# VLM-MASK-REASONER pipeline (out of scope for the gizmo).
# ---------------------------------------------------------------------------

def _ffmpeg_bin() -> str:
    """Use bundled Nuke ffmpeg on Windows if present, else system ffmpeg."""
    for cand in [
        r"C:\Program Files\Nuke15.0v2\ffmpeg.exe",
        r"C:\Program Files\Nuke15.0v2\bin\ffmpeg.exe",
        "ffmpeg",
    ]:
        if shutil.which(cand) or os.path.isfile(cand):
            return cand
    return "ffmpeg"


def binary_to_quadmask_mp4(binary_mp4: str, out_path: str, log: ProgressFn) -> str:
    """
    Convert a black/white binary mask MP4 into a naive VOID quadmask MP4.
    Pixels above 50% luma become 0 (object to remove), the rest become 255 (background).
    No overlap (63) or interaction (127) regions — that's the part you forgo without SAM.
    """
    log(f"converting binary mask → naive quadmask {Path(out_path).name}")
    # lutyuv: invert+threshold. White-in input means 'remove' → output 0.
    f = "format=gray,lutyuv=y='if(gt(val,127),0,255)',format=yuv420p"
    cmd = [_ffmpeg_bin(), "-y", "-i", binary_mp4, "-vf", f,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", out_path]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg quadmask failed:\n{proc.stderr[-800:]}")
    return out_path


def run_void_local(source_mp4: str,
                   mask_mp4: str,
                   *,
                   void_repo: str,
                   void_python: str,
                   cogvideox_dir: str,
                   void_ckpt: str,
                   second_pass_ckpt: str = "",
                   out_dir: str,
                   second_pass: bool = False,
                   cancel_event: Optional[Event] = None,
                   log: ProgressFn = _noop) -> str:
    """
    Run VOID locally via predict_v2v.py. All paths absolute.
        void_repo        = clone of github.com/Netflix/void-model
        void_python      = python.exe of the venv that has torch+diffusers
        cogvideox_dir    = local CogVideoX-Fun-V1.5-5b-InP folder
        void_ckpt        = path to void_pass1.safetensors
        second_pass_ckpt = path to void_pass2.safetensors (only if second_pass=True)
    """
    for label, p in [("void_repo", void_repo), ("void_python", void_python),
                     ("cogvideox_dir", cogvideox_dir), ("void_ckpt", void_ckpt)]:
        if not p or not os.path.exists(p):
            raise RuntimeError(f"VOID {label} does not exist: {p!r}")

    job_dir   = _new_job_dir(out_dir, "void")
    seq_name  = "nuke_seq"
    seq_dir   = job_dir / "data_rootdir" / seq_name
    seq_dir.mkdir(parents=True, exist_ok=True)

    # Layout: data_rootdir/<seq>/{video.mp4, quadmask_0.mp4}
    shutil.copy2(source_mp4, seq_dir / "video.mp4")
    shutil.copy2(mask_mp4,   seq_dir / "quadmask_0.mp4")

    save_path = job_dir / "out"
    save_path.mkdir(exist_ok=True)
    predict = os.path.join(void_repo, "inference", "cogvideox_fun", "predict_v2v.py")
    config  = os.path.join(void_repo, "config", "quadmask_cogvideox.py")

    cmd = [
        void_python, predict,
        "--config", config,
        f"--config.data.data_rootdir={(job_dir / 'data_rootdir').as_posix()}",
        f"--config.experiment.run_seqs={seq_name}",
        f"--config.experiment.save_path={save_path.as_posix()}",
        f"--config.video_model.model_name={Path(cogvideox_dir).as_posix()}",
        f"--config.video_model.transformer_path={Path(void_ckpt).as_posix()}",
    ]
    if second_pass and second_pass_ckpt:
        cmd.append(f"--config.video_model.second_pass_transformer_path="
                   f"{Path(second_pass_ckpt).as_posix()}")
        cmd.append("--config.experiment.second_pass=True")

    log("VOID local → " + " ".join(os.path.basename(cmd[0:1][0])
                                   + " " + Path(cmd[1]).name + " ..."))
    log(f"full command logged below")
    log(" ".join(cmd))

    # Long-running. Stream stderr/stdout via Popen so we can cancel.
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, cwd=void_repo)
    try:
        for line in proc.stdout:                       # type: ignore[union-attr]
            log(line.rstrip())
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                raise RuntimeError("cancelled by user")
    finally:
        proc.wait()

    if proc.returncode != 0:
        raise RuntimeError(f"VOID predict_v2v.py exited {proc.returncode}")

    # Output convention: save_path/<seq>/... — find the first mp4.
    candidates = sorted((save_path).rglob("*.mp4"))
    if not candidates:
        raise RuntimeError(f"VOID produced no mp4 under {save_path}")
    return str(candidates[0])


# ===========================================================================
# VOID — native (in-process daemon, low-memory)
# ===========================================================================

def run_void_native(video_png_dir: str,
                    mask_png_dir: str,
                    *,
                    daemon_python: str,
                    daemon_repo: str,
                    void_repo: str,
                    cogvideox_dir: str,
                    void_ckpt: str,
                    second_pass_ckpt: str = "",
                    out_dir: str,
                    prompt: str = "",
                    auto_degrade: bool = True,
                    cancel_event: Optional[Event] = None,
                    log: ProgressFn = _noop) -> str:
    """
    Talk to the void_lite daemon. Loads the model on first call (slow), then
    runs inference on the (video, mask) PNG sequences. Output is a PNG
    sequence; we encode it to mp4 here so the gizmo's Read can show it.

    daemon_python = python.exe of the daemon's venv (torch+cuda+diffusers+VOID requirements)
    daemon_repo   = folder that contains the 'void_lite' package (this gizmo folder)
    void_repo     = clone of github.com/Netflix/void-model (contains 'videox_fun' package)
    """
    import void_client as vc

    vc.ensure_daemon(daemon_python, daemon_repo, log=log)

    st = vc.status()
    vram = st.get("vram_total_gb")
    log(f"daemon up — VRAM {vram:.1f}GB total" if vram else "daemon up (no VRAM info)")

    if not st.get("loaded"):
        log("loading CogVideoX-Fun + VOID weights (first run, slow)")
        vc.load_model(cogvideox_dir, void_ckpt, void_repo,
                      second_pass_ckpt=second_pass_ckpt,
                      on_progress=log)

    job_dir = _new_job_dir(out_dir, "void_native")
    out_png = job_dir / "frames"
    out_png.mkdir(exist_ok=True)

    def on_prog(msg: str, frac: float):
        log(f"[{int(frac*100):3d}%] {msg}")

    result = vc.infer(video_dir=video_png_dir,
                      mask_dir=mask_png_dir,
                      out_dir=str(out_png),
                      prompt=prompt,
                      on_progress=on_prog,
                      cancel_event=cancel_event,
                      auto_degrade=auto_degrade)
    log(f"daemon done — attempts={result.get('attempts', 1)}  "
        f"cfg={result.get('config', {})}")

    # Encode the result sequence to mp4 (so the gizmo's Read can show it).
    mp4 = job_dir / "void_native.mp4"
    _encode_png_seq_to_mp4(str(out_png), str(mp4), log=log)
    return str(mp4)


def _encode_png_seq_to_mp4(png_dir: str, out_mp4: str, fps: int = 24,
                           log: ProgressFn = _noop) -> str:
    log(f"encoding {Path(png_dir).name} → {Path(out_mp4).name}")
    cmd = [_ffmpeg_bin(), "-y", "-framerate", str(fps),
           "-i", os.path.join(png_dir, "%06d.png"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
           out_mp4]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg encode failed:\n{proc.stderr[-800:]}")
    return out_mp4


# ===========================================================================
# Smoke tests
# ===========================================================================

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("ollama")
    sp.add_argument("--first", required=True); sp.add_argument("--last", required=True)
    sp.add_argument("--model", default="qwen2.5vl:7b")
    sp.add_argument("--url",   default="http://127.0.0.1:11434")

    sp = sub.add_parser("comfy")
    sp.add_argument("--url", default="http://127.0.0.1:8188")
    sp.add_argument("--workflow", required=True)
    sp.add_argument("--first", required=True); sp.add_argument("--last", required=True)
    sp.add_argument("--prompt", default="")
    sp.add_argument("--out", default="./out")

    sp = sub.add_parser("void")
    sp.add_argument("--video", required=True); sp.add_argument("--mask", required=True)
    sp.add_argument("--void-repo", required=True)
    sp.add_argument("--void-python", required=True)
    sp.add_argument("--cogvideox", required=True)
    sp.add_argument("--ckpt", required=True)
    sp.add_argument("--out", default="./out")

    a = p.parse_args()
    log = lambda m: print(m, flush=True)

    if a.cmd == "ollama":
        print(auto_prompt_with_ollama(a.first, a.last, model=a.model, url=a.url, log=log))
    elif a.cmd == "comfy":
        print(run_comfy_workflow(a.url, a.workflow, a.first, a.last, a.prompt,
                                 out_dir=a.out, log=log))
    elif a.cmd == "void":
        # convert mask first
        qm = os.path.join(a.out, "quadmask.mp4")
        os.makedirs(a.out, exist_ok=True)
        binary_to_quadmask_mp4(a.mask, qm, log=log)
        print(run_void_local(a.video, qm,
                             void_repo=a.void_repo, void_python=a.void_python,
                             cogvideox_dir=a.cogvideox, void_ckpt=a.ckpt,
                             out_dir=a.out, log=log))
