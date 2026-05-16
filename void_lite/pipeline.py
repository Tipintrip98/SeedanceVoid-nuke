"""
High-level inference: (png frame seq + binary mask seq) → png frame seq.

Verified call signature against:
  Netflix/void-model/inference/cogvideox_fun/predict_v2v.py  (main, late 2025)
  videox_fun/utils/utils.py::get_video_mask_input

Key facts:
  · pipeline input video tensor shape  : (1, 3, T, H, W) float32 in [0,1]
  · pipeline input mask  tensor shape  : (1, 1, T, H, W) float32 in [0,1]
        1.0 = remove, 0.0 = keep
  · pipeline call kwargs (full):
        prompt, num_frames, negative_prompt, height, width, generator,
        guidance_scale, num_inference_steps, video, mask_video, strength,
        use_trimask, zero_out_mask_region, skip_unet, use_vae_mask, stack_mask
  · result.videos  (NOT .frames)
"""

from __future__ import annotations

import os
from pathlib import Path
from threading import Event
from typing import Callable, Optional

import numpy as np
from PIL import Image

from . import model as model_mod
from .chunking import plan_chunks, stitch
from .quadmask import binary_to_void_mask, to_pipeline_tensor


class OutOfMemoryError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Disk I/O
# ---------------------------------------------------------------------------

def _load_png_seq(folder: str) -> np.ndarray:
    files = sorted(Path(folder).glob("*.png"))
    if not files:
        raise FileNotFoundError(f"no PNGs in {folder}")
    frames = [np.array(Image.open(f).convert("RGB")) for f in files]
    return np.stack(frames, axis=0)  # (T, H, W, 3) uint8


def _load_mask_seq(folder: str) -> np.ndarray:
    files = sorted(Path(folder).glob("*.png"))
    if not files:
        raise FileNotFoundError(f"no PNGs in {folder}")
    frames = [np.array(Image.open(f).convert("L")) for f in files]
    return np.stack(frames, axis=0)  # (T, H, W) uint8


def _save_png_seq(arr: np.ndarray, folder: str) -> None:
    os.makedirs(folder, exist_ok=True)
    for i, frame in enumerate(arr):
        Image.fromarray(frame).save(os.path.join(folder, f"{i:06d}.png"),
                                    compress_level=3)


def _resize_to_short_side(arr: np.ndarray, short: int) -> np.ndarray:
    """Resize so that min(H,W) == short, preserving aspect, rounded to mult of 8."""
    t, h, w = arr.shape[:3]
    if h <= w:
        new_h, new_w = short, int(round(w * short / h))
    else:
        new_h, new_w = int(round(h * short / w)), short
    new_h = ((new_h + 7) // 8) * 8
    new_w = ((new_w + 7) // 8) * 8
    if new_h == h and new_w == w:
        return arr

    is_rgb = arr.ndim == 4
    out_shape = (t, new_h, new_w, arr.shape[3]) if is_rgb else (t, new_h, new_w)
    out = np.empty(out_shape, dtype=arr.dtype)
    interp = Image.BILINEAR if is_rgb else Image.NEAREST
    for i in range(t):
        out[i] = np.array(Image.fromarray(arr[i]).resize((new_w, new_h), interp))
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(*,
        video_dir: str,
        mask_dir: str,
        out_dir: str,
        prompt: str = "",
        negative_prompt: str = "",
        cancel_event: Optional[Event] = None,
        progress: Callable[[str, float], None] = lambda m, f: None) -> str:
    lm = model_mod.get()
    cfg = lm.cfg

    progress("loading frames", 0.02)
    frames_u8 = _load_png_seq(video_dir)
    masks_u8  = _load_mask_seq(mask_dir)
    if frames_u8.shape[0] != masks_u8.shape[0]:
        raise ValueError(
            f"frame count mismatch: video={frames_u8.shape[0]} mask={masks_u8.shape[0]}")

    progress("resizing", 0.05)
    frames_u8 = _resize_to_short_side(frames_u8, cfg.resolution)
    masks_u8  = _resize_to_short_side(masks_u8,  cfg.resolution)
    mask_f32  = binary_to_void_mask(masks_u8, dilate_px=2)

    chunks = plan_chunks(frames_u8.shape[0], cfg.chunk_frames, cfg.overlap)
    progress(f"{len(chunks)} chunks of {cfg.chunk_frames} frames", 0.08)

    chunk_outs: list[np.ndarray] = []
    for i, chk in enumerate(chunks):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("cancelled by user")
        progress(f"chunk {i+1}/{len(chunks)}", 0.1 + 0.85 * (i / len(chunks)))
        try:
            out_chunk = _run_chunk(
                lm.pipe,
                frames_u8[chk.start:chk.end],
                mask_f32  [chk.start:chk.end],
                prompt=prompt,
                negative_prompt=negative_prompt,
                steps=cfg.steps,
                guidance=cfg.guidance,
            )
        except RuntimeError as e:
            msg = str(e).lower()
            if "out of memory" in msg or "cuda oom" in msg or \
               type(e).__name__ == "OutOfMemoryError":
                import torch
                torch.cuda.empty_cache()
                raise OutOfMemoryError(str(e)) from e
            raise
        chunk_outs.append(out_chunk)

    progress("stitching", 0.96)
    stitched = stitch(chunks, chunk_outs, frames_u8.shape[0],
                      frames_u8.shape[1], frames_u8.shape[2], 3)

    progress("writing PNGs", 0.99)
    _save_png_seq(stitched, out_dir)
    progress("done", 1.0)
    return out_dir


# ---------------------------------------------------------------------------
# Single chunk
# ---------------------------------------------------------------------------

def _run_chunk(pipe,
               frames_u8: np.ndarray,    # (T, H, W, 3)
               mask_f32:  np.ndarray,    # (T, H, W)
               *,
               prompt: str,
               negative_prompt: str,
               steps: int,
               guidance: float) -> np.ndarray:
    import torch

    t, h, w = frames_u8.shape[:3]
    # video: (1, 3, T, H, W) float32 [0,1]
    video = torch.from_numpy(frames_u8).permute(3, 0, 1, 2).float() / 255.0
    video = video.unsqueeze(0).contiguous()
    # mask: (1, 1, T, H, W) float32 [0,1] (1.0=remove)
    mask = to_pipeline_tensor(mask_f32).contiguous()

    gen = torch.Generator(device="cpu").manual_seed(42)

    with torch.inference_mode():
        result = pipe(
            prompt=prompt or "",
            num_frames=t,
            negative_prompt=negative_prompt or "",
            height=h,
            width=w,
            generator=gen,
            guidance_scale=guidance,
            num_inference_steps=steps,
            video=video,
            mask_video=mask,
            strength=1.0,
            # VOID-specific kwargs (predict_v2v.py defaults):
            use_trimask=True,
            zero_out_mask_region=False,
            skip_unet=False,
            use_vae_mask=True,
            stack_mask=False,
        )

    # result.videos: (B, C, T, H, W) float in [0,1]  OR  list/ndarray.
    videos = getattr(result, "videos", None)
    if videos is None:
        videos = result["videos"] if isinstance(result, dict) else result
    arr = videos[0] if hasattr(videos, "shape") and videos.ndim == 5 else videos
    if hasattr(arr, "detach"):
        arr = arr.detach().to("cpu", torch.float32).numpy()
    # → (T, H, W, 3) uint8
    if arr.ndim == 4 and arr.shape[0] in (1, 3):
        # (C, T, H, W) → (T, H, W, C)
        arr = np.transpose(arr, (1, 2, 3, 0))
    arr = (np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)
    return arr
