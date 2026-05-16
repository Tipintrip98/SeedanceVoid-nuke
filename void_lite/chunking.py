"""
Sliding-window chunking for long video inference.

CogVideoX is trained on short (~13-49 frame) sequences. Longer clips don't
fit in memory and the model doesn't see them as one coherent context anyway.
We process the clip in chunks of N frames, with O overlapping frames between
chunks that we crossfade in the output. Crossfade keeps motion continuous
across boundaries instead of showing a hard seam.

Pure numpy here — the actual inference call lives in pipeline.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List
import numpy as np


@dataclass
class Chunk:
    start: int       # absolute frame index of first frame
    end: int         # absolute frame index after last frame (exclusive)
    fade_in: int     # leading frames to crossfade against previous chunk
    fade_out: int    # trailing frames to crossfade with next chunk


def plan_chunks(num_frames: int, chunk: int, overlap: int) -> List[Chunk]:
    """Plan how the clip is split. The last chunk may be shorter."""
    if chunk <= overlap:
        raise ValueError(f"chunk ({chunk}) must be > overlap ({overlap})")
    chunks: list[Chunk] = []
    pos = 0
    while pos < num_frames:
        end = min(pos + chunk, num_frames)
        fade_in  = overlap if pos > 0 else 0
        fade_out = overlap if end < num_frames else 0
        chunks.append(Chunk(pos, end, fade_in, fade_out))
        if end >= num_frames:
            break
        pos = end - overlap
    return chunks


def stitch(chunks: List[Chunk],
           chunk_outputs: List[np.ndarray],
           total_frames: int,
           h: int, w: int, c: int = 3) -> np.ndarray:
    """
    Blend chunk outputs into the final (T, H, W, C) buffer with cosine-weighted
    crossfade across each `fade_in` / `fade_out` region.
    """
    out = np.zeros((total_frames, h, w, c), dtype=np.float32)
    acc = np.zeros((total_frames, 1, 1, 1), dtype=np.float32)

    for chk, frames in zip(chunks, chunk_outputs):
        n = chk.end - chk.start
        assert frames.shape[0] == n, f"chunk frame count mismatch ({frames.shape[0]} != {n})"
        w_t = np.ones(n, dtype=np.float32)
        if chk.fade_in:
            ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, chk.fade_in, endpoint=False))
            w_t[:chk.fade_in] *= ramp
        if chk.fade_out:
            ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, chk.fade_out, endpoint=False))
            w_t[-chk.fade_out:] *= ramp[::-1]
        w_t = w_t.reshape(-1, 1, 1, 1)
        out[chk.start:chk.end] += frames.astype(np.float32) * w_t
        acc[chk.start:chk.end] += w_t

    return (out / np.maximum(acc, 1e-6)).clip(0, 255).astype(np.uint8)
