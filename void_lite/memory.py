"""
VRAM detection and config selection.

Two responsibilities:
  1. Report total/free VRAM (without requiring torch — falls back to nvidia-smi).
  2. Pick an inference config given a VRAM budget, with monotone degradation
     when an OOM happens.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, replace, asdict
from typing import Optional


@dataclass
class InferenceConfig:
    dtype: str          # "fp16" | "fp8"
    offload: str        # "none" | "model" | "sequential"
    tile_vae: bool
    chunk_frames: int   # frames per pass
    overlap: int        # blended overlap between chunks
    resolution: int     # short side, px (e.g. 384 → ~384x640 for 16:9)
    steps: int          # denoising steps
    guidance: float

    def to_json(self) -> dict: return asdict(self)


# Ordered from "best quality" to "least memory". Each row must use STRICTLY
# less VRAM than the previous one — that's what auto-degrade relies on.
_LADDER: list[InferenceConfig] = [
    InferenceConfig("fp16", "none",       False, 21, 4, 720, 50, 6.0),   # 40GB+
    InferenceConfig("fp16", "model",      True,  17, 4, 480, 40, 6.0),   # ~24GB
    InferenceConfig("fp8",  "model",      True,  13, 2, 480, 30, 6.0),   # ~16GB
    InferenceConfig("fp8",  "sequential", True,   9, 2, 384, 25, 6.0),   # ~12GB
    InferenceConfig("fp8",  "sequential", True,   5, 1, 256, 20, 6.0),   # ~8GB
]


def query_vram_total_gb() -> Optional[float]:
    """Best-effort total VRAM. Returns None if no NVIDIA GPU detected."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    except Exception:
        pass

    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True, timeout=4)
        mib = int(out.strip().split("\n")[0])
        return mib / 1024.0
    except Exception:
        return None


def query_vram_free_gb() -> Optional[float]:
    try:
        import torch
        if torch.cuda.is_available():
            free, _total = torch.cuda.mem_get_info(0)
            return free / (1024 ** 3)
    except Exception:
        pass
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=4)
        return int(out.strip().split("\n")[0]) / 1024.0
    except Exception:
        return None


def auto_config(vram_gb: Optional[float] = None) -> InferenceConfig:
    """Pick the most permissive config that fits the VRAM budget."""
    if vram_gb is None:
        vram_gb = query_vram_total_gb()
    if vram_gb is None:
        raise RuntimeError("no CUDA GPU detected (and nvidia-smi unavailable)")

    # Pick a row from the ladder by VRAM budget.
    if vram_gb >= 40: return _LADDER[0]
    if vram_gb >= 24: return _LADDER[1]
    if vram_gb >= 16: return _LADDER[2]
    if vram_gb >= 12: return _LADDER[3]
    if vram_gb >=  8: return _LADDER[4]
    raise RuntimeError(
        f"detected {vram_gb:.1f}GB VRAM — VOID needs ≥8GB even with all optimisations")


def degrade(cfg: InferenceConfig) -> Optional[InferenceConfig]:
    """Return a strictly lower-memory config, or None if we're already at the floor."""
    try:
        i = _LADDER.index(cfg)
    except ValueError:
        # cfg is a custom config (user override). Reduce it heuristically.
        if cfg.chunk_frames > 5:
            return replace(cfg, chunk_frames=max(5, cfg.chunk_frames // 2),
                                overlap=max(1, cfg.overlap // 2))
        if cfg.resolution > 256:
            return replace(cfg, resolution=cfg.resolution // 2 if cfg.resolution > 512
                                                                else 256)
        if cfg.offload != "sequential":
            return replace(cfg, offload="sequential")
        if cfg.dtype != "fp8":
            return replace(cfg, dtype="fp8")
        return None
    if i + 1 >= len(_LADDER):
        return None
    return _LADDER[i + 1]
