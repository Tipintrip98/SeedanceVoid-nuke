"""
Singleton loader for CogVideoX-Fun-InP + VOID weights, using the videox_fun
package shipped INSIDE Netflix/void-model (not the upstream aigc-apps one —
VOID's pipeline has extra kwargs the upstream doesn't accept).

Setup expected on disk:
    <void_repo>/                          # clone of github.com/Netflix/void-model
        videox_fun/                       # python package, added to sys.path
        config/quadmask_cogvideox.py
        ...
    <cogvideox_dir>/                      # alibaba-pai/CogVideoX-Fun-V1.5-5b-InP
        transformer/  vae/  text_encoder/  tokenizer/  scheduler/
    <void_ckpt>                           # netflix/void-model/void_pass1.safetensors

Verified against predict_v2v.py and utils.py at main (late 2025).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Optional

from .memory import InferenceConfig


@dataclass
class LoadedModel:
    pipe: object        # CogVideoXFunInpaintPipeline
    cfg:  InferenceConfig
    cogvideox_dir: str
    void_ckpt: str
    second_pass_ckpt: str
    void_repo: str


_LOADED: Optional[LoadedModel] = None


def is_loaded() -> bool:
    return _LOADED is not None


def get() -> LoadedModel:
    if _LOADED is None:
        raise RuntimeError("no model loaded — call load() first")
    return _LOADED


def unload() -> None:
    global _LOADED
    if _LOADED is None: return
    try:
        import torch
        del _LOADED.pipe
        _LOADED = None
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    except Exception:
        _LOADED = None


def _ensure_videox_fun_importable(void_repo: str, log) -> None:
    """Prepend the cloned VOID repo to sys.path so `import videox_fun` works."""
    if not os.path.isdir(os.path.join(void_repo, "videox_fun")):
        raise FileNotFoundError(
            f"'videox_fun' package not found under {void_repo}. "
            f"Pass the root of your Netflix/void-model clone.")
    if void_repo not in sys.path:
        sys.path.insert(0, void_repo)
        log(f"sys.path += {void_repo}")


def load(*, cogvideox_dir: str,
            void_ckpt: str,
            void_repo: str,
            second_pass_ckpt: str = "",
            cfg: InferenceConfig,
            log=print) -> LoadedModel:
    """Load all components, overlay VOID weights, apply memory optimisations."""
    global _LOADED
    if _LOADED is not None:
        log("model already loaded — unloading first")
        unload()

    for label, p in [("cogvideox_dir", cogvideox_dir),
                     ("void_ckpt", void_ckpt),
                     ("void_repo", void_repo)]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"{label} not found: {p}")

    _ensure_videox_fun_importable(void_repo, log)

    import torch
    from safetensors.torch import load_file as load_safetensors

    # diffusers components live in standard places; VOID's repo wraps them
    # in videox_fun for the pipeline and for the InP transformer subclass.
    from diffusers import (
        AutoencoderKLCogVideoX,
        CogVideoXDDIMScheduler,
    )
    from transformers import T5EncoderModel, T5Tokenizer
    from videox_fun.models import CogVideoXTransformer3DModel
    from videox_fun.pipeline import CogVideoXFunInpaintPipeline

    weight_dtype = torch.bfloat16    # VOID's reference dtype
    log(f"loading CogVideoX-Fun-InP from {cogvideox_dir}  (dtype=bf16, "
        f"target cfg={cfg.dtype})")

    log("  · transformer")
    transformer = CogVideoXTransformer3DModel.from_pretrained(
        cogvideox_dir,
        subfolder="transformer",
        low_cpu_mem_usage=True,
        torch_dtype=weight_dtype,
    )

    log(f"  · overlaying VOID weights from {void_ckpt}")
    sd = load_safetensors(void_ckpt)
    sd = sd["state_dict"] if "state_dict" in sd else sd
    missing, unexpected = transformer.load_state_dict(sd, strict=False)
    if missing:
        log(f"    warn: {len(missing)} missing keys (first: {missing[:3]})")
    if unexpected:
        log(f"    warn: {len(unexpected)} unexpected keys (first: {unexpected[:3]})")
    del sd

    log("  · vae")
    vae = AutoencoderKLCogVideoX.from_pretrained(
        cogvideox_dir, subfolder="vae").to(weight_dtype)

    log("  · tokenizer + text_encoder (T5)")
    tokenizer    = T5Tokenizer.from_pretrained(cogvideox_dir, subfolder="tokenizer")
    text_encoder = T5EncoderModel.from_pretrained(
        cogvideox_dir, subfolder="text_encoder", torch_dtype=weight_dtype)

    log("  · scheduler")
    scheduler = CogVideoXDDIMScheduler.from_pretrained(cogvideox_dir, subfolder="scheduler")

    log("  · assembling pipeline")
    pipe = CogVideoXFunInpaintPipeline(
        vae=vae,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        transformer=transformer,
        scheduler=scheduler,
    )

    # --- fp8 (uses VOID's own helpers, no bitsandbytes) ---
    if cfg.dtype == "fp8":
        try:
            from videox_fun.utils.fp8_optimization import (
                convert_model_weight_to_float8,
                convert_weight_dtype_wrapper,
            )
            log("  · converting transformer weights → fp8 (e4m3fn)")
            convert_model_weight_to_float8(pipe.transformer)
            convert_weight_dtype_wrapper(pipe.transformer, weight_dtype)
        except Exception as e:
            log(f"  · fp8 conversion skipped ({e}); keeping bf16")

    # --- VAE memory ---
    if cfg.tile_vae:
        log("  · vae.enable_tiling() + enable_slicing()")
        pipe.vae.enable_tiling()
        pipe.vae.enable_slicing()

    # --- CPU offload / device placement ---
    if cfg.offload == "sequential":
        log("  · enable_sequential_cpu_offload (slow, very low VRAM)")
        pipe.enable_sequential_cpu_offload()
    elif cfg.offload == "model":
        log("  · enable_model_cpu_offload")
        pipe.enable_model_cpu_offload()
    else:
        log("  · pipe.to('cuda')")
        pipe.to("cuda")

    _LOADED = LoadedModel(pipe=pipe, cfg=cfg,
                          cogvideox_dir=cogvideox_dir,
                          void_ckpt=void_ckpt,
                          second_pass_ckpt=second_pass_ckpt,
                          void_repo=void_repo)
    log("model ready")
    return _LOADED
