# SeedanceVoid — local-only Nuke 15.0v2 gizmo

Single Nuke node, **three local AI tools each on its own tab**. No cloud APIs, no auth tokens, no API keys — everything talks to localhost.

| Tab          | Backend                                            | Runs on            |
|--------------|----------------------------------------------------|--------------------|
| **Animate**  | Local **ComfyUI** session (`http://127.0.0.1:8188`) | Your Comfy install |
| **Inpaint**  | Local **Netflix VOID** via `predict_v2v.py`        | Subprocess in your VOID venv |
| **Auto-prompt** | Local **Ollama** vision model (`localhost:11434`) | Ollama daemon      |
| Common       | Output dir, status, cancel, open folder            | —                  |

Inputs:
```
0  first  — first keyframe        (Animate) / source clip  (Inpaint)
1  last   — last  keyframe        (Animate only)
2  mask   — binary mask sequence  (Inpaint only)
```

## Two VOID backends

| Backend | When to use | VRAM |
|---|---|---|
| **Native (low-mem)** | Default. Long-lived daemon, model stays loaded between runs, auto-degrades on OOM (chunk_frames + resolution halved on each retry). | 12-48GB |
| **Subprocess (full)** | Use upstream `predict_v2v.py` verbatim — most faithful to Netflix's reference. | 40GB+ |

## Honest limitations

- **12GB VRAM is borderline.** Even with fp8 + sequential CPU offload + VAE tiling + 9-frame chunks, you're at the edge. Expect inference times of tens of minutes for a few seconds of footage and output ~384px on the short side. On 4090/A6000+ the ladder in [void_lite/memory.py](void_lite/memory.py) picks a higher rung automatically.
- **Naive single-channel mask**: VOID is interaction-aware via a 4-value quadmask (0/63/127/255). This gizmo synthesises a mask with three values — 1.0 (remove), 0.5 (a thin dilation ring), 0.0 (keep) — sufficient for "remove a sign from a wall" cases, but you lose the "objects fall when the person is removed" physics. Full quadmasks need the upstream SAM2 + SAM3 + VLM-MASK-REASONER pipeline.
- **Workflow detection in Comfy**: finds `LoadImage` and Seedance nodes by class name / title. Tweak `_patch_seedance_inputs` in [seedance_void_core.py](seedance_void_core.py) if your Seedance custom node uses unusual input keys.

## Verified vs unverified

After cross-checking against the actual sources in `Netflix/void-model@main`:

| Piece | Status | Source |
|---|---|---|
| Package name `videox_fun` (NOT `cogvideox`) | ✅ verified | repo root |
| Pipeline class `CogVideoXFunInpaintPipeline` | ✅ verified | `videox_fun/pipeline/__init__.py` |
| Component loading via `from_pretrained(subfolder=...)` | ✅ verified | `inference/cogvideox_fun/predict_v2v.py` |
| Pipeline call kwargs (`num_frames`, `video`, `mask_video`, `use_trimask`, `zero_out_mask_region`, `skip_unet`, `use_vae_mask`, `stack_mask`, `strength`) | ✅ verified | `predict_v2v.py` |
| Output is `.videos` (NOT `.frames`) | ✅ verified | `predict_v2v.py` |
| Mask tensor shape `(1,1,T,H,W)` float32, inverted: 1.0=remove, 0.0=keep | ✅ verified | `videox_fun/utils/utils.py::get_video_mask_input` |
| Video tensor shape `(1,3,T,H,W)` float32 in `[0,1]` (not `[-1,1]`) | ✅ verified | same |
| fp8 via `videox_fun.utils.fp8_optimization` (NOT bitsandbytes) | ✅ verified | `videox_fun/utils/fp8_optimization.py` |
| Checkpoint state_dict unwrap (`sd["state_dict"]` if present) | ✅ verified | `predict_v2v.py` |
| `enable_sequential_cpu_offload` works on this custom pipeline | ⚠️ likely (it's a diffusers `DiffusionPipeline` subclass, but not confirmed on hardware) | — |
| OOM detection regex (`"out of memory" in str(e).lower()`) | ⚠️ standard for torch CUDA OOM but not stress-tested | — |
| VOID-specific kwargs default values match what we hardcode | ⚠️ taken from `predict_v2v.py` defaults, not from `config/quadmask_cogvideox.py` (which uses `ml_collections`) | — |

## Install

1. Copy this folder to `~/.nuke/Seedance_nuke/` (or anywhere on `NUKE_PATH`).
2. Add to `~/.nuke/init.py` (or use the bundled [init.py](init.py)):
   ```python
   import nuke, os
   nuke.pluginAddPath(os.path.expanduser("~/.nuke/Seedance_nuke"))
   ```
3. Install deps into Nuke 15.0v2's interpreter:
   ```powershell
   & "C:\Program Files\Nuke15.0v2\python.exe" -m pip install --user -r requirements.txt
   ```
   That's just `requests`.
4. Launch Nuke → menu **Decavfx → SeedanceVoid**.

## Setup per backend

### Animate (ComfyUI)

1. Start Comfy locally: `python main.py` (default port 8188).
2. Build the Seedance graph in Comfy (the one in your screenshot), confirm it runs there.
3. Right-click canvas → **Save (API Format)** → save the `.json`.
4. In the gizmo's **Animate** tab, point `Workflow JSON` at that file.
5. Wire `first`/`last`, fill `Prompt`, hit **Generate animation**.

The gizmo uploads the rendered keyframes via `POST /upload/image`, patches the workflow, submits to `POST /prompt`, polls `GET /history/<id>`, downloads via `GET /view`.

### Inpaint (VOID) — install once (used by both backends)

```powershell
# 1. clone the Netflix repo (provides videox_fun for Native + predict_v2v.py for Subprocess)
.\scripts\install_void_daemon.ps1 `
    -VenvPath C:\AI\void-venv `
    -VoidRepo C:\AI\void-model `
    -CloneRepo

# 2. download model weights (~25 GB, one-time)
$py = "C:\AI\void-venv\Scripts\python.exe"
& $py -m huggingface_hub.commands.huggingface_cli download `
    alibaba-pai/CogVideoX-Fun-V1.5-5b-InP `
    --local-dir C:\AI\CogVideoX-Fun-V1.5-5b-InP
& $py -m huggingface_hub.commands.huggingface_cli download `
    netflix/void-model `
    --local-dir C:\AI\void-model-weights

# 3. smoke-test that imports work (catches most config errors before Nuke)
$env:PYTHONPATH = "C:\AI\void-model;$pwd"
& $py -c "import videox_fun, void_lite; print('ok')"
```

In the gizmo's **Inpaint** tab fill the shared paths:
- `VOID source repo`        → `C:\AI\void-model`
- `CogVideoX-Fun dir`       → `C:\AI\CogVideoX-Fun-V1.5-5b-InP`
- `void_pass1 .safetensors` → `C:\AI\void-model-weights\void_pass1.safetensors`

Then choose backend:

**Native (low-mem)** — recommended for 12-24GB cards:
- `Backend`             → `Native (low-mem)`
- `Auto-degrade on OOM` → on
- `Daemon python.exe`   → `C:\AI\void-venv\Scripts\python.exe`
- `void_lite location`  → this folder (the one containing `void_lite/`)

Wire `first` + `mask`, **Generate inpaint**. First run loads the model (~30-90s on NVMe), subsequent runs reuse it. The daemon stays alive across Nuke sessions — kill via Task Manager when done, or hit **Unload model (Native)** to free VRAM while keeping the daemon up.

How it works: the runner renders `first` and `mask` to PNG sequences, ships paths to the daemon via TCP (`localhost:11500`), the daemon runs chunked diffusion with VAE tiling + CPU offload + (optionally) fp8, writes a PNG sequence which is then encoded to mp4 for the gizmo's internal Read.

**Subprocess (full)** — for workstations with 40GB+ VRAM:
- `Backend`         → `Subprocess (full)`
- `VOID python.exe` → `C:\AI\void-venv\Scripts\python.exe` (same venv is fine)

Renders source + mask to MOV, builds a naive quadmask via ffmpeg, lays out the data folder VOID expects, and invokes `predict_v2v.py` with `--config.*` overrides.

### Auto-prompt (Ollama)

One-time install:
```powershell
# install Ollama: https://ollama.com/download
ollama pull qwen2.5vl:7b
```

Default settings in the tab point at `http://127.0.0.1:11434` with model `qwen2.5vl:7b`. Alternatives: `llava:13b`, `gemma3:12b`, `minicpm-v`. Two buttons copy the generated prompt to the Animate tab.

## Standalone debugging (without Nuke)

```powershell
# Ollama
python seedance_void_core.py ollama --first first.png --last last.png

# Comfy
python seedance_void_core.py comfy `
       --workflow workflow_seedance_example.json `
       --first first.png --last last.png `
       --prompt "slow dolly-in on the bottle" --out .\out

# VOID
python seedance_void_core.py void `
       --video clip.mp4 --mask binary_mask.mp4 `
       --void-repo C:\AI\void-model `
       --void-python C:\AI\void-model\.venv\Scripts\python.exe `
       --cogvideox C:\AI\void-model\CogVideoX-Fun-V1.5-5b-InP `
       --ckpt C:\AI\void-model\void_pass1.safetensors `
       --out .\out
```

## Files

- [SeedanceVoid.gizmo](SeedanceVoid.gizmo) — the node
- [SeedanceVoid_runner.py](SeedanceVoid_runner.py) — UI glue, QThread workers, ffmpeg orchestration
- [seedance_void_core.py](seedance_void_core.py) — Ollama / Comfy / VOID backends (Nuke-free)
- [workflow_seedance_example.json](workflow_seedance_example.json) — placeholder Comfy API workflow
- [menu.py](menu.py), [init.py](init.py) — Nuke registration
- [requirements.txt](requirements.txt) — just `requests`
