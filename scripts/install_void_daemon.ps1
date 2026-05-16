# install_void_daemon.ps1
#
# One-time setup for the void_lite Native backend.
#
# Creates a dedicated venv and installs Netflix's exact requirements.txt
# (torch 2.7.1 + diffusers 0.33.1 + transformers 4.57.1 etc.). VOID's own
# fp8 helpers are bundled in videox_fun/utils/fp8_optimization.py — no need
# for bitsandbytes, no need for the upstream aigc-apps/CogVideoX-Fun.
#
# Usage (from this Seedance_nuke folder):
#   .\scripts\install_void_daemon.ps1 -VenvPath C:\AI\void-venv  -VoidRepo C:\AI\void-model
#
# After this script:
#   1. Download the model weights (printed at the end).
#   2. In Nuke's Inpaint tab fill:
#        VOID source repo   = <VoidRepo>
#        Daemon python.exe  = <VenvPath>\Scripts\python.exe
#        void_lite location = <this Seedance_nuke folder>
#        CogVideoX-Fun dir  = wherever you downloaded CogVideoX-Fun-V1.5-5b-InP
#        void_pass1 ckpt    = wherever you downloaded netflix/void-model

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)] [string] $VenvPath,
    [Parameter(Mandatory = $true)] [string] $VoidRepo,
    [string] $TorchIndex = "https://download.pytorch.org/whl/cu121",
    [switch] $CloneRepo
)

$ErrorActionPreference = "Stop"

# --- 1. clone Netflix/void-model if requested ---
if ($CloneRepo) {
    if (Test-Path $VoidRepo) {
        Write-Host "VoidRepo already exists at $VoidRepo — skipping clone"
    } else {
        Write-Host "cloning Netflix/void-model into $VoidRepo"
        git clone https://github.com/Netflix/void-model.git $VoidRepo
    }
}
if (-not (Test-Path (Join-Path $VoidRepo "videox_fun"))) {
    throw "VoidRepo at $VoidRepo does not contain 'videox_fun'. Pass -CloneRepo or point to a valid clone."
}
$reqFile = Join-Path $VoidRepo "requirements.txt"
if (-not (Test-Path $reqFile)) {
    throw "requirements.txt not found at $reqFile"
}

# --- 2. create venv ---
if (Test-Path $VenvPath) {
    Write-Host "venv already exists at $VenvPath — pip install will run on top"
} else {
    Write-Host "creating venv at $VenvPath"
    python -m venv $VenvPath
}
$py = Join-Path $VenvPath "Scripts\python.exe"
if (-not (Test-Path $py)) { throw "python.exe not found at $py" }

# --- 3. install torch (CUDA 12.1) ---
# Netflix's requirements pin torch==2.7.1 / torchvision==0.22.1 — install them
# from the CUDA index to actually get GPU wheels.
Write-Host "upgrading pip + wheel"
& $py -m pip install --upgrade pip wheel setuptools

Write-Host "installing torch 2.7.1 + torchvision 0.22.1 (CUDA 12.1)"
& $py -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio --index-url $TorchIndex

# --- 4. install VOID's full requirements ---
Write-Host "installing VOID requirements.txt"
& $py -m pip install -r $reqFile

# --- 5. install Pillow (for void_lite/pipeline.py PNG I/O) ---
# Already in Netflix's requirements but pin explicitly in case.
& $py -m pip install "Pillow>=10" "numpy>=1.26"

# --- 6. done ---
Write-Host ""
Write-Host "================================================================"
Write-Host "DONE"
Write-Host "  daemon python : $py"
Write-Host "  void repo     : $VoidRepo"
Write-Host "================================================================"
Write-Host ""
Write-Host "Next: download the model weights (~25 GB, one-time):"
Write-Host ""
Write-Host "  & '$py' -m huggingface_hub.commands.huggingface_cli download \"
Write-Host "      alibaba-pai/CogVideoX-Fun-V1.5-5b-InP \"
Write-Host "      --local-dir C:\AI\CogVideoX-Fun-V1.5-5b-InP"
Write-Host ""
Write-Host "  & '$py' -m huggingface_hub.commands.huggingface_cli download \"
Write-Host "      netflix/void-model \"
Write-Host "      --local-dir C:\AI\void-model-weights"
Write-Host ""
Write-Host "Then verify the daemon imports its deps without errors:"
Write-Host "  `$env:PYTHONPATH = '$VoidRepo;$PWD'"
Write-Host "  & '$py' -c \"import videox_fun, void_lite; print('ok')\""
Write-Host ""
Write-Host "Then launch it (Nuke will also auto-launch on first Generate):"
Write-Host "  .\scripts\start_void_daemon.ps1 -DaemonPython '$py'"
