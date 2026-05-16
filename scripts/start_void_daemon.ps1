# start_void_daemon.ps1
#
# Convenience launcher. Nuke auto-launches the daemon when needed, so you
# usually don't need this — but handy when debugging.
#
# Usage:
#   .\scripts\start_void_daemon.ps1  -DaemonPython C:\AI\void-venv\Scripts\python.exe
#
# The repo (this Seedance_nuke folder) is autodetected as the script's parent.

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)] [string] $DaemonPython,
    [string] $Host = "127.0.0.1",
    [int]    $Port = 11500
)

$ErrorActionPreference = "Stop"
if (-not (Test-Path $DaemonPython)) { throw "python not found: $DaemonPython" }

$repo = Split-Path -Parent $PSScriptRoot
Write-Host "starting daemon"
Write-Host "  python : $DaemonPython"
Write-Host "  repo   : $repo"
Write-Host "  bind   : ${Host}:$Port"
Write-Host ""

$env:PYTHONPATH = "$repo;$($env:PYTHONPATH)"
& $DaemonPython -m void_lite.daemon --host $Host --port $Port
