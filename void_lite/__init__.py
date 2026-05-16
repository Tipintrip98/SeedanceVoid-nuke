"""
void_lite — memory-efficient local VOID inference.

This package runs INSIDE the helper daemon's venv (torch + CUDA + diffusers +
CogVideoX-Fun). It is NOT imported from Nuke. Nuke talks to the daemon via
TCP socket (see ../void_client.py and daemon.py).
"""

__version__ = "0.1.0"
