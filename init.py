"""
init.py — make sure Nuke can find the gizmo + the python modules in this folder.
"""
import os
import nuke

nuke.pluginAddPath(os.path.dirname(__file__))
