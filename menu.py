"""
menu.py — registers the SeedanceVoid gizmo.

Drop this folder on NUKE_PATH (or copy to ~/.nuke and add it via init.py:
    nuke.pluginAddPath('./Seedance_nuke')
).
"""

import nuke

m = nuke.menu("Nodes").addMenu("Decavfx", icon="")
m.addCommand("SeedanceVoid", "nuke.createNode('SeedanceVoid')",
             icon="SeedanceVoid.png")
