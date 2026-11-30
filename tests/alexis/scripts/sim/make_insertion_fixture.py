"""Mesh of the insertion fixture (block with a blind, chamfered hole) for the peg-in-hole gesture. Run with .venv-app
(CadQuery):

    .\\.venv-app\\Scripts\\python.exe scripts\\sim\\make_insertion_fixture.py --hole_d 14 --out assets/props/insertion_block_h14.stl

All sizes in mm (STL in mm, origin at the centre of the block's bottom face, hole axis = +Z through the centre).
Defaults (SO-101 scale, 2026-11-26): block 50 x 50 x 25, hole d 14 (peg d 12: 1 mm radial clearance), depth 20,
45 deg chamfer 2 mm at the entry.
"""
import argparse

import cadquery as cq

ap = argparse.ArgumentParser()
ap.add_argument("--size", type=float, nargs=3, default=[50.0, 50.0, 25.0])
ap.add_argument("--hole_d", type=float, default=14.0)
ap.add_argument("--depth", type=float, default=20.0)
ap.add_argument("--chamfer", type=float, default=2.0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

sx, sy, sz = a.size
block = cq.Workplane("XY").box(sx, sy, sz, centered=(True, True, False))
block = block.faces(">Z").workplane().hole(a.hole_d, a.depth)
if a.chamfer > 0:
    block = block.faces(">Z").edges("%CIRCLE").chamfer(a.chamfer)
cq.exporters.export(block, a.out, tolerance=0.02, angularTolerance=0.05)
print(f"{a.out}: block {sx}x{sy}x{sz} mm, hole d{a.hole_d} depth {a.depth}, chamfer {a.chamfer}")
