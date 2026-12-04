"""Triangle mesh of a box with ONE vertical blind hole in its top face (pure numpy, no Isaac), for the fixtures of
insertion tasks (TaskSpec 0.3 ``holes``). Built from the TaskSpec numbers, so any drilled part needs no CAD file.

Frame: origin at the box centre, x along ``size[0]``, y along ``size[1]``, z up; the hole axis is vertical at
``hole_xy`` (box frame), radius r = diameter / 2, ``depth`` below the top face, 45 deg entry ``chamfer`` (radial size).
Faces are wound counter-clockwise seen from outside the solid (outward normals). The top face is meshed as a ring
of quads between the chamfer rim and the square outline (the 4 corners are sampled, so the outline is exact);
side faces are separate rectangles (T-junctions along the top edges: fine for a static/kinematic collider and for
rendering, the mesh is not meant to be watertight).
"""
from __future__ import annotations

import math

import numpy as np


def _ray_to_box(cx: float, cy: float, ang: float, hx: float, hy: float) -> tuple[float, float]:
    """Point where the ray from (cx, cy) at angle ``ang`` leaves the rectangle |x| <= hx, |y| <= hy."""
    dx, dy = math.cos(ang), math.sin(ang)
    ts = []
    if abs(dx) > 1e-12:
        ts += [(hx - cx) / dx, (-hx - cx) / dx]
    if abs(dy) > 1e-12:
        ts += [(hy - cy) / dy, (-hy - cy) / dy]
    t = min(v for v in ts if v > 0)
    return cx + t * dx, cy + t * dy


def block_with_hole(size, hole_xy, diameter: float, depth: float, chamfer: float = 0.0, segments: int = 64):
    """(vertices (V, 3) float64, faces (F, 3) int64) of the drilled box (metres)."""
    sx, sy, sz = (float(v) for v in size)
    hx, hy, top, bot = sx / 2, sy / 2, sz / 2, -sz / 2
    cx, cy = (float(v) for v in hole_xy)
    r = diameter / 2
    rim = r + chamfer
    if depth >= sz:
        raise ValueError("blind hole: depth must be < the box height")
    if not (abs(cx) + rim < hx and abs(cy) + rim < hy):
        raise ValueError("the hole (with its chamfer) must lie inside the top face")
    if chamfer >= depth:
        raise ValueError("chamfer must be < depth")
    corners = [math.atan2(sy_ * hy - cy, sx_ * hx - cx) for sx_, sy_ in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    angs = sorted({round(a % (2 * math.pi), 12) for a in
                   [2 * math.pi * k / segments for k in range(segments)] + [c % (2 * math.pi) for c in corners]})
    n = len(angs)
    V: list[tuple[float, float, float]] = []
    F: list[tuple[int, int, int]] = []

    def ring(radius, z):
        start = len(V)
        V.extend((cx + radius * math.cos(a), cy + radius * math.sin(a), z) for a in angs)
        return start

    def quad(a, b, c, d):          # a-b-c-d counter-clockwise seen from outside
        F.append((a, b, c))
        F.append((a, c, d))

    # top face: outline (ray to the box) <-> chamfer rim, normal +z
    outer = len(V)
    V.extend((*_ray_to_box(cx, cy, a, hx, hy), top) for a in angs)
    rim_top = ring(rim, top)
    for i in range(n):
        j = (i + 1) % n
        quad(rim_top + i, outer + i, outer + j, rim_top + j)
    # chamfer cone (rim -> r), then the hole wall (r) down to the bottom: normals toward the hole axis
    ch_bot = ring(r, top - chamfer)
    wall_bot = ring(r, top - depth)
    for upper, lower in ((rim_top, ch_bot), (ch_bot, wall_bot)):
        for i in range(n):
            j = (i + 1) % n
            quad(upper + i, upper + j, lower + j, lower + i)
    # hole bottom (fan), normal +z
    centre = len(V)
    V.append((cx, cy, top - depth))
    for i in range(n):
        F.append((centre, wall_bot + i, wall_bot + (i + 1) % n))
    # 4 sides and the bottom (box corners)
    c = len(V)
    V.extend([(-hx, -hy, bot), (hx, -hy, bot), (hx, hy, bot), (-hx, hy, bot),
              (-hx, -hy, top), (hx, -hy, top), (hx, hy, top), (-hx, hy, top)])
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        quad(c + a, c + b, c + 4 + b, c + 4 + a)
    quad(c + 0, c + 3, c + 2, c + 1)
    return np.asarray(V, dtype=np.float64), np.asarray(F, dtype=np.int64)


def face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    nrm = np.cross(b - a, c - a)
    return nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-15)


def _box(x0, x1, y0, y1, z0, z1, start: int):
    """Closed box (outward normals): vertices and faces offset by ``start``."""
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    q = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    f = []
    for a, b, c, d in q:
        f += [(start + a, start + b, start + c), (start + a, start + c, start + d)]
    return v, f


def block_with_pocket(size, pocket_xy, pocket_size, depth: float):
    """(vertices, faces) of a box with ONE open-top rectangular pocket (a bin), built from closed boxes: the floor slab
    and up to 4 wall slabs around the pocket. Same frame as block_with_hole (origin at the box centre)."""
    sx, sy, sz = (float(v) for v in size)
    hx, hy, top, bot = sx / 2, sy / 2, sz / 2, -sz / 2
    px, py = (float(v) for v in pocket_xy)
    lx, ly = (float(v) for v in pocket_size)
    x0, x1, y0, y1 = px - lx / 2, px + lx / 2, py - ly / 2, py + ly / 2
    if depth >= sz:
        raise ValueError("the pocket must leave a floor: depth < box height")
    if not (-hx <= x0 and x1 <= hx and -hy <= y0 and y1 <= hy):
        raise ValueError("the pocket must lie inside the top face")
    floor = top - depth
    slabs = [(-hx, hx, -hy, hy, bot, floor)]
    for xa, xb, ya, yb in ((-hx, x0, -hy, hy), (x1, hx, -hy, hy), (x0, x1, -hy, y0), (x0, x1, y1, hy)):
        if xb - xa > 1e-9 and yb - ya > 1e-9:
            slabs.append((xa, xb, ya, yb, floor, top))
    V, F = [], []
    for s_ in slabs:
        v, f = _box(*s_, len(V))
        V += v
        F += f
    return np.asarray(V, dtype=np.float64), np.asarray(F, dtype=np.int64)
