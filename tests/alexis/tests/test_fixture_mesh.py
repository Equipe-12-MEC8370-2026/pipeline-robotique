"""Procedural drilled-block mesh (sim.fixture_mesh): geometry and outward normals."""
import math

import numpy as np
import pytest

from cta_learn.sim.fixture_mesh import block_with_hole, face_normals

SIZE, D, DEPTH, CH = (0.05, 0.05, 0.025), 0.014, 0.02, 0.002


@pytest.mark.parametrize("hole_xy", [(0.0, 0.0), (0.008, -0.005)])
def test_geometry_and_normals(hole_xy):
    v, f = block_with_hole(SIZE, hole_xy, D, DEPTH, CH)
    assert np.allclose(v.min(0), [-0.025, -0.025, -0.0125]) and np.allclose(v.max(0), [0.025, 0.025, 0.0125])
    nrm = face_normals(v, f)
    centroid = v[f].mean(1)
    cx, cy = hole_xy
    rho = np.hypot(centroid[:, 0] - cx, centroid[:, 1] - cy)
    top = np.isclose(centroid[:, 2], 0.0125) & (rho > D / 2 + CH - 1e-6)
    side = (np.isclose(np.abs(centroid[:, 0]), 0.025)) | (np.isclose(np.abs(centroid[:, 1]), 0.025))
    wall = (rho < D / 2 + 1e-6) & (centroid[:, 2] < 0.0125 - CH) & (centroid[:, 2] > 0.0125 - DEPTH + 1e-6)
    bottom_hole = np.isclose(centroid[:, 2], 0.0125 - DEPTH)
    assert top.sum() > 64 and wall.sum() > 64 and bottom_hole.sum() > 60
    assert np.all(nrm[top, 2] > 0.99)                                   # top face up
    assert np.all(nrm[bottom_hole, 2] > 0.99)                           # hole bottom faces up (into the hole)
    radial = np.stack([centroid[wall, 0] - cx, centroid[wall, 1] - cy], 1) / rho[wall, None]
    assert np.all((nrm[wall, :2] * radial).sum(1) < -0.99)              # hole wall faces the axis
    out = np.sign(centroid[side, :2]) * (np.abs(centroid[side, :2]) > 0.0249)
    assert np.all((nrm[side, :2] * out).sum(1) > 0.99)                  # sides outward
    assert np.isclose(nrm[np.isclose(centroid[:, 2], -0.0125)], [0, 0, -1]).all()  # bottom down


def test_top_face_area_is_square_minus_rim():
    v, f = block_with_hole(SIZE, (0.0, 0.0), D, DEPTH, CH, segments=256)
    a, b, c = (v[f[:, k]] for k in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    centroid = v[f].mean(1)
    top = np.isclose(centroid[:, 2], 0.0125) & np.isclose(face_normals(v, f)[:, 2], 1.0)
    assert area[top].sum() == pytest.approx(0.05 * 0.05 - math.pi * (D / 2 + CH) ** 2, rel=2e-3)


@pytest.mark.parametrize("kw", [{"depth": 0.03}, {"hole_xy": (0.02, 0.0)}, {"chamfer": 0.025}])
def test_invalid_holes(kw):
    args = {"size": SIZE, "hole_xy": (0.0, 0.0), "diameter": D, "depth": DEPTH, "chamfer": CH, **kw}
    with pytest.raises(ValueError):
        block_with_hole(**args)
