"""Vertical-insertion envelope of the robot (pure python): how high can the TCP go with the gripper still vertical and
precise, as a function of where it is (bearing from the base, horizontal distance r)?

Measured in Isaac by scripts/sim/measure_insertion_envelope.py (the expert's IK and weights) into
configs/embodiments/<robot>_insertion_envelope.json. A grid point is feasible when its TCP position error and gripper
tilt stay under the file's ``feasible_if`` limits. ``zmax(bearing, r)`` = highest height below which every measured
height is feasible at that grid point; between grid points the smallest value of the surrounding points is used
(conservative); outside the grid: 0 (not reachable).

Horizontal envelope (turn-over gesture, 2026-11-26): configs/embodiments/<robot>_horizontal_envelope.json, measured
by the same script with --horizontal (gripper pitched to point forward along the bearing). There the LOW heights fail
(elbow at its limit), so ``zmin(bearing, r)`` = lowest height above which every measured height is feasible
(conservative between grid points; outside the grid: inf, not reachable).
"""
from __future__ import annotations

import bisect
import json
from functools import lru_cache
from pathlib import Path

from cta_learn import CONFIGS_DIR


@lru_cache(maxsize=8)
def load(robot: str = "so101", kind: str = "insertion") -> dict:
    path = Path(CONFIGS_DIR) / "embodiments" / f"{robot}_{kind}_envelope.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    lim = data["feasible_if"]
    table: dict[tuple[float, float], list[tuple[float, bool]]] = {}
    for p in data["points"]:
        ok = p["pos_err_mm"] <= lim["pos_err_mm_max"] and p["tilt_deg"] <= lim["tilt_deg_max"]
        table.setdefault((p["bearing_deg"], p["r"]), []).append((p["z"], ok))
    zmax, zmin = {}, {}
    for key, rows in table.items():
        best = 0.0
        for z, ok in sorted(rows):
            if not ok:
                break
            best = z
        zmax[key] = best
        low = float("inf")
        for z, ok in sorted(rows, reverse=True):
            if not ok:
                break
            low = z
        zmin[key] = low
    bearings = sorted({k[0] for k in zmax})
    radii = sorted({k[1] for k in zmax})
    return {"zmax": zmax, "zmin": zmin, "bearings": bearings, "radii": radii, "file": str(path), "limits": lim}


def _bracket(values: list[float], v: float) -> list[float] | None:
    if v < values[0] - 1e-9 or v > values[-1] + 1e-9:
        return None
    i = bisect.bisect_left(values, v - 1e-9)
    if abs(values[i] - v) < 1e-9:
        return [values[i]]
    return [values[i - 1], values[i]]


def zmax(bearing_deg: float, r: float, robot: str = "so101") -> float:
    env = load(robot)
    bs, rs = _bracket(env["bearings"], bearing_deg), _bracket(env["radii"], r)
    if bs is None or rs is None:
        return 0.0
    return min(env["zmax"][(b, rr)] for b in bs for rr in rs)


def zmin(bearing_deg: float, r: float, robot: str = "so101", kind: str = "horizontal") -> float:
    """Lowest TCP height from which the gripper can be held as measured in ``kind`` (inf: not reachable there)."""
    env = load(robot, kind)
    bs, rs = _bracket(env["bearings"], bearing_deg), _bracket(env["radii"], r)
    if bs is None or rs is None:
        return float("inf")
    return max(env["zmin"][(b, rr)] for b in bs for rr in rs)
