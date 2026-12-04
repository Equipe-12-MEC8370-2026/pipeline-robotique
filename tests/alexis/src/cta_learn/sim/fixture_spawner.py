"""Isaac Lab spawner of a drilled fixture (box + one blind hole) built from TaskSpec numbers (sim.fixture_mesh).

Collision: the exact triangle mesh (USD approximation "none"), so the concave hole is kept; PhysX allows triangle
meshes on static and KINEMATIC bodies only, which is what a clamped fixture is (it is still moved by the reset
events, between episodes). Same spawning path as Isaac Lab's own mesh spawners (installed files untouched).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import MISSING

import trimesh
from isaaclab.sim.spawners.meshes.meshes import _spawn_mesh_geom_from_mesh
from isaaclab.sim.spawners.meshes.meshes_cfg import MeshCfg
from isaaclab.sim.utils import clone, get_current_stage
from isaaclab.utils import configclass
from pxr import UsdPhysics

from cta_learn.sim.fixture_mesh import block_with_hole, block_with_pocket


@clone
def spawn_drilled_block(prim_path: str, cfg: "DrilledBlockCfg", translation=None, orientation=None, **kwargs):
    v, f = block_with_hole(cfg.size, cfg.hole_xy, cfg.hole_diameter, cfg.hole_depth, cfg.hole_chamfer, cfg.segments)
    stage = get_current_stage()
    _spawn_mesh_geom_from_mesh(prim_path, cfg, trimesh.Trimesh(v, f, process=False), translation, orientation, None,
                               stage=stage)
    mesh_prim = stage.GetPrimAtPath(prim_path + "/geometry/mesh")
    UsdPhysics.MeshCollisionAPI.Apply(mesh_prim).GetApproximationAttr().Set("none")   # exact triangle mesh
    return stage.GetPrimAtPath(prim_path)


@configclass
class DrilledBlockCfg(MeshCfg):
    func: Callable = spawn_drilled_block
    size: tuple[float, float, float] = MISSING
    hole_xy: tuple[float, float] = (0.0, 0.0)
    hole_diameter: float = MISSING
    hole_depth: float = MISSING
    hole_chamfer: float = 0.0
    segments: int = 64


@clone
def spawn_bin(prim_path: str, cfg: "BinCfg", translation=None, orientation=None, **kwargs):
    v, f = block_with_pocket(cfg.size, cfg.pocket_xy, cfg.pocket_size, cfg.pocket_depth)
    stage = get_current_stage()
    _spawn_mesh_geom_from_mesh(prim_path, cfg, trimesh.Trimesh(v, f, process=False), translation, orientation, None,
                               stage=stage)
    mesh_prim = stage.GetPrimAtPath(prim_path + "/geometry/mesh")
    UsdPhysics.MeshCollisionAPI.Apply(mesh_prim).GetApproximationAttr().Set("none")   # exact (open pocket kept)
    return stage.GetPrimAtPath(prim_path)


@configclass
class BinCfg(MeshCfg):
    """A box with one open-top rectangular pocket (a bin), kinematic fixture."""

    func: Callable = spawn_bin
    size: tuple[float, float, float] = MISSING
    pocket_xy: tuple[float, float] = (0.0, 0.0)
    pocket_size: tuple[float, float] = MISSING
    pocket_depth: float = MISSING
