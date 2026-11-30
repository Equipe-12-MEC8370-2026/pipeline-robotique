"""Physics bench for the peg-in-hole gesture (no robot): can PhysX put a d 12 mm peg into a d 14 mm chamfered blind
hole (triangle-mesh fixture), and how far off-centre may it arrive? Run with isaacsim-env:

    $env:PYTHONPATH = "$PWD\\src"; & ..\\isaacsim-env\\Scripts\\python.exe scripts\\sim\\insertion_bench.py --headless

Each trial: the peg, upright, is placed with its bottom 3 mm above the block top, offset by r mm from the hole axis
(and optionally tilted), released, and simulated 2 s at the task rates (physics 60 Hz). Result per trial: final
height of the peg bottom (inserted = bottom within 2 mm of the hole bottom), lateral error, tilt, whether it rests.
"""
from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--stl", default="assets/props/insertion_block_h14.stl")
ap.add_argument("--peg_d", type=float, default=12.0)
ap.add_argument("--peg_len", type=float, default=60.0)
ap.add_argument("--depth", type=float, default=20.0)
ap.add_argument("--friction", type=float, default=0.5)
ap.add_argument("--dt", type=float, default=1 / 60)
ap.add_argument("--out", default="outputs/insertion/bench.json")
AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args()
app = AppLauncher(a).app

import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402
from isaaclab.assets import RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab_physx.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg  # noqa: E402
from pxr import PhysxSchema, UsdPhysics, UsdGeom, Vt  # noqa: E402

from cta_learn import REPO_ROOT  # noqa: E402

BLOCK_H = 0.025
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=a.dt, device="cuda:0"))
stage = sim.stage
sim_utils.spawn_ground_plane("/World/Ground", sim_utils.GroundPlaneCfg())
sim_utils.spawn_light("/World/Light", sim_utils.DomeLightCfg(intensity=1500.0))

# fixture: static triangle-mesh collider (concave hole kept exactly), mm -> m
m = trimesh.load(REPO_ROOT / a.stl)
m.apply_scale(0.001)
UsdGeom.Xform.Define(stage, "/World/Fixture")
mesh = UsdGeom.Mesh.Define(stage, "/World/Fixture/mesh")
mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(m.vertices.astype(np.float32)))
mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(m.faces)))
mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(m.faces.reshape(-1).astype(np.int32)))
prim = mesh.GetPrim()
UsdPhysics.CollisionAPI.Apply(prim)
UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
pc = PhysxSchema.PhysxCollisionAPI.Apply(prim)
pc.CreateContactOffsetAttr(0.001)
pc.CreateRestOffsetAttr(0.0)
mat_cfg = RigidBodyMaterialCfg(static_friction=a.friction, dynamic_friction=a.friction)
mat_cfg.func("/World/Fixture/material", mat_cfg)
sim_utils.bind_physics_material("/World/Fixture/mesh", "/World/Fixture/material")

r, L = a.peg_d / 2000, a.peg_len / 1000
peg = RigidObject(RigidObjectCfg(
    prim_path="/World/Peg",
    spawn=sim_utils.CylinderCfg(
        radius=r, height=L, axis="Z",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=16, solver_velocity_iteration_count=1,
                                                     max_depenetration_velocity=1.0),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.010),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0),
        physics_material=RigidBodyMaterialCfg(static_friction=a.friction, dynamic_friction=a.friction),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.8, 0.85)),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.2)),
))
sim.reset()
dev = sim.device
hole_bottom = BLOCK_H - a.depth / 1000
results = []
for tilt_deg in (0.0, 3.0, 6.0):
    for off_mm in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        t = math.radians(tilt_deg)
        # tilt about y (top leans away from the offset direction would be optimistic: lean toward +x like the offset)
        q = torch.tensor([[0.0, math.sin(t / 2), 0.0, math.cos(t / 2)]], device=dev)   # xyzw
        z = BLOCK_H + 0.003 + L / 2 * math.cos(t) + r * math.sin(t)
        pose = torch.tensor([[off_mm / 1000, 0.0, z]], device=dev)
        peg.write_root_pose_to_sim_index(root_pose=torch.cat([pose, q], 1), env_ids=torch.tensor([0], device=dev))
        peg.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=dev), env_ids=torch.tensor([0], device=dev))
        zs = []
        for k in range(int(2.0 / a.dt)):
            sim.step(render=False)
            peg.update(a.dt)
            if k % 6 == 0:
                zs.append(float(peg.data.root_pos_w.torch[0, 2]))
        p = peg.data.root_pos_w.torch[0].cpu().numpy()
        qq = peg.data.root_quat_w.torch[0].cpu().numpy()
        axis_z = 1 - 2 * (qq[0] ** 2 + qq[1] ** 2)
        tilt_end = math.degrees(math.acos(max(-1.0, min(1.0, axis_z))))
        bottom = p[2] - L / 2 * math.cos(math.radians(tilt_end))
        rec = {"tilt_deg": tilt_deg, "offset_mm": off_mm, "bottom_mm": round(float(1000 * bottom), 2),
               "lateral_mm": round(float(1000 * math.hypot(p[0], p[1])), 2), "tilt_end_deg": round(tilt_end, 1),
               "inserted": bool(bottom < hole_bottom + 0.002 and tilt_end < 10),
               "moving_end_mm_per_s": round(1000 * abs(zs[-1] - zs[-2]) / (6 * a.dt), 2)}
        results.append(rec)
        print(rec, flush=True)
out = REPO_ROOT / a.out
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"args": {k: v for k, v in vars(a).items() if isinstance(v, (int, float, str))},
                           "hole_bottom_mm": 1000 * hole_bottom, "results": results}, indent=1))
app.close()
