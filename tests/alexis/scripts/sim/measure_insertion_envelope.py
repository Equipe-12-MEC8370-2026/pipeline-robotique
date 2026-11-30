"""Where can the SO-101 hold its gripper VERTICAL and precise? (envelope of vertical insertion). Run with isaacsim-env:

    $env:PYTHONPATH = "$PWD\\src"; $env:CTA_LAYOUT = "configs/tasks/so101_insertion_goupille.yaml"
    & ..\\isaacsim-env\\Scripts\\python.exe scripts\\sim\\measure_insertion_envelope.py --headless

For a grid of TCP targets (bearing from the base, horizontal distance r, height z; env frame, table top z = 0) the
arm goes to the expert's ready pose, then the expert's IK (same weights as the insertion phases) drives the TCP to
the target, gripper pointing down, closing axis along the bearing, for --seconds. Measured at the end: TCP position
error and gripper tilt from the vertical. Parts are parked out of reach; cameras off (fast).
Output: configs/embodiments/so101_insertion_envelope.json (grid + measurements + the feasibility rule used by
cta_learn.retarget.layout).
"""
from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--bearings_deg", type=float, nargs="+", default=[-40.0, -20.0, 0.0, 20.0, 40.0])
ap.add_argument("--r", type=float, nargs="+", default=[0.12, 0.15, 0.18, 0.21, 0.24, 0.27, 0.30])
ap.add_argument("--z", type=float, nargs="+", default=[0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18])
ap.add_argument("--seconds", type=float, default=5.0)
ap.add_argument("--batch", type=int, default=40)
ap.add_argument("--out", default=None, help="default: configs/embodiments/so101_insertion_envelope.json "
                "(so101_horizontal_envelope.json with --horizontal)")
ap.add_argument("--horizontal", action="store_true",
                help="turn-over gesture: reach the target pointing down, then pitch the gripper to point forward "
                     "(radial, horizontal) as the expert does, and measure there (closing axis across the arm)")
AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args()
app = AppLauncher(a).app

import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import cta_learn.sim.tasks  # noqa: E402,F401
from cta_learn import REPO_ROOT  # noqa: E402
from cta_learn.datagen.pick_place_expert import READY_POSE_DEG  # noqa: E402
from cta_learn.datagen.stack_expert import TILT_WEIGHT_HIGH, StackParams  # noqa: E402
from cta_learn.sim.ik import TcpIK  # noqa: E402
from cta_learn.sim.tasks import pick_place as p0  # noqa: E402
from cta_learn.sim.tasks.taskspec_task import TASK_ID, TaskSpecEnvCfg, all_parts  # noqa: E402

DT = 1 / 30
if a.out is None:
    a.out = f"configs/embodiments/so101_{'horizontal' if a.horizontal else 'insertion'}_envelope.json"
PRM = StackParams()
grid = list(itertools.product(a.bearings_deg, a.r, a.z))
cfg = TaskSpecEnvCfg()
cfg.scene.num_envs = a.batch
cfg.scene.front = None
cfg.scene.wrist = None
cfg.observations.policy.front = None
cfg.observations.policy.wrist = None
cfg.events.front_camera = None
cfg.episode_length_s = 1000.0
cfg.terminations.success = None
for k in cfg.layout["order"]:
    setattr(cfg.terminations, f"{k}_dropped", None)
lay = cfg.layout
env = gym.make(TASK_ID, cfg=cfg).unwrapped
robot = env.scene["robot"]
n, dev, org = env.num_envs, env.device, env.scene.env_origins
tcp_off = (p0.FIXED_FINGER_INNER_X + 0.005 + lay["grasp_width_m"] / 2, 0.0, p0.FIXED_FINGER_TIP_Z + 0.010)
ik = TcpIK(robot, p0.ARM_JOINTS, tcp_off, dt=DT)
ready = torch.tensor([math.radians(v) for v in READY_POSE_DEG], device=dev)
results = []
for b0 in range(0, len(grid), n):
    chunk = grid[b0:b0 + n]
    env.reset()
    for k in all_parts(lay):   # parts out of the way (behind the robot)
        a_ = env.scene[k]
        pose = torch.zeros(n, 7, device=dev)
        pose[:, :3] = org + torch.tensor([-0.3, 0.0, 0.05 + 0.05 * all_parts(lay).index(k)], device=dev)
        pose[:, 6] = 1.0
        a_.write_root_pose_to_sim_index(root_pose=pose, env_ids=torch.arange(n, device=dev))
    grip = torch.zeros(n, 1, device=dev)
    for _ in range(60):
        env.step(torch.cat([ready.repeat(n, 1), grip], 1))
    ik.set_command(list(range(n)), robot.data.joint_pos.torch[:, ik.joint_ids].clone())
    goal = torch.zeros(n, 3, device=dev)
    yaw = torch.zeros(n, device=dev)
    for i in range(n):
        bd, r, z = chunk[i % len(chunk)]
        b = math.radians(bd)
        goal[i] = torch.tensor([r * math.cos(b), r * math.sin(b), z], device=dev) + org[i]
        yaw[i] = b + (math.pi / 2 if a.horizontal else 0.0)
    tilt_w = torch.full((n,), TILT_WEIGHT_HIGH, device=dev)
    for _ in range(int(a.seconds / DT)):
        q = ik.compute(goal, yaw, tilt_w)
        env.step(torch.cat([q, grip], 1))
    app_dir = None
    if a.horizontal:   # pitch from pointing down to pointing forward (radial), then hold
        radial = torch.zeros(n, 3, device=dev)
        for i in range(n):
            b = math.radians(chunk[i % len(chunk)][0])
            radial[i, 0], radial[i, 1] = math.cos(b), math.sin(b)
        down = torch.tensor([0.0, 0.0, -1.0], device=dev).repeat(n, 1)
        tilt_w = torch.full((n,), PRM.flip_tilt_weight, device=dev)
        steps = int(PRM.pitch_time / DT)
        for k in range(steps + int(a.seconds / DT)):
            s_ = min(1.0, k / steps)
            app_dir = down * math.cos(s_ * math.pi / 2) + radial * math.sin(s_ * math.pi / 2)
            q = ik.compute(goal, yaw, tilt_w, app_dir)
            env.step(torch.cat([q, grip], 1))
    ik.compute(goal, yaw, tilt_w, app_dir)   # refresh the diagnostics at the final state
    for i in range(len(chunk)):
        bd, r, z = chunk[i]
        results.append({"bearing_deg": bd, "r": r, "z": z, "pos_err_mm": round(float(ik.last_pos_err[i]) * 1000, 2),
                        "tilt_deg": round(math.degrees(float(ik.last_tilt[i])), 2)})
    print(f"[envelope] {b0 + len(chunk)}/{len(grid)}", flush=True)

out = REPO_ROOT / a.out
out.write_text(json.dumps({"robot": "so101", "approach": "horizontal (radial)" if a.horizontal else "down",
                           "ik_tilt_weight": PRM.flip_tilt_weight if a.horizontal else TILT_WEIGHT_HIGH, "seconds": a.seconds,
                           "frame": "robot env frame: base at the origin, workspace +x, table top z = 0 (m, deg)",
                           "tcp_offset": [round(v, 5) for v in tcp_off], "points": results}, indent=1))
for bd in a.bearings_deg:
    print(f"bearing {bd:+.0f} deg: rows r, cols z {a.z}")
    for r in a.r:
        row = [next(x for x in results if x["bearing_deg"] == bd and x["r"] == r and x["z"] == z) for z in a.z]
        print(f"  r {r:.2f}: " + "  ".join(f"{x['pos_err_mm']:5.1f}mm/{x['tilt_deg']:4.1f}d" for x in row))
env.close()
app.close()
