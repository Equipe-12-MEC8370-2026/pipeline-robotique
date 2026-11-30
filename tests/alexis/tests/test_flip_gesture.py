"""flip_up gesture (turn a lying bar upright): plan, horizontal envelope, expert on a simplified model (no Isaac).

Model: the bar is rigid in the fingers until the pitch; then its tilt from lying follows the gripper's actual pitch,
which lags the command (rate limited), plus a fixed pivot in the fingers once the gripper is well pitched (Isaac
2026-11-26: the bar overshot upright by up to 30 deg while lowered). It hangs below the TCP, a little inside it.
"""
import copy
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from cta_learn.core.taskspec import TaskSpec
from cta_learn.datagen.gestures import GestureMissing, flip_up, plan_task
from cta_learn.datagen.stack_expert import StackExpert, StackParams
from cta_learn.retarget import envelope
from cta_learn.retarget.layout import robot_layout

CFG = Path(__file__).resolve().parents[1] / "configs"


SIZES = [(0.06, 0.025), (0.08, 0.02), (0.045, 0.025), (0.10, 0.03)]


def _layout(length=0.06, width=0.025):
    spec = TaskSpec.load(CFG / "taskspecs" / "retourner_barre.json")
    adapt = yaml.safe_load((CFG / "tasks" / "so101_adapt_retourner_barre.yaml").read_text(encoding="utf-8"))
    adapt["objects"]["barre"]["size_m"] = [length, width, width]
    return robot_layout(spec, adapt)


@pytest.mark.parametrize("length,width", SIZES)
def test_plan(length, width):
    lay = _layout(length, width)
    assert lay["objects"]["barre"]["start_posture"] == "lying"     # the explicit start posture is kept
    (p,) = plan_task(lay)
    assert p.flip and p.bar_length == pytest.approx(length) and p.target_xy == pytest.approx((0.30, 0.0))
    assert p.flip_height == pytest.approx(length - p.grasp_from_end + 0.03)


def test_section_too_wide():   # the limits come from the geometry (gripper opening), not from one demo bar
    with pytest.raises(GestureMissing, match="too wide"):
        plan_task(_layout(0.10, 0.04))


def test_horizontal_envelope():
    assert envelope.zmin(0.0, 0.30) == pytest.approx(0.03)
    assert envelope.zmin(0.0, 0.27) > 0.06                           # too close: only high up
    assert math.isinf(envelope.zmin(0.0, 0.20)) and math.isinf(envelope.zmin(0.0, 0.40))   # outside the grid


def test_zone_too_close_is_refused():
    lay = copy.deepcopy(_layout())
    lay["goals"]["barre"]["xyyaw"] = [0.21, 0.10, 0.0]              # the default place zone
    with pytest.raises(GestureMissing, match="horizontal"):
        flip_up(lay, "barre")
    lay["goals"]["barre"]["xyyaw"] = [0.27, 0.0, 0.0]
    with pytest.raises(GestureMissing, match="or more from the base"):
        flip_up(lay, "barre")


def test_not_a_bar():
    lay = copy.deepcopy(_layout())
    lay["objects"]["barre"]["size_m"] = [0.03, 0.025, 0.025]
    with pytest.raises(GestureMissing, match="not a bar"):
        flip_up(lay, "barre")


@pytest.mark.parametrize("length,width,pivot_deg", [(0.06, 0.025, 0.0), (0.06, 0.025, 20.0), (0.06, 0.025, 30.0),
                                                     (0.08, 0.02, 20.0), (0.045, 0.025, 20.0), (0.10, 0.03, 20.0)])
def test_ideal_flip(length, width, pivot_deg):
    lay = _layout(length, width)
    (p,) = plan_task(lay)
    prm = StackParams()
    dt = 1 / 30
    goal = np.array(lay["goals"]["barre"]["xyyaw"][:2])
    radial = np.array([*goal / np.linalg.norm(goal), 0.0])
    bar = np.array([0.22, -0.07, width / 2])
    tcp = np.array([0.195, 0.021, 0.071])
    expert = StackExpert([p])
    expert.reset(tcp, {"barre": (bar, 0.0)}, prm, arm_q=np.zeros(5))
    held, phi, theta, released, tilt_at_release = None, 0.0, 0.0, False, None
    phases = []
    for _ in range(4000):
        up = np.array([-radial[0] * math.sin(theta), -radial[1] * math.sin(theta), math.cos(theta)])
        cmd = expert.step(tcp, {"barre": (bar.copy(), 0.0, up)}, dt)
        if not phases or phases[-1] != cmd.phase:
            phases.append(cmd.phase)
        if cmd.joint_goal is not None:
            continue
        tcp = cmd.tcp_goal.copy()
        if cmd.phase == "close" and held is None:
            held = bar - tcp
        if cmd.phase == "release" and not released:
            released, tilt_at_release = True, math.degrees(abs(theta - math.pi / 2))
        if held is not None and not released:
            want = 0.0 if cmd.approach is None else math.acos(max(-1.0, min(1.0, -float(cmd.approach[2]))))
            phi += max(-0.6 * dt, min(0.6 * dt, want - phi))                # the arm lags the commanded pitch
            theta = phi + (math.radians(pivot_deg) if phi > 1.0 else 0.0)    # + pivot in the fingers
            if theta < 1e-6:
                bar = tcp + held
            else:   # hangs below the TCP, ~8 mm inside it
                bar = tcp - radial * 0.008 - np.array([0, 0, (length / 2 - p.grasp_from_end) * math.sin(theta)])
        if expert.done or expert.failed:
            break
    assert expert.done and not expert.failed, expert.failure_reason
    assert phases[phases.index("flip_carry"):] == ["flip_carry", "pitch", "flip_lower", "release", "flip_back",
                                                   "retreat"], phases
    assert tilt_at_release < 15.0, tilt_at_release                       # upright within the goal's tolerance
    assert math.hypot(*(bar[:2] - goal)) < 0.02
