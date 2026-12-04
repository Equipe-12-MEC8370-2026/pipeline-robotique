"""lay_down gesture (lay a standing bar down: tip it over, then pick and place it lying): plans for several bar sizes,
refusals, expert on a simplified model (no Isaac).

Model: when the closed fingers (front = TCP + pusher_half along the push) pass the bar's back face, the bar tilts
about its front bottom edge; past its balance angle atan(w / h) it falls lying along the push (long axis = its local z, along d). Then a
plain pick-and-place: held rigidly from the close to the release.
"""
import copy
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from cta_learn.core.taskspec import TaskSpec
from cta_learn.datagen.gestures import GestureMissing, gesture_name, lay_down, plan_task
from cta_learn.datagen.stack_expert import StackExpert, StackParams
from cta_learn.retarget.layout import robot_layout

CFG = Path(__file__).resolve().parents[1] / "configs"
SIZES = [(0.06, 0.025), (0.08, 0.02), (0.045, 0.025), (0.10, 0.03)]


def _layout(length=0.06, width=0.025):
    spec = TaskSpec.load(CFG / "taskspecs" / "coucher_barre.json")
    adapt = yaml.safe_load((CFG / "tasks" / "so101_adapt_coucher_barre.yaml").read_text(encoding="utf-8"))
    adapt["objects"]["barre"]["size_m"] = [length, width, width]
    return robot_layout(spec, adapt)


@pytest.mark.parametrize("length,width", SIZES)
def test_plans_follow_the_geometry(length, width):
    lay = _layout(length, width)
    assert lay["objects"]["barre"]["start_posture"] == "upright" and gesture_name(lay, "barre") == "lay_down"
    tip, pick = plan_task(lay)
    assert tip.tip and tip.height == pytest.approx(length) and tip.part_size_xy == pytest.approx((width, width))
    assert tip.push_z == pytest.approx(0.6 * length + 0.010)                     # above the centre of mass
    assert pick.lying_from_z and pick.height == pytest.approx(width)           # picked lying
    assert pick.grip_yaw == pytest.approx(math.pi / 2)                          # across the long axis
    assert pick.target_xy == pytest.approx(tuple(lay["goals"]["barre"]["xyyaw"][:2]))


@pytest.mark.parametrize("length,width,msg", [(0.04, 0.03, "slide rather than tip"), (0.08, 0.04, "gripper")])
def test_refusals(length, width, msg):
    with pytest.raises(GestureMissing, match=msg):
        plan_task(_layout(length, width))


def test_wrong_postures():
    lay = copy.deepcopy(_layout())
    lay["goals"]["barre"]["posture"] = "upright"
    with pytest.raises(GestureMissing, match="lay_down"):
        lay_down(lay, "barre")


@pytest.mark.parametrize("length,width", SIZES)
def test_ideal_lay_down(length, width):
    lay = _layout(length, width)
    plans = plan_task(lay)
    tip_plan = plans[0]
    prm = StackParams()
    o = lay["objects"]["barre"]
    bar = np.array([*o["start_xyyaw"][:2], length / 2])
    up = np.array([0.0, 0.0, 1.0])
    tcp = np.array([0.195, 0.021, 0.071])
    expert = StackExpert(plans)
    expert.reset(tcp, {"barre": (bar, 0.0, up)}, prm, arm_q=np.zeros(5))
    held, fallen, tilt = None, False, 0.0
    for _ in range(6000):
        cmd = expert.step(tcp, {"barre": (bar.copy(), 0.0, up.copy())}, 1 / 30)
        if cmd.joint_goal is not None:
            continue
        tcp = cmd.tcp_goal.copy()
        if cmd.phase == "tip" and not fallen:
            d = bar[:2] / np.linalg.norm(bar[:2])
            front = float(tcp[:2] @ d) + prm.pusher_half
            back = float(bar[:2] @ d) - width / 2
            contact_h = tip_plan.push_z - 0.010
            if front > back:
                tilt = math.asin(min(1.0, (front - back) / contact_h))
                up = np.array([d[0] * math.sin(tilt), d[1] * math.sin(tilt), math.cos(tilt)])
            if tilt > math.atan(width / length):                             # past balance: falls along d
                pivot = bar[:2] + d * width / 2
                bar = np.array([*(pivot + d * (length / 2 - width / 2)), width / 2])
                up, fallen = np.array([d[0], d[1], 0.0]), True
        if expert.step_index == 1 and cmd.phase == "close" and held is None:
            held = bar - tcp
        if cmd.phase in ("release", "retreat") and expert.step_index == 1:
            held = None
        if held is not None:
            bar = tcp + held
        if expert.done or expert.failed:
            break
    assert expert.done and not expert.failed, expert.failure_reason
    assert fallen and abs(up[2]) < 1e-9
    assert math.hypot(*(bar[:2] - np.array(lay["goals"]["barre"]["xyyaw"][:2]))) < 0.01


def test_grasp_yaw_tie_keeps_the_wrist_roll():
    """A bar lying almost exactly along the arm: its two grasp yaws are ~90 deg from the bearing on either side
    (Isaac 2026-11-26: 77 vs -103 deg, 0.6 deg apart). After the tip step the gripper is at bearing + 90 deg: it must
    keep that side, not turn ~180 deg onto the wrist-roll limit."""
    lay = _layout(0.045, 0.025)
    expert = StackExpert(plan_task(lay))
    pos = np.array([0.243, -0.059, 0.0125])
    b = math.atan2(pos[1], pos[0])
    up = np.array([math.cos(b + 0.01), math.sin(b + 0.01), 0.0])      # long axis 0.6 deg off the bearing
    parts = {"barre": (pos, 0.0, up)}
    expert.reset(np.array([0.195, 0.021, 0.071]), parts, StackParams(), arm_q=np.zeros(5))
    expert.step_index = 1
    for side in (+1, -1):
        expert._yaw = b + side * math.pi / 2
        g = expert._grasp_yaw(expert._seen(parts))
        assert abs(math.remainder(g - expert._yaw, 2 * math.pi)) < math.radians(5), (side, math.degrees(g))
