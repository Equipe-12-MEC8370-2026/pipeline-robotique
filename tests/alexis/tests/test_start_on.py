"""Pick from a support (TaskSpec start_on): schema, layout, gesture limits, expert on a simplified model (no Isaac)."""
import copy
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from cta_learn.core.taskspec import TaskSpec, TaskSpecError
from cta_learn.datagen.gestures import GestureMissing, plan_task
from cta_learn.datagen.stack_expert import StackExpert, StackParams
from cta_learn.retarget.layout import robot_layout

CFG = Path(__file__).resolve().parents[1] / "configs"


def _load(task):
    spec = TaskSpec.load(CFG / "taskspecs" / f"{task}.json")
    adapt = yaml.safe_load((CFG / "tasks" / f"so101_adapt_{task}.yaml").read_text(encoding="utf-8"))
    return spec, adapt


@pytest.mark.parametrize("mutate,msg", [
    (lambda s: setattr(s.objects[0].start_on, "ref", "piece"), "must refer to a fixture"),
    (lambda s: setattr(s.objects[1], "fixture", False), "must refer to a fixture"),
    (lambda s: setattr(s.objects[0].start_on, "cavity", "slot9"), "is not a cavity"),
])
def test_invalid_start_on(mutate, msg):
    s = copy.deepcopy(_load("prise_sur_ratelier")[0])
    mutate(s)
    with pytest.raises(TaskSpecError, match=msg):
        s.validate()


def test_layouts():
    lay = robot_layout(*_load("prise_sur_cale"))
    so = lay["objects"]["piece"]["start_on"]
    assert so["ref"] == "cale" and so["cavity"] is None and so["surface_dz_m"] == pytest.approx(0.0175)
    assert so["jitter"][0] == pytest.approx(0.003)
    lay = robot_layout(*_load("prise_sur_ratelier"))
    so = lay["objects"]["piece"]["start_on"]
    assert so["cavity"] == "logement" and so["surface_dz_m"] == pytest.approx(-0.005)   # slot floor 10 mm up
    assert so["jitter"][0] == pytest.approx(0.001)                                      # guided by the slot
    (p,) = plan_task(lay)
    assert p.pick_clear == pytest.approx(0.02)                                           # lifted out of the slot


def test_footprint_must_fit_the_support():
    spec, adapt = _load("prise_sur_ratelier")
    spec.objects[1].cavities[0].size_m = [0.027, 0.027]      # 25 mm part turned 3 deg + jitter: no longer fits
    with pytest.raises(ValueError, match="does not fit"):
        robot_layout(spec, adapt)


def test_fingertips_must_stay_out_of_a_deep_slot():
    spec, adapt = _load("prise_sur_ratelier")
    spec.objects[1].cavities[0].depth_m = 0.028               # 28 mm deep slot, fingertips 25 mm up the part
    spec.objects[1].size_m = [0.08, 0.05, 0.035]
    adapt["objects"]["ratelier"]["size_m"] = [0.08, 0.05, 0.035]
    with pytest.raises(GestureMissing, match="into the slot"):
        plan_task(robot_layout(spec, adapt))


@pytest.mark.parametrize("task", ["prise_sur_cale", "prise_sur_ratelier"])
def test_ideal_run_lifts_clear_of_the_support(task):
    lay = robot_layout(*_load(task))
    (p,) = plan_task(lay)
    o = lay["objects"]["piece"]
    sup = o["start_on"]["ref"]
    so = o["start_on"]
    s_h = lay["objects"][sup]["size_m"][2]
    support = np.array([*lay["objects"][sup]["start_xyyaw"][:2], s_h / 2])
    part = support + np.array([0.0, 0.0, so["surface_dz_m"] + o["size_m"][2] / 2])
    support_top = s_h
    tcp = np.array([0.195, 0.021, 0.071])
    expert = StackExpert([p])
    expert.reset(tcp, {"piece": (part, 0.0), sup: (support, 0.0)}, StackParams(), arm_q=np.zeros(5))
    held, lowest_while_moving = None, 1.0
    for _ in range(3000):
        obs = {"piece": (part.copy(), 0.0, np.array([0.0, 0, 1])), sup: (support.copy(), 0.0, np.array([0.0, 0, 1]))}
        cmd = expert.step(tcp, obs, 1 / 30)
        if cmd.joint_goal is not None:
            continue
        tcp = cmd.tcp_goal.copy()
        if cmd.phase == "close" and held is None:
            held = part - tcp
        if cmd.phase in ("release", "slide", "retreat"):
            held = None
        if held is not None:
            part = tcp + held
            if cmd.phase == "transport":   # while moving sideways, the part's bottom must be above the support
                lowest_while_moving = min(lowest_while_moving, part[2] - o["size_m"][2] / 2)
        if expert.done or expert.failed:
            break
    assert expert.done and not expert.failed, expert.failure_reason
    assert lowest_while_moving > support_top + 0.01, lowest_while_moving
    assert math.hypot(*(part[:2] - np.array(lay["goals"]["piece"]["xyyaw"][:2]))) < 0.01
