"""place_in gesture (put a part in a bin): schema, layout, success, bin mesh, expert on a simplified model (no Isaac)."""
import copy
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from cta_learn.core.taskspec import TaskSpec, TaskSpecError
from cta_learn.datagen.gestures import GestureMissing, plan_task
from cta_learn.datagen.stack_expert import StackExpert, StackParams
from cta_learn.retarget.layout import robot_layout, task_success
from cta_learn.sim.fixture_mesh import block_with_pocket, face_normals

CFG = Path(__file__).resolve().parents[1] / "configs"


def _spec():
    return TaskSpec.load(CFG / "taskspecs" / "rangement_bac.json")


def _adapt():
    return yaml.safe_load((CFG / "tasks" / "so101_adapt_rangement_bac.yaml").read_text(encoding="utf-8"))


def _layout():
    return robot_layout(_spec(), _adapt())


@pytest.mark.parametrize("mutate,msg", [
    (lambda s: setattr(s.steps[0].goal.relation, "cavity", "other"), "needs a cavity"),
    (lambda s: setattr(s.objects[1], "fixture", False), "fixture or to an object placed"),
    (lambda s: setattr(s.objects[1].cavities[0], "depth_m", 0.0), "depth_m"),
])
def test_invalid_bin_specs(mutate, msg):
    s = copy.deepcopy(_spec())
    mutate(s)
    with pytest.raises(TaskSpecError, match=msg):
        s.validate()


def test_layout_and_plan():
    lay = _layout()
    g = lay["goals"]["cube"]
    assert g["relation"] == "placed_in" and g["cavity_size_m"] == [0.094, 0.074] and g["cavity_depth_m"] == 0.037
    assert lay["fixtures"] == ["bac"] and lay["objects"]["bac"]["cavities"][0]["id"] == "interieur"
    (p,) = plan_task(lay)
    assert p.into and p.support == "bac" and p.floor_depth == pytest.approx(0.037)
    assert p.grasp_z == pytest.approx(0.012) and p.retreat_z == pytest.approx(0.08)


def test_part_too_big_or_bin_too_narrow():
    a = _adapt()
    a["objects"]["cube"]["size_m"] = [0.1, 0.03, 0.03]
    s = _spec()
    s.objects[0].size_m = [0.1, 0.03, 0.03]
    with pytest.raises(ValueError, match="does not fit"):
        robot_layout(s, a)
    lay = _layout()
    lay["goals"]["cube"]["cavity_size_m"] = [0.06, 0.06]
    with pytest.raises(GestureMissing, match="open fingers"):
        plan_task(lay)


def _q_z(deg):
    t = math.radians(deg) / 2
    return np.array([[0.0, 0.0, math.sin(t), math.cos(t)]])


@pytest.mark.parametrize("cube,bin_yaw,tcp,expected", [
    ((0.19, 0.10, 0.003 + 0.015), 0.0, (0.3, -0.1, 0.12), True),        # on the floor, centre
    ((0.22, 0.12, 0.003 + 0.015), 0.0, (0.3, -0.1, 0.12), True),        # on the floor, in a corner
    ((0.19, 0.10, 0.040 + 0.015), 0.0, (0.3, -0.1, 0.12), False),       # on the walls' top / not down
    ((0.25, 0.10, 0.015), 0.0, (0.3, -0.1, 0.12), False),               # on the table beside the bin
    ((0.19, 0.10, 0.018), 0.0, (0.19, 0.10, 0.05), False),              # gripper still on it
    ((0.19, 0.145, 0.018), 90.0, (0.3, -0.1, 0.12), True),             # bin turned 90 deg: 74 mm along x now
])
def test_bin_success(cube, bin_yaw, tcp, expected):
    lay = _layout()
    pos = {"cube": np.array([cube]), "bac": np.array([[0.19, 0.10 if bin_yaw == 0 else 0.11, 0.02]])}
    quat = {"cube": _q_z(0), "bac": _q_z(bin_yaw)}
    ok, checks = task_success(pos, quat, np.array([tcp]), {}, lay, np)
    assert bool(ok[0]) == expected, {k: bool(v[0]) for k, v in checks.items()}


def test_bin_mesh():
    v, f = block_with_pocket((0.10, 0.08, 0.04), (0.0, 0.0), (0.094, 0.074), 0.037)
    assert np.allclose(v.min(0), [-0.05, -0.04, -0.02]) and np.allclose(v.max(0), [0.05, 0.04, 0.02])
    assert len(f) == 5 * 12                                              # floor + 4 walls, closed boxes
    nrm, c = face_normals(v, f), v[f].mean(1)
    floor_top = np.isclose(c[:, 2], 0.02 - 0.037) & (nrm[:, 2] > 0.99)
    assert floor_top.any()                                               # the floor's upper face exists, facing up
    with pytest.raises(ValueError):
        block_with_pocket((0.10, 0.08, 0.04), (0.0, 0.0), (0.094, 0.074), 0.04)


def test_ideal_run_puts_the_cube_in_the_bin():
    """The cube follows the TCP while held and drops to the floor (or the table) when released."""
    lay = _layout()
    (p,) = plan_task(lay)
    rng = np.random.default_rng(0)
    for _ in range(5):
        b, c = lay["objects"]["bac"], lay["objects"]["cube"]
        bxy = [b["start_xyyaw"][k] + rng.uniform(-b["range"][k], b["range"][k]) for k in (0, 1)]
        byaw = rng.uniform(-b["range"][2], b["range"][2])
        cxy = [c["start_xyyaw"][k] + rng.uniform(-c["range"][k], c["range"][k]) for k in (0, 1)]
        bin_ = np.array([*bxy, 0.02])
        cube = np.array([*cxy, 0.015])
        tcp = np.array([0.195, 0.021, 0.071])
        expert = StackExpert([p])
        expert.reset(tcp, {"cube": (cube, 0.0), "bac": (bin_, byaw)}, StackParams(), arm_q=np.zeros(5))
        held = None
        for _ in range(3000):
            obs = {"cube": (cube.copy(), 0.0, np.array([0.0, 0, 1])), "bac": (bin_.copy(), byaw, np.array([0.0, 0, 1]))}
            cmd = expert.step(tcp, obs, 1 / 30)
            if cmd.joint_goal is not None:
                continue
            tcp = cmd.tcp_goal.copy()
            if cmd.phase == "close" and held is None:
                held = cube - tcp
            if cmd.phase in ("release", "retreat"):
                held = None
                cube[2] = 0.003 + 0.015      # resting on the floor (the expert drops it from place_drop)
            if held is not None:
                cube = tcp + held
            if expert.done or expert.failed:
                break
        assert expert.done and not expert.failed, expert.failure_reason
        ok, checks = task_success({"cube": cube[None], "bac": bin_[None]}, {"cube": _q_z(0), "bac": _q_z(math.degrees(byaw))},
                                  tcp[None], {}, lay, np)
        assert bool(ok[0]), {k: bool(v[0]) for k, v in checks.items()}
