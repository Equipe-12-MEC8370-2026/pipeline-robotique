"""Insertion (TaskSpec 0.3): schema rules, SO-101 layout of the pin task, success criterion (pure python)."""
import copy
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from cta_learn.core.taskspec import TaskSpec, TaskSpecError
from cta_learn.datagen.gestures import GestureMissing, plan_task
from cta_learn.retarget.layout import robot_layout, task_success

CFG = Path(__file__).resolve().parents[1] / "configs"


def _spec() -> TaskSpec:
    return TaskSpec.load(CFG / "taskspecs" / "insertion_goupille.json")


def _adapt() -> dict:
    return yaml.safe_load((CFG / "tasks" / "so101_adapt_insertion_goupille.yaml").read_text(encoding="utf-8"))


def _layout() -> dict:
    return robot_layout(_spec(), _adapt())


def test_spec_roundtrips(tmp_path):
    s = _spec()
    s.save(tmp_path / "t.json")
    back = TaskSpec.load(tmp_path / "t.json")
    assert back == s and back.schema_version == "0.3"
    assert back.objects[1].fixture and back.objects[1].holes[0].diameter_m == 0.014
    assert back.steps[0].goal.relation.hole == "trou"


@pytest.mark.parametrize("mutate,msg", [
    (lambda s: setattr(s.steps[0].goal.relation, "hole", "other"), "needs a hole"),
    (lambda s: setattr(s.objects[1], "fixture", False), "fixture or to an object placed"),
    (lambda s: setattr(s.steps[0], "object", "bloc_perce"), "fixture cannot be moved"),
    (lambda s: setattr(s.objects[0], "size_m", [0.06, 0.012, 0.011]), "two equal sizes"),
    (lambda s: setattr(s.objects[0], "shape", "sphere"), "shape must be one of"),
    (lambda s: setattr(s.objects[1].holes[0], "depth_m", 0.0), "depth_m"),
    (lambda s: setattr(s.steps[0].goal.relation, "type", "glued_to"), "relation type"),
])
def test_invalid_insertion_specs_are_rejected(mutate, msg):
    s = copy.deepcopy(_spec())
    mutate(s)
    with pytest.raises(TaskSpecError, match=msg):
        s.validate()


def test_layout_of_the_pin_task():
    lay = _layout()
    assert lay["order"] == ["goupille"] and lay["fixtures"] == ["bloc_perce"]
    pin, block = lay["objects"]["goupille"], lay["objects"]["bloc_perce"]
    assert pin["shape"] == "cylinder" and pin["size_m"] == [0.012, 0.012, 0.06] and pin["start_posture"] == "upright"
    assert block["fixture"] and block["size_m"] == [0.05, 0.05, 0.025]
    g = lay["goals"]["goupille"]
    assert g["relation"] == "inserted_in" and g["ref"] == "bloc_perce" and g["hole"] == "trou"
    assert g["clearance_m"] == pytest.approx(0.001) and g["tol_xy_m"] == pytest.approx(0.002)
    assert g["min_depth_m"] == pytest.approx(0.015) and g["vertical_m"] == 0.06
    assert lay["grasp_width_m"] == 0.012      # the moved part only, not the 25 mm block


def test_a_pin_too_big_is_refused():
    a = _adapt()
    a["objects"]["goupille"]["size_m"] = [0.06, 0.015, 0.015]
    with pytest.raises(ValueError, match="does not fit"):
        robot_layout(_spec(), a)


def test_holes_scale_with_their_part():
    a = _adapt()
    a["objects"]["bloc_perce"]["size_m"] = [0.1, 0.1, 0.05]      # block x2 -> hole x2
    a["objects"]["goupille"]["size_m"] = [0.06, 0.02, 0.02]
    a["check_reach"] = False
    lay = robot_layout(_spec(), a)
    h = lay["objects"]["bloc_perce"]["holes"][0]
    assert h["diameter_m"] == pytest.approx(0.028) and h["depth_m"] == pytest.approx(0.04)


def _q_z(deg):
    t = math.radians(deg) / 2
    return np.array([[0.0, 0.0, math.sin(t), math.cos(t)]])


def _q_y(deg):
    t = math.radians(deg) / 2
    return np.array([[0.0, math.sin(t), 0.0, math.cos(t)]])


def _success(lay, pin_xyz, pin_q=None, block_xy=(0.21, 0.10), block_yaw=0.0, tcp=(0.30, -0.10, 0.12)):
    pos = {"goupille": np.array([pin_xyz], float), "bloc_perce": np.array([[*block_xy, 0.0125]])}
    quat = {"goupille": _q_z(0) if pin_q is None else pin_q, "bloc_perce": _q_z(block_yaw)}
    ok, checks = task_success(pos, quat, np.array([tcp], float), {}, lay, np)
    return bool(ok[0]), {k: bool(v[0]) for k, v in checks.items()}


@pytest.mark.parametrize("kw,expected", [
    ({}, True),                                                       # at the bottom of the hole, on its axis
    ({"pin_xyz": (0.2108, 0.1, 0.035)}, True),                       # against the wall (0.8 mm off)
    ({"pin_xyz": (0.21, 0.10, 0.045)}, False),                       # only 10 mm deep (>= 15 mm required)
    ({"pin_xyz": (0.21, 0.10, 0.056)}, False),                       # resting on the chamfer, 1 mm deep
    ({"pin_xyz": (0.21, 0.10, 0.055)}, False),                       # on the block top
    ({"pin_xyz": (0.214, 0.10, 0.035)}, False),                      # 4 mm off the axis (impossible, but refused)
    ({"pin_q": _q_y(30.0)}, False),                                  # tilted
    ({"tcp": (0.21, 0.10, 0.07)}, False),                             # gripper still on the pin
    ({"block_xy": (0.21, 0.13)}, False),                             # the hole is elsewhere
])
def test_insertion_success(kw, expected):
    lay = _layout()
    pin = kw.pop("pin_xyz", (0.21, 0.10, 0.035))                       # bottom at 5 mm = hole bottom
    ok, checks = _success(lay, pin, **kw)
    assert ok == expected, checks


def test_hole_position_follows_the_block_yaw():
    lay = _layout()
    lay["goals"]["goupille"]["hole_xy_m"] = [0.01, 0.0]              # off-centre hole, block turned 90 deg
    ok, _ = _success(lay, (0.21, 0.11, 0.035), block_yaw=90.0)
    assert ok
    ok, _ = _success(lay, (0.22, 0.10, 0.035), block_yaw=90.0)
    assert not ok


def test_insertion_uses_insert_peg():
    (p,) = plan_task(_layout())
    assert p.insert and p.support == "bloc_perce"


def test_unknown_relation_has_no_gesture():
    lay = _layout()
    lay["goals"]["goupille"]["relation"] = "screwed_in"
    with pytest.raises(GestureMissing, match="no gesture"):
        plan_task(lay)


def test_envelope_table():
    from cta_learn.retarget import envelope as E
    e = E.load()
    assert E.zmax(0.0, 0.18) >= 0.085 and E.zmax(0.0, 0.33) == 0.0          # outside the grid: unreachable
    assert E.zmax(10.0, 0.195) == min(e["zmax"][(b, r)] for b in (0.0, 20.0) for r in (0.18, 0.21))


def test_drilled_part_is_moved_into_reach_or_refused():
    lay = _layout()
    blk = lay["objects"]["bloc_perce"]
    assert lay["goals"]["goupille"]["tcp_height_needed_m"] == pytest.approx(0.075)
    assert any("moved from r 233 to" in d for d in lay["deviations"])
    from cta_learn.retarget.layout import _fits
    assert _fits(blk["start_xyyaw"], blk["range"], 0.075, "so101")
    spec, a = _spec(), _adapt()
    spec.objects[1].size_m = [0.06, 0.05, 0.05]
    spec.objects[1].initial.posture = "upright"
    a["objects"]["bloc_perce"]["size_m"] = [0.06, 0.05, 0.05]
    with pytest.raises(ValueError, match="raise the robot base by >= 20 mm"):
        robot_layout(spec, a)
