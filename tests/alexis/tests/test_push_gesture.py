"""push_to_stop gesture (push a part flat against a fence): schema, success, expert on a simplified model (no Isaac).

Model: the closed fingers are a bar across the push (front = TCP + pusher_half along d); when the front reaches the
part's back face the part is carried along d (its yaw relaxes toward the fence's when it touches it); the fence stops
it at the face.
"""
import copy
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from cta_learn.core.taskspec import TaskSpec, TaskSpecError
from cta_learn.datagen.gestures import GestureMissing, plan_task, push_to_stop
from cta_learn.datagen.stack_expert import StackExpert, StackParams
from cta_learn.retarget.layout import robot_layout, task_success

CFG = Path(__file__).resolve().parents[1] / "configs"


def _load():
    spec = TaskSpec.load(CFG / "taskspecs" / "pousser_contre_butee.json")
    adapt = yaml.safe_load((CFG / "tasks" / "so101_adapt_pousser_contre_butee.yaml").read_text(encoding="utf-8"))
    return spec, adapt


def _layout():
    return robot_layout(*_load())


def test_invalid_face():
    s = copy.deepcopy(_load()[0])
    s.steps[0].goal.relation.face = "+z"
    with pytest.raises(TaskSpecError, match="face"):
        s.validate()


def test_plan_and_limits():
    lay = _layout()
    (p,) = plan_task(lay)
    assert p.push and p.support == "butee" and p.face_normal == (0.0, 1.0) and p.push_z == pytest.approx(0.014)
    lay2 = copy.deepcopy(lay)
    lay2["objects"]["plaque"]["size_m"] = [0.06, 0.045, 0.008]
    with pytest.raises(GestureMissing, match="too low"):
        push_to_stop(lay2, "plaque")


def _q_z(rad):
    return np.array([[0.0, 0.0, math.sin(rad / 2), math.cos(rad / 2)]])


def _success(lay, part_xy, part_yaw, fence_xy=(0.305, 0.0), fence_yaw=math.pi / 2, tcp=(0.2, 0.0, 0.1)):
    pos = {"plaque": np.array([[*part_xy, 0.01]]), "butee": np.array([[*fence_xy, 0.015]])}
    quat = {"plaque": _q_z(part_yaw), "butee": _q_z(fence_yaw)}
    ok, checks = task_success(pos, quat, np.array([tcp]), {}, lay, np)
    return bool(ok[0]), {k: bool(v[0]) for k, v in checks.items()}


@pytest.mark.parametrize("xy,yaw,expected", [
    ((0.2975 - 0.03 - 0.0005, 0.0), 0.0, True),           # yaw 0: its 60 mm side along the push, against the face
    ((0.2975 - 0.0225 - 0.001, 0.01), math.pi / 2, True),  # turned 90 deg: 45 mm along the push
    ((0.2975 - 0.03 - 0.006, 0.0), 0.0, False),            # 6 mm short of the face
    ((0.2975 - 0.03 - 0.0005, 0.0), math.radians(20), False),    # not flat against it
    ((0.2975 - 0.03 - 0.0005, 0.08), 0.0, False),          # beyond the fence's end
])
def test_push_success(xy, yaw, expected):
    ok, checks = _success(_layout(), xy, yaw)
    assert ok == expected, checks


def test_ideal_push():
    lay = _layout()
    (p,) = plan_task(lay)
    prm = StackParams()
    rng = np.random.default_rng(0)
    for _ in range(6):
        o, f = lay["objects"]["plaque"], lay["objects"]["butee"]
        part = np.array([o["start_xyyaw"][0] + rng.uniform(-o["range"][0], o["range"][0]),
                         o["start_xyyaw"][1] + rng.uniform(-o["range"][1], o["range"][1]), 0.01])
        yaw = rng.uniform(-o["range"][2], o["range"][2])
        fence = np.array([f["start_xyyaw"][0], f["start_xyyaw"][1], 0.015])
        fyaw = f["start_xyyaw"][2]
        n = np.array([math.cos(fyaw) * 0 - math.sin(fyaw) * 1, math.sin(fyaw) * 0 + math.cos(fyaw) * 1])
        d = -n
        face = fence[:2] + n * 0.0075
        tcp = np.array([0.195, 0.021, 0.071])
        expert = StackExpert([p])
        expert.reset(tcp, {"plaque": (part, yaw), "butee": (fence, fyaw)}, prm, arm_q=np.zeros(5))
        for _ in range(3000):
            obs = {"plaque": (part.copy(), yaw, np.array([0.0, 0, 1])), "butee": (fence.copy(), fyaw, np.array([0.0, 0, 1]))}
            cmd = expert.step(tcp, obs, 1 / 30)
            if cmd.joint_goal is not None:
                continue
            tcp = cmd.tcp_goal.copy()
            if cmd.phase == "push":
                rel = yaw - math.atan2(d[1], d[0])
                half = abs(math.cos(rel)) * 0.03 + abs(math.sin(rel)) * 0.0225
                front = float(tcp[:2] @ d) + prm.pusher_half
                back = float(part[:2] @ d) - half
                if front > back:                                     # in contact: carried along d
                    part[:2] += d * (front - back)
                limit = float(face @ d) - half                       # the fence stops it
                if float(part[:2] @ d) >= limit - 1e-9:
                    part[:2] -= d * (float(part[:2] @ d) - limit)
                    flat = fyaw + round((yaw - fyaw) / (math.pi / 2)) * (math.pi / 2)
                    yaw += max(-0.02, min(0.02, flat - yaw))          # turns flat while pushed on the face
            if expert.done or expert.failed:
                break
        assert expert.done and not expert.failed, expert.failure_reason
        ok, checks = _success(lay, part[:2], yaw, fence[:2], fyaw, tcp)
        assert ok, checks
