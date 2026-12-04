"""insert_peg gesture: plan from the layout and the expert's closed loop, on a simplified model (no Isaac).

Model: the TCP reaches its command plus a constant BIAS (IK / servo error); a grasped peg follows the TCP; going down
it can only pass the block top if its bottom is within the entry capture radius (clearance + chamfer) of the hole
axis, otherwise it stays on the top face (it slides up in the soft grip); inside the hole it is centred within the
clearance and stops on the hole bottom.
"""
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from cta_learn.datagen.gestures import GestureMissing, insert_peg, plan_task
from cta_learn.datagen.stack_expert import StackExpert, StackParams
from cta_learn.retarget.layout import task_success

LAY = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "tasks" / "so101_insertion_goupille.yaml")
                     .read_text(encoding="utf-8"))
G = LAY["goals"]["goupille"]
TOP = 0.025
HOLE_BOTTOM = TOP - G["hole_depth_m"]
CAPTURE = G["clearance_m"] + G["hole_chamfer_m"]
L = 0.06


def test_plan():
    (p,) = plan_task(LAY)
    assert p.insert and p.support == "bloc_perce" and p.slide == 0.0
    assert p.grasp_z == pytest.approx(0.042)              # fingertips 12 mm above the block once inserted
    assert p.retreat_z == pytest.approx(0.095)            # open fingers above the pin top (65 mm) + 2 cm
    lay = yaml.safe_load(yaml.safe_dump(LAY))
    lay["objects"]["goupille"]["size_m"] = [0.012, 0.012, 0.04]
    with pytest.raises(GestureMissing, match="too short"):
        insert_peg(lay, "goupille")


def run(block_xy, peg_xy, bias=(0.0, 0.0), params=None, max_steps=3000):
    expert = StackExpert(plan_task(LAY))
    block = np.array([*block_xy, TOP / 2])
    peg = np.array([*peg_xy, L / 2])
    tcp = np.array([0.195, 0.021, 0.071])
    bias = np.array([*bias, 0.0])
    expert.reset(tcp, {"goupille": (peg, 0.0), "bloc_perce": (block, 0.0)}, params or StackParams(), arm_q=np.zeros(5))
    held_off, phases = None, []
    for _ in range(max_steps):
        obs = {"goupille": (peg.copy(), 0.0, np.array([0.0, 0, 1])), "bloc_perce": (block.copy(), 0.0, np.array([0.0, 0, 1]))}
        cmd = expert.step(tcp, obs, 1 / 30)
        if cmd.joint_goal is not None:
            continue
        phases.append(cmd.phase)
        tcp = cmd.tcp_goal + bias
        if cmd.phase == "close" and held_off is None:
            held_off = peg - tcp
        if cmd.phase in ("release", "retreat"):
            held_off = None
        if held_off is not None:
            want = tcp + held_off
            bottom = want[2] - L / 2
            r = float(np.linalg.norm(want[:2] - block[:2]))
            inside = peg[2] - L / 2 < TOP - 1e-4
            if bottom < TOP and not inside and r > CAPTURE:
                want[2] = TOP + L / 2                       # on the top face, slides up in the fingers
                held_off[2] = want[2] - tcp[2]
            elif bottom < TOP:                              # in the hole: centred within the clearance
                d = want[:2] - block[:2]
                if np.linalg.norm(d) > G["clearance_m"]:
                    want[:2] = block[:2] + d / np.linalg.norm(d) * G["clearance_m"]
                want[2] = max(want[2], HOLE_BOTTOM + L / 2)
            peg = want
        if expert.done or expert.failed:
            break
    return expert, peg, block, tcp, phases


def success(peg, block, tcp):
    q = np.array([[0.0, 0.0, 0.0, 1.0]])
    ok, checks = task_success({"goupille": peg[None], "bloc_perce": block[None]}, {"goupille": q, "bloc_perce": q},
                              tcp[None], {}, LAY, np)
    return bool(ok[0]), {k: bool(v[0]) for k, v in checks.items()}


@pytest.mark.parametrize("bias", [(0.0, 0.0), (0.002, -0.0015), (-0.003, 0.002)])
def test_inserts_despite_tracking_bias(bias):
    rng = np.random.default_rng(1)
    for _ in range(5):
        b = LAY["objects"]["bloc_perce"]
        pg = LAY["objects"]["goupille"]
        bxy = [b["start_xyyaw"][k] + rng.uniform(-b["range"][k], b["range"][k]) for k in (0, 1)]
        pxy = [pg["start_xyyaw"][k] + rng.uniform(-pg["range"][k], pg["range"][k]) for k in (0, 1)]
        expert, peg, block, tcp, phases = run(bxy, pxy, bias)
        assert expert.done and not expert.failed, expert.failure_reason
        assert "align" in phases and "insert" in phases and "lower" not in phases
        ok, checks = success(peg, block, tcp)
        assert ok, checks


def test_spiral_search_finds_the_hole():
    # align accepted 3.5 mm off (capture radius 3 mm): the pin stalls on the top face, the spiral must bring it in
    prm = StackParams(align_tol=0.006, align_gain=0.0)
    expert, peg, block, tcp, phases = run((0.21, 0.10), (0.25, -0.07), bias=(0.0035, 0.0), params=prm)
    assert expert.done and not expert.failed, expert.failure_reason
    assert expert._stall is not None and expert._stall["spiral_s"] > 0       # it did search
    ok, checks = success(peg, block, tcp)
    assert ok, checks


@pytest.mark.parametrize("pin_d,pin_len,hole_d,depth,chamfer,block", [
    (0.008, 0.055, 0.0095, 0.015, 0.0015, (0.04, 0.04, 0.02)),   # small pin, 0.75 mm clearance (>= depth + 37 mm long)
    (0.020, 0.08, 0.022, 0.025, 0.002, (0.06, 0.06, 0.03)),      # large pin, deep hole
    (0.012, 0.06, 0.013, 0.02, 0.001, (0.05, 0.05, 0.025)),      # 0.5 mm clearance, small chamfer
    (0.012, 0.06, 0.014, 0.02, 0.002, (0.05, 0.05, 0.08)),       # tall drilled part (80 mm)
    (0.010, 0.07, 0.012, 0.03, 0.002, (0.04, 0.04, 0.12)),       # very tall drilled part (120 mm), deep hole
])
def test_same_gesture_for_other_sizes(pin_d, pin_len, hole_d, depth, chamfer, block):
    """Every number of the gesture comes from the layout: other pins, holes and blocks need no code change."""
    from cta_learn.core.taskspec import TaskSpec
    from cta_learn.retarget.layout import robot_layout

    root = Path(__file__).resolve().parents[1] / "configs"
    spec = TaskSpec.load(root / "taskspecs" / "insertion_goupille.json")
    spec.objects[0].size_m = [pin_len, pin_d, pin_d]
    spec.objects[1].size_m = sorted(block, reverse=True)
    # the drilled part stands as given: its height block[2] vertical (lying = smallest size up, upright = largest)
    spec.objects[1].initial.posture = "upright" if block[2] == max(block) and block[2] > min(block) else "lying"
    h = spec.objects[1].holes[0]
    h.diameter_m, h.depth_m, h.chamfer_m = hole_d, depth, chamfer
    adapt = yaml.safe_load((root / "tasks" / "so101_adapt_insertion_goupille.yaml").read_text(encoding="utf-8"))
    adapt["objects"]["goupille"]["size_m"] = [pin_len, pin_d, pin_d]
    adapt["objects"]["bloc_perce"]["size_m"] = sorted(block, reverse=True)
    adapt["check_reach"] = False      # the GESTURE geometry is tested here; the robot's reach is tested elsewhere
    lay = robot_layout(spec.validate(), adapt)
    assert lay["objects"]["bloc_perce"]["size_m"][2] == pytest.approx(block[2])
    (p,) = plan_task(lay)
    assert p.grasp_z == pytest.approx(depth + 0.010 + 0.012)
    g = lay["goals"]["goupille"]
    top, bottom_hole = block[2], block[2] - depth
    capture = g["clearance_m"] + chamfer
    expert = StackExpert([p])
    blk = np.array([0.21, 0.10, block[2] / 2])
    peg = np.array([0.25, -0.07, pin_len / 2])
    tcp = np.array([0.195, 0.021, 0.071])
    expert.reset(tcp, {"goupille": (peg, 0.0), "bloc_perce": (blk, 0.0)}, StackParams(), arm_q=np.zeros(5))
    held = None
    for _ in range(3000):
        obs = {"goupille": (peg.copy(), 0.0, np.array([0.0, 0, 1])), "bloc_perce": (blk.copy(), 0.0, np.array([0.0, 0, 1]))}
        cmd = expert.step(tcp, obs, 1 / 30)
        if cmd.joint_goal is not None:
            continue
        tcp = cmd.tcp_goal + np.array([0.0015, -0.001, 0.0])
        if cmd.phase == "close" and held is None:
            held = peg - tcp
        if cmd.phase in ("release", "retreat"):
            held = None
        if held is not None:
            want = tcp + held
            b = want[2] - pin_len / 2
            if b < top and peg[2] - pin_len / 2 >= top - 1e-4 and np.linalg.norm(want[:2] - blk[:2]) > capture:
                want[2] = top + pin_len / 2
                held[2] = want[2] - tcp[2]
            elif b < top:
                want[2] = max(want[2], bottom_hole + pin_len / 2)
            peg = want
        if expert.done or expert.failed:
            break
    assert expert.done and not expert.failed, expert.failure_reason
    q = np.array([[0.0, 0.0, 0.0, 1.0]])
    ok, checks = task_success({"goupille": peg[None], "bloc_perce": blk[None]}, {"goupille": q, "bloc_perce": q},
                              tcp[None], {}, lay, np)
    assert bool(ok[0]), {k: bool(v[0]) for k, v in checks.items()}


def _short_layout(pin_len):
    lay = yaml.safe_load(yaml.safe_dump(LAY))
    lay["objects"]["goupille"]["size_m"] = [0.012, 0.012, pin_len]
    lay["goals"]["goupille"]["vertical_m"] = pin_len
    return lay


def test_short_pin_plan_and_limits():
    (p,) = plan_task(_short_layout(0.045))
    assert p.press and p.grasp_z == pytest.approx(0.030) and p.first_depth == pytest.approx(0.008)
    assert p.press_offset == pytest.approx(0.009)
    with pytest.raises(GestureMissing, match="engaged"):
        plan_task(_short_layout(0.04))           # first stage 3 mm < 4 mm
    lay = _short_layout(0.045)
    lay["goals"]["goupille"]["hole_depth_m"] = 0.044   # would sink: nothing left to push
    lay["objects"]["bloc_perce"]["size_m"] = [0.05, 0.05, 0.05]
    with pytest.raises(GestureMissing, match="sink"):
        plan_task(lay)


def test_short_pin_inserted_in_two_stages():
    """Model: once released the pin stands in the hole; the closed fingertips (TCP - offset along the closing axis,
    footprint radius 4 mm) push its top down when they are over it."""
    pin_len = 0.045
    lay = _short_layout(pin_len)
    (p,) = plan_task(lay)
    expert = StackExpert([p])
    block = np.array([0.21, 0.10, TOP / 2])
    peg = np.array([0.25, -0.07, pin_len / 2])
    tcp = np.array([0.195, 0.021, 0.071])
    expert.reset(tcp, {"goupille": (peg, 0.0), "bloc_perce": (block, 0.0)}, StackParams(), arm_q=np.zeros(5))
    held, phases = None, []
    for _ in range(4000):
        obs = {"goupille": (peg.copy(), 0.0, np.array([0.0, 0, 1])), "bloc_perce": (block.copy(), 0.0, np.array([0.0, 0, 1]))}
        cmd = expert.step(tcp, obs, 1 / 30)
        if cmd.joint_goal is not None:
            continue
        phases.append(cmd.phase)
        tcp = cmd.tcp_goal.copy()
        if cmd.phase == "close" and held is None:
            held = peg - tcp
        if cmd.phase == "release":
            held = None
        if held is not None:
            want = tcp + held
            want[2] = max(want[2], HOLE_BOTTOM + pin_len / 2)
            peg = want
        if cmd.phase == "press":
            tip = tcp[:2] - p.press_offset * np.array([math.cos(cmd.yaw), math.sin(cmd.yaw)])
            tip_z = tcp[2] - 0.010
            if np.linalg.norm(tip - peg[:2]) < 0.004 and tip_z < peg[2] + pin_len / 2:
                peg[2] = max(tip_z - pin_len / 2, HOLE_BOTTOM + pin_len / 2)
        if expert.done or expert.failed:
            break
    assert expert.done and not expert.failed, expert.failure_reason
    for ph in ("insert", "release", "press_up", "press_close", "press", "retreat"):
        assert ph in phases, ph
    assert peg[2] - pin_len / 2 == pytest.approx(HOLE_BOTTOM, abs=0.0025)
    q = np.array([[0.0, 0.0, 0.0, 1.0]])
    ok, checks = task_success({"goupille": peg[None], "bloc_perce": block[None]}, {"goupille": q, "bloc_perce": q},
                              tcp[None], {}, lay, np)
    assert bool(ok[0]), {k: bool(v[0]) for k, v in checks.items()}
