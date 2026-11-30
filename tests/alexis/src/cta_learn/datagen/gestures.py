"""Gesture library (D13): generic gestures chained from a task's SO-101 layout (cta_learn.retarget.layout).

First gesture, "pick_place_box": grasp a box-like part from above and put it down, on the table in a zone or on
top of a part placed before, at the demonstrated offset and relative yaw. It is the P3 phase machine
(datagen.stack_expert.StackExpert: approach, descend, close, lift, transport, lower, release, [clear, slide],
retreat), with its parameters derived from the part's geometry instead of the profile names:

  closing axis   across the narrower horizontal side (yaw symmetry 90 deg for a square footprint, else 180 deg);
  tall part      height > 1.5 x its narrower horizontal side (an upright profile): grip around the centre of
                 mass (TCP 35 mm up), slide the open gripper out sideways before rising (P3.3: rising straight up
                 tipped it); otherwise (lying profile, block): fingertips 2 mm above the table, rise straight up;
  heights        approach, lift and retreat from the part's height and its support's height (as in P3).

Second gesture, "insert_peg" (2026-11-26): grasp an upright round part HIGH (the fingers stay above the support when
it is inserted), carry it above the hole, align its bottom on the hole axis in closed loop (measured part pose), go
down slowly (spiral search if it stalls on the entry), release, rise straight up (the hole holds it). A part too
short to be held down to the hole bottom is inserted in two stages: held as high as possible and inserted part-way,
released, then pushed to the bottom with the closed fingertips (it must stay engaged >= 4 mm after the first stage and
stick out >= 3 mm of the support at the end, so the fingertips can push it).

Third gesture, "place_in" (2026-11-26): pick a part like pick_place_box, carry it over the walls of a bin (an
open-top cavity of a fixture), go down inside to the floor, open only as wide as the grasp (the fingers stay clear
of the walls), rise straight up. The part's yaw in the bin comes from the layout (long side along the long side of
the cavity); the gripper's closing axis must have room for the open fingers in the cavity.

Fourth gesture, "push_to_stop" (2026-11-26): no grasp; the closed fingers, turned across the push, go down behind the
part (fingertips 4 mm above the table) and push it straight toward a face of a stop (a fence), through its centre,
until it lies against the face (a side flattens on it: the classic fence alignment), then back off and rise. For a
part too wide to grasp, or to square a part against a guide.

Fifth gesture, "flip_up" (2026-11-26): turn a lying bar upright. The gripper takes it near its OUTER end (closing
axis across the arm), lifts it while turning it to lie along the arm, carries it still lying above its place, then
pitches forward to horizontal: the bar swings upright. It is lowered (pitch corrected on the measured bar tilt, foot 1
cm up until it is within 8 deg of upright), released, and the open fingers are pulled back before rising. A 5-axis arm
can only point the gripper inside its vertical plane, hence "along the arm".
KNOWN LIMIT (measured 2026-11-27, not fixed): horizontal, the wrist camera mount is ~55 mm below the TCP. In
simulation (the mount has no collision) it went below the table top with 45 and 60 mm bars. Do not run flip_up on the
real robot, nor train on its demos, before this is fixed.

Sixth gesture, "lay_down" (2026-11-26): lay a standing bar down. Two steps: tip it over (no grasp: the closed
fingers, across the push, go down behind it and push its top away from the base until it is past its balance angle;
it falls lying, along the push), then a plain pick_place_box of the lying bar into its place (the expert sees the
bar's long axis, its local z, as the lying part's local x). A horizontal gripper low near the table, which laying it
down while held would need, is out of the SO-101's reach (so101_horizontal_envelope.json).

A step the library cannot do raises GestureMissing (the TaskSpec then needs a new gesture, written once, or the
MimicGen option of D13): e.g. a posture change other than lying <-> upright on the table, or a part wider than the
gripper opening.
"""
from __future__ import annotations

import math

from cta_learn.datagen.stack_expert import FINGERTIP_BELOW_TCP, StepPlan

GRIPPER_MAX_WIDTH = 0.035   # m, widest part the SO-101 closes on with margin (P0 cube 30 mm, P3 bars 25 mm)
TALL_RATIO = 1.5
GESTURES = ("pick_place_box", "insert_peg", "place_in", "push_to_stop", "flip_up", "lay_down")
TIP_PUSH_AT = 0.6              # fingertips at this fraction of the standing bar's height (above its centre of mass)
TIP_TRAVEL = 0.04              # m, longest push past the first contact (it tips well before: past ~30 deg)
FLIP_GRASP_FROM_END = 0.012    # m, finger centre from the bar's outer end
FLIP_HOLD = 0.01               # m, the upright bar hangs about this far inside the TCP (measured in Isaac: 5-9 mm)
PUSH_FINGERTIPS_ABOVE_TABLE = 0.004   # m
OPEN_FINGER_SPAN = 0.075       # m, open fingers (35 deg) measured along the closing axis, fingers included
INSERT_FINGER_MARGIN = 0.012   # m, fingertips above the support top when the part is fully inserted
HELD_ABOVE_TCP = 0.015         # m, part length kept above the TCP (the finger pads hold it)
MIN_FIRST_DEPTH = 0.004        # m, engaged in the hole after the first stage (stands on its own)
MIN_STICK_OUT = 0.003          # m, part top above the support top at the end (the closed fingertips push it)
PRESS_TIP_OFFSET = 0.003       # m, + half the grasp width: closed fingertips centre to TCP along the closing axis
                               # (TCP = fixed finger face + 5 mm + w/2; closed tips centred ~2 mm inside that face)


class GestureMissing(NotImplementedError):
    pass


def pick_place_box(layout: dict, obj: str) -> StepPlan:
    """StepPlan of the pick-and-place of ``obj`` (generic layout of retarget.layout)."""
    o, g = layout["objects"][obj], layout["goals"][obj]
    if g["relation"] not in ("on_table", "on_top_of"):
        raise GestureMissing(f"{obj}: relation {g['relation']!r} is not a pick-and-place (gestures: {', '.join(GESTURES)})")
    if g["posture"] != o["start_posture"]:
        raise GestureMissing(f"{obj}: goes from {o['start_posture']} to {g['posture']}: turning a part over is not in "
                             f"the gesture library ({', '.join(GESTURES)})")
    ex, ey, height = o["size_m"]
    width = min(ex, ey)
    if width > GRIPPER_MAX_WIDTH:
        raise GestureMissing(f"{obj}: narrower horizontal side {width * 1000:.0f} mm > gripper {GRIPPER_MAX_WIDTH * 1000:.0f} mm")
    square = abs(ex - ey) < 1e-6
    symmetry = math.pi / 2 if square else math.pi
    grip_yaw = 0.0 if (square or ex < ey) else math.pi / 2   # closing axis along the narrower local axis
    tall = height > TALL_RATIO * width
    grasp_z = 0.035 if tall else 0.002 + FINGERTIP_BELOW_TCP
    if g["relation"] == "on_table":
        support, txy, tyaw, support_h = None, tuple(g["xyyaw"][:2]), g["xyyaw"][2], 0.0
    else:
        support, txy, tyaw = g["ref"], tuple(g["offset_xy_m"]), math.radians(g["yaw_rel_deg"] or 0.0)
        support_h = layout["goals"][support]["vertical_m"]
    top_after = support_h + height
    pick_clear = 0.0
    so = o.get("start_on")
    if so and so.get("cavity"):
        # standing in a slot: lift it out (its bottom above the slot's top), and the fingertips must stay above the
        # slot's top (no room for open fingers in a snug slot)
        depth_in = so["cavity_top_dz_m"] - so["surface_dz_m"]
        pick_clear = depth_in
        if grasp_z - FINGERTIP_BELOW_TCP < depth_in + 0.003:
            raise GestureMissing(f"{obj}: in a {depth_in * 1000:.0f} mm deep slot, the fingertips would go into the slot")
    return StepPlan(
        obj=obj, half_height=height / 2, height=height, symmetry=symmetry, grip_yaw=grip_yaw, grasp_z=grasp_z,
        approach_z=max(0.05 + 0.03, height + FINGERTIP_BELOW_TCP + 0.008),
        support=support, target_xy=txy, target_yaw=tyaw,
        lift_clear=0.02 if support else 0.03,
        retreat_z=0.09 if tall else max(0.08, top_after + FINGERTIP_BELOW_TCP + 0.02),
        slide=width / 2 + 0.045 if tall else 0.0,
        pick_clear=pick_clear,
    )


ALIGN_HEIGHT = 0.006           # m, StackParams.align_height: part bottom above the support top before going down


def insertion_geometry(height: float, depth: float, obj: str = "part") -> tuple[float, bool, float]:
    """(grasp_z, two_stages, first_depth) of inserting a part of ``height`` into a ``depth`` deep hole (see module
    doc). Raises GestureMissing when it cannot be done."""
    grasp_z = depth + FINGERTIP_BELOW_TCP + INSERT_FINGER_MARGIN
    if grasp_z <= height - HELD_ABOVE_TCP:
        return grasp_z, False, depth
    grasp_z = height - HELD_ABOVE_TCP
    first = grasp_z - FINGERTIP_BELOW_TCP - INSERT_FINGER_MARGIN
    if first < MIN_FIRST_DEPTH:
        raise GestureMissing(f"{obj}: too short ({height * 1000:.0f} mm) to be engaged {MIN_FIRST_DEPTH * 1000:.0f} mm "
                             f"in the hole while held (needs >= {(MIN_FIRST_DEPTH + FINGERTIP_BELOW_TCP + INSERT_FINGER_MARGIN + HELD_ABOVE_TCP) * 1000:.0f} mm)")
    if height - depth < MIN_STICK_OUT:
        raise GestureMissing(f"{obj}: {height * 1000:.0f} mm would sink in the {depth * 1000:.0f} mm deep hole: "
                             "the fingertips cannot push it to the bottom")
    return grasp_z, True, first


def insertion_tcp_height(height: float, depth: float, support_h: float) -> float:
    """Highest TCP height the insertion needs with a VERTICAL gripper (align above the entry; for two stages, also
    the closed fingertips over the part's top after the first stage), + 2 mm of per-episode variations."""
    grasp_z, press, first = insertion_geometry(height, depth)
    need = support_h + ALIGN_HEIGHT + grasp_z
    if press:
        need = max(need, support_h - first + height + FINGERTIP_BELOW_TCP + 0.012)
    return need + 0.002


def insert_peg(layout: dict, obj: str) -> StepPlan:
    """StepPlan of the insertion of ``obj`` into the hole of its goal (relation inserted_in)."""
    o, g = layout["objects"][obj], layout["goals"][obj]
    if g["relation"] != "inserted_in":
        raise GestureMissing(f"{obj}: insert_peg needs an inserted_in goal, got {g['relation']!r}")
    if o.get("shape") != "cylinder" or o["start_posture"] != "upright" or g["posture"] != "upright":
        raise GestureMissing(f"{obj}: insert_peg inserts an upright cylinder vertically (got {o.get('shape')}, "
                             f"{o['start_posture']} -> {g['posture']})")
    ex, ey, height = o["size_m"]
    width = min(ex, ey)
    if width > GRIPPER_MAX_WIDTH:
        raise GestureMissing(f"{obj}: diameter {width * 1000:.0f} mm > gripper {GRIPPER_MAX_WIDTH * 1000:.0f} mm")
    support = g["ref"]
    support_h = layout["objects"][support]["size_m"][2]
    depth = g["hole_depth_m"]
    # TCP above the part's bottom: fingertips INSERT_FINGER_MARGIN above the support top once inserted, and at least
    # HELD_ABOVE_TCP of part above the TCP (the finger pads hold it); too short -> two stages (insert, then push)
    grasp_z, press, first = insertion_geometry(height, depth, obj)
    return StepPlan(
        obj=obj, half_height=height / 2, height=height, symmetry=math.pi / 2, grip_yaw=0.0, grasp_z=grasp_z,
        approach_z=max(0.05 + 0.03, height + FINGERTIP_BELOW_TCP + 0.008),
        support=support, target_xy=tuple(g["hole_xy_m"]), target_yaw=0.0,
        lift_clear=0.02,
        # open fingers rise straight up past the part's top (it stands in the hole: nothing to tip)
        retreat_z=support_h - depth + height + FINGERTIP_BELOW_TCP + 0.02,
        insert=True, support_height=support_h, hole_depth=depth,
        press=press, first_depth=first, press_offset=PRESS_TIP_OFFSET + width / 2,
    )


def place_in_tcp_height(part_height: float, bin_height: float) -> float:
    """TCP height with a vertical gripper when the carried part's bottom passes the bin's top (start of the descent
    inside), + 2 mm of per-episode variations. The grasp is the low one of pick_place_box (fingertips 2 mm above the
    part's bottom) for parts that are not tall."""
    return bin_height + 0.002 + FINGERTIP_BELOW_TCP + 0.02 + 0.002


def place_in(layout: dict, obj: str) -> StepPlan:
    """StepPlan of putting ``obj`` into the cavity of its goal (relation placed_in)."""
    o, g = layout["objects"][obj], layout["goals"][obj]
    if g["relation"] != "placed_in":
        raise GestureMissing(f"{obj}: place_in needs a placed_in goal, got {g['relation']!r}")
    if g["posture"] != o["start_posture"]:
        raise GestureMissing(f"{obj}: goes from {o['start_posture']} to {g['posture']}: turning a part over is not in "
                             f"the gesture library ({', '.join(GESTURES)})")
    ex, ey, height = o["size_m"]
    width = min(ex, ey)
    if width > GRIPPER_MAX_WIDTH:
        raise GestureMissing(f"{obj}: narrower horizontal side {width * 1000:.0f} mm > gripper {GRIPPER_MAX_WIDTH * 1000:.0f} mm")
    if height > TALL_RATIO * width:
        raise GestureMissing(f"{obj}: tall part ({height * 1000:.0f} mm): placing it upright in a bin is not in the library yet")
    square = abs(ex - ey) < 1e-6
    grip_yaw = 0.0 if (square or ex < ey) else math.pi / 2        # closing across the narrower side
    # where the open fingers go: the closing axis (part frame) turned by the part's yaw in the cavity
    yaw_rel = math.radians(g["yaw_rel_deg"])
    cx, cy = g["cavity_size_m"]
    candidates = [grip_yaw] + ([grip_yaw + math.pi / 2] if square else [])
    room = [abs(math.cos(gy + yaw_rel)) * cx + abs(math.sin(gy + yaw_rel)) * cy for gy in candidates]
    k = max(range(len(room)), key=lambda i: room[i])
    if room[k] < OPEN_FINGER_SPAN:
        raise GestureMissing(f"{obj}: the cavity leaves {room[k] * 1000:.0f} mm along the gripper's closing axis, the open "
                             f"fingers need {OPEN_FINGER_SPAN * 1000:.0f} mm")
    support = g["ref"]
    bin_h = layout["objects"][support]["size_m"][2]
    grasp_z = 0.002 + FINGERTIP_BELOW_TCP
    return StepPlan(
        obj=obj, half_height=height / 2, height=height, symmetry=math.pi / 2 if square else math.pi,
        grip_yaw=candidates[k], grasp_z=grasp_z,
        approach_z=max(0.05 + 0.03, height + FINGERTIP_BELOW_TCP + 0.008),
        support=support, target_xy=tuple(g["cavity_xy_m"]), target_yaw=yaw_rel,
        lift_clear=0.02,
        retreat_z=max(0.08, bin_h + FINGERTIP_BELOW_TCP + 0.03),
        into=True, support_height=bin_h, floor_depth=g["cavity_depth_m"],
    )


def push_to_stop(layout: dict, obj: str) -> StepPlan:
    """StepPlan of pushing ``obj`` flat against a face of its goal's ref part (relation pushed_against)."""
    o, g = layout["objects"][obj], layout["goals"][obj]
    if g["relation"] != "pushed_against":
        raise GestureMissing(f"{obj}: push_to_stop needs a pushed_against goal, got {g['relation']!r}")
    ex, ey, height = o["size_m"]
    if g["posture"] != o["start_posture"]:
        raise GestureMissing(f"{obj}: pushing does not turn a part over ({o['start_posture']} -> {g['posture']})")
    if height < PUSH_FINGERTIPS_ABOVE_TABLE + 0.006:
        raise GestureMissing(f"{obj}: {height * 1000:.0f} mm high: too low for the fingers to push its side")
    if height > 1.5 * min(ex, ey):
        raise GestureMissing(f"{obj}: tall part: pushing its base would tip it over")
    return StepPlan(
        obj=obj, half_height=height / 2, height=height, symmetry=math.pi / 2, grip_yaw=0.0, grasp_z=0.0,
        approach_z=height + FINGERTIP_BELOW_TCP + 0.03,
        support=g["ref"], target_xy=(0.0, 0.0), target_yaw=0.0, lift_clear=0.0,
        retreat_z=max(0.08, height + FINGERTIP_BELOW_TCP + 0.03),
        push=True, face_normal=tuple(g["face_normal_m"]), face_offset=g["face_offset_m"],
        part_size_xy=(ex, ey), push_z=PUSH_FINGERTIPS_ABOVE_TABLE + FINGERTIP_BELOW_TCP,
    )


def flip_up(layout: dict, obj: str) -> StepPlan:
    """StepPlan of turning ``obj`` from lying to upright on the table (goal on_table, upright)."""
    o, g = layout["objects"][obj], layout["goals"][obj]
    if g["relation"] != "on_table" or o["start_posture"] != "lying" or g["posture"] != "upright":
        raise GestureMissing(f"{obj}: flip_up turns a lying part upright onto the table "
                             f"(got {o['start_posture']} -> {g['posture']}, {g['relation']})")
    ex, ey, height = o["size_m"]                      # lying: x = its length, y and z = its section
    length, width = max(ex, ey), min(ex, ey)
    if width > GRIPPER_MAX_WIDTH or height > GRIPPER_MAX_WIDTH:
        raise GestureMissing(f"{obj}: section {width * 1000:.0f} x {height * 1000:.0f} mm: too wide for the gripper")
    if length < 1.5 * max(width, height):
        raise GestureMissing(f"{obj}: not a bar ({length * 1000:.0f} mm long): nothing to turn upright")
    grasp_z = 0.002 + FINGERTIP_BELOW_TCP if height > 0.012 else height / 2 + FINGERTIP_BELOW_TCP
    # the bar is stood up with the gripper pointing FORWARD (horizontal): the SO-101 only holds that far from its base
    # and not too low (measured: configs/embodiments/so101_horizontal_envelope.json). Released with its bottom ~3 mm
    # up, the TCP is then length - grasp_from_end above the table; the bar hangs ~1 cm inside the TCP.
    from cta_learn.retarget.envelope import zmin
    flip_height = length - FLIP_GRASP_FROM_END + 0.03     # the bar sweeps down below the TCP: its end stays 3 cm up
    z_release = length - FLIP_GRASP_FROM_END + 0.003
    gx, gy = g["xyyaw"][:2]
    bearing, r = math.degrees(math.atan2(gy, gx)), math.hypot(gx, gy)
    need = max(zmin(bearing, r), zmin(bearing, r + FLIP_HOLD))
    if need > z_release + 1e-9:
        ok_r = [rr / 1000 for rr in range(150, 400, 5)
                if max(zmin(bearing, rr / 1000), zmin(bearing, rr / 1000 + FLIP_HOLD)) <= z_release + 1e-9]
        where = (f"put the zone {min(ok_r):.3f} m or more from the base on this bearing" if ok_r
                 else "no distance on this bearing")
        raise GestureMissing(f"{obj}: zone at {r:.3f} m, bearing {bearing:.0f} deg: the gripper cannot be held "
                             f"horizontal down to {z_release * 1000:.0f} mm there (needs {need * 1000:.0f} mm): {where}")
    return StepPlan(
        obj=obj, half_height=height / 2, height=height, symmetry=math.pi, grip_yaw=math.pi / 2, grasp_z=grasp_z,
        approach_z=height + FINGERTIP_BELOW_TCP + 0.02,
        support=None, target_xy=tuple(g["xyyaw"][:2]), target_yaw=g["xyyaw"][2], lift_clear=0.0,
        retreat_z=max(0.09, length + FINGERTIP_BELOW_TCP + 0.02),
        flip=True, bar_length=length, grasp_from_end=FLIP_GRASP_FROM_END,
        flip_height=flip_height,
    )


def lay_down(layout: dict, obj: str) -> list[StepPlan]:
    """StepPlans of laying the standing ``obj`` down into its place on the table: tip it over, then pick and place
    it lying (goal on_table, lying)."""
    import dataclasses

    from cta_learn.retarget.layout import extents_at
    o, g = layout["objects"][obj], layout["goals"][obj]
    if g["relation"] != "on_table" or o["start_posture"] != "upright" or g["posture"] != "lying":
        raise GestureMissing(f"{obj}: lay_down lays a standing part down onto the table "
                             f"(got {o['start_posture']} -> {g['posture']}, {g['relation']})")
    ex, ey, height = o["size_m"]                      # upright: x, y = its section, z = its length
    width = max(ex, ey)
    if height < TALL_RATIO * width:
        raise GestureMissing(f"{obj}: {height * 1000:.0f} mm high for a {width * 1000:.0f} mm base: pushed, it would "
                             "slide rather than tip over")
    tip = StepPlan(
        obj=obj, half_height=height / 2, height=height, symmetry=math.pi / 2, grip_yaw=0.0, grasp_z=0.0,
        approach_z=height + FINGERTIP_BELOW_TCP + 0.02, support=None, target_xy=(0.0, 0.0), target_yaw=0.0,
        lift_clear=0.0, retreat_z=height + FINGERTIP_BELOW_TCP + 0.02,
        part_size_xy=(width, width), push_z=TIP_PUSH_AT * height + FINGERTIP_BELOW_TCP,
        tip=True, tip_travel=TIP_TRAVEL)
    lying = {**layout, "objects": {**layout["objects"], obj: {
        **o, "size_m": extents_at(sorted(o["box_m"], reverse=True), "lying"), "start_posture": "lying",
        "start_on": None}}}
    pick = dataclasses.replace(pick_place_box(lying, obj), lying_from_z=True)
    return [tip, pick]


GESTURE_OF_RELATION = {"on_table": pick_place_box, "on_top_of": pick_place_box, "inserted_in": insert_peg,
                       "placed_in": place_in, "pushed_against": push_to_stop}


def gesture_name(layout: dict, obj: str) -> str:
    g, o = layout["goals"][obj], layout["objects"][obj]
    if g["relation"] == "on_table" and (o["start_posture"], g["posture"]) == ("lying", "upright"):
        return "flip_up"
    if g["relation"] == "on_table" and (o["start_posture"], g["posture"]) == ("upright", "lying"):
        return "lay_down"
    return GESTURE_OF_RELATION[g["relation"]].__name__


def plan_task(layout: dict) -> list[StepPlan]:
    """The task's steps, in order, each as a gesture of the library (chosen by the step's goal relation; a part
    going from lying to upright on the table is turned over by flip_up)."""
    plans = []
    for obj in layout["order"]:
        rel = layout["goals"][obj]["relation"]
        if (rel == "on_table" and layout["objects"][obj]["start_posture"] == "lying"
                and layout["goals"][obj]["posture"] == "upright"):
            plans.append(flip_up(layout, obj))
            continue
        if (rel == "on_table" and layout["objects"][obj]["start_posture"] == "upright"
                and layout["goals"][obj]["posture"] == "lying"):
            plans.extend(lay_down(layout, obj))
            continue
        if rel not in GESTURE_OF_RELATION:
            raise GestureMissing(f"{obj}: no gesture for relation {rel!r} (gestures: {', '.join(GESTURES)})")
        plans.append(GESTURE_OF_RELATION[rel](layout, obj))
    return plans
