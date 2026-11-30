"""M4 (generic) — project ANY box-part TaskSpec onto the SO-101 workspace (pure python, no Isaac).

Replaces the profile-only ``retarget.profile_stack.so101_layout`` for new tasks (that one stays: the published P3
results were made with it). What is kept is the TASK (ADR-001): the order of the steps, the final relations
("on the table in a place zone", "on top of a part placed before" with the demonstrated offset in the ref part's
frame and relative yaw) and the instruction. What changes, decided in a small per-task ADAPTATION config (YAML,
reviewed by a human: no code per task); everything it does not give is computed:

  size     — default: the part scaled UNIFORMLY so its smallest size = ``grasp_size_m`` (25 mm: what the SO-101
             gripper surely grasps, D10); or ``size_m`` given (longest first, e.g. the D10 profile lengths).
  mass     — default ``default_mass_kg`` (light, D9); or ``mass_kg``.
  posture  — start / goal posture of the demo; "unknown" (the video could not tell, see core.taskspec) becomes
             "lying", the most stable one; ``start_posture`` overrides the demo (e.g. D11: start lying). Without
             an override, a part whose start and goal postures differ starts in its goal posture (no turning-over
             gesture in the library; the start place in the robot cell is ours to set).
  places   — default: starts taken in order from ``start_pool``, the first on-table goal zone at ``goal_zone``
             (robot env frame: base at the origin, workspace +x, table top z = 0; m, rad); or given per part.

Insertion (TaskSpec 0.3, 2026-11-26): a ``fixture`` part (never moved) gets a start place and range like the others
(listed in ``fixtures``, not in ``order``); its ``holes`` are scaled with it; an ``inserted_in`` goal carries the
hole (position in the ref part's frame, diameter, depth, chamfer) and the success tolerances: the part's axis within
``tol_xy_m`` = radial clearance + ``tol_insert_extra_m`` of the hole axis, its bottom at least
``insert_min_depth_frac`` x depth below the ref part's top. A part that does not fit its hole is refused.

Reach (2026-11-26): an insertion needs the TCP up to ``insertion_tcp_height`` with a VERTICAL gripper, which the
SO-101 only manages in part of its workspace (retarget.envelope, measured in Isaac). A fixture whose start place
(nominal and range corners) is outside is moved along its bearing to the nearest distance where it fits (range
shrunk if needed), or refused with the base elevation that would be needed.

Start on a support (2026-11-26): a part with ``start_on`` starts on the top face (or in a cavity) of a fixture, at an
offset in its frame plus a small ``start_jitter`` (x, y, yaw); its start is drawn AFTER the fixture's at every reset.
Its footprint must fit the fixture's top (or the cavity); the pick (fingertips at its bottom + 2 mm) is checked against
the reach envelope like an insertion, and moves / refuses the fixture the same way.

Every change from the demo is written in ``deviations`` (shown at the human review).
Part frame in the scene: the box is spawned with ``size_m`` = its extents along its local x, y, z AT THE START
POSTURE (lying: (a, b, c); on_edge: (a, c, b); upright: (b, c, a) for sizes a >= b >= c).
"""
from __future__ import annotations

import math

from cta_learn.core.taskspec import TaskSpec

TOL = 1e-6
DEFAULTS = {
    "grasp_size_m": 0.025,
    "default_mass_kg": 0.02,
    # nominal starts and their uniform half-ranges (x, y, yaw); kept >= 5 cm from the gripper's rest TCP
    # (0.195, 0.021, 0.071) (P3.1); same values as the profile task (DEFAULT_PLACES of retarget.profile_stack)
    "start_pool": [
        {"start": [0.28, -0.03, 0.0], "range": [0.025, 0.03, math.radians(30)], "range_ood": [0.04, 0.05, math.radians(50)]},
        {"start": [0.19, -0.11, 0.0], "range": [0.02, 0.025, math.radians(45)], "range_ood": [0.03, 0.035, math.radians(45)]},
    ],
    "goal_zone": [0.21, 0.10, 0.0],
    "tol_zone_xy_m": 0.02,
    "tol_zone_yaw_deg": 20.0,
    "tol_on_top_xy_m": 0.012,
    "tol_posture_deg": 15.0,
    "insert_min_depth_frac": 0.75,
    "tol_insert_extra_m": 0.001,
    "start_jitter": [0.003, 0.003, 0.1745],   # m, m, rad: a part on a support is placed by hand, roughly
    "start_jitter_slot": [0.001, 0.001, 0.0524],   # in a slot (cavity) the part is guided by its walls
}


def extents_at(size_sorted: list[float], posture: str) -> list[float]:
    """Extents along the part's local (x, y, z) at a posture, for sizes a >= b >= c."""
    a, b, c = size_sorted
    return {"lying": [a, b, c], "on_edge": [a, c, b], "upright": [b, c, a]}[posture]


def vertical_size(size_sorted: list[float], posture: str) -> float:
    return extents_at(size_sorted, posture)[2]


def robot_layout(spec: TaskSpec, adapt: dict | None = None) -> dict:
    adapt = adapt or {}
    cfg = {**DEFAULTS, **{k: v for k, v in adapt.items() if k != "objects"}}
    per = adapt.get("objects", {})
    steps = sorted(spec.steps, key=lambda s: s.index)
    step_of = {s.object: s for s in steps}
    deviations: list[str] = []
    objects, scale = {}, {}
    pool = list(cfg["start_pool"])
    for k, o in enumerate(sorted(spec.objects, key=lambda o: [s.object for s in steps].index(o.id) if o.id in step_of else 99)):
        a = per.get(o.id, {})
        demo = sorted(o.size_m, reverse=True)
        if "size_m" in a:
            size = sorted(a["size_m"], reverse=True)
            deviations.append(f"{o.id}: size {fmt_mm(size)} (demo {fmt_mm(demo)}), set in the adaptation config")
        else:
            f = cfg["grasp_size_m"] / demo[2]
            size = [round(v * f, 4) for v in demo]
            deviations.append(f"{o.id}: scaled x{f:.3f} to {fmt_mm(size)} (demo {fmt_mm(demo)}) so the SO-101 grasps it")
        scale[o.id] = size[2] / demo[2]
        posture = a.get("start_posture", o.initial.posture)
        goal_posture = a.get("goal_posture", step_of[o.id].goal.pose.posture) if o.id in step_of else "unknown"
        if posture != o.initial.posture:
            deviations.append(f"{o.id}: starts {posture} (demo: {o.initial.posture})"
                              + (f", {a['start_posture_reason']}" if a.get("start_posture_reason") else ""))
        elif goal_posture != "unknown" and posture != goal_posture and "start_posture" not in a:
            # (an explicit start_posture in the adaptation config is kept: e.g. a bar the library turns over, flip_up)
            # the robot cell's start place is ours to set: the part starts as it must arrive, since turning a part
            # over is not in the gesture library (as D11 decided by hand for the profiles)
            deviations.append(f"{o.id}: starts {goal_posture} as at arrival (demo: {posture}), no turning over")
            posture = goal_posture
        if posture == "unknown":
            posture = "lying"
            deviations.append(f"{o.id}: start posture unknown in the video -> lying (most stable)")
        if "start_xyyaw" in a:
            place = {"start": a["start_xyyaw"], "range": a["range"], "range_ood": a["range_ood"]}
        else:
            if not pool:
                raise ValueError(f"{o.id}: no start place left in start_pool; give start_xyyaw in the adaptation config")
            place = pool.pop(0)
        mass = float(a.get("mass_kg", cfg["default_mass_kg"]))
        if (o.holes or o.cavities) and posture != o.initial.posture:
            raise ValueError(f"{o.id}: has holes / cavities (in its top face as demonstrated) but starts {posture}, "
                             f"not {o.initial.posture}")
        f = scale[o.id]
        holes = [{"id": h.id, "xy_m": [round(v * f, 5) for v in h.xy_m], "diameter_m": round(h.diameter_m * f, 5),
                  "depth_m": round(h.depth_m * f, 5), "chamfer_m": round(h.chamfer_m * f, 5)} for h in o.holes]
        cavities = [{"id": c.id, "xy_m": [round(v * f, 5) for v in c.xy_m], "size_m": [round(v * f, 5) for v in c.size_m],
                     "depth_m": round(c.depth_m * f, 5)} for c in o.cavities]
        objects[o.id] = {"size_m": extents_at(size, posture), "box_m": size, "mass_kg": mass, "start_posture": posture,
                         "start_xyyaw": list(place["start"]), "range": list(place["range"]),
                         "range_ood": list(place["range_ood"]), "demo_size_m": demo,
                         "shape": o.shape, "fixture": bool(o.fixture), "holes": holes, "cavities": cavities}
    goals, zone_used = {}, False
    for s in steps:
        g, a = s.goal, per.get(s.object, {})
        posture = a.get("goal_posture", g.pose.posture)
        if posture == "unknown":
            posture = objects[s.object]["start_posture"]
            deviations.append(f"{s.object}: goal posture unknown in the video -> {posture} (as it starts)")
        box = objects[s.object]["box_m"]
        goal = {"posture": posture, "relation": g.relation.type, "vertical_m": vertical_size(box, posture),
                "tol_posture_deg": float(a.get("tol_posture_deg", cfg["tol_posture_deg"]))}
        if g.relation.type == "on_table":
            if "goal_xyyaw" in a:
                xyyaw = a["goal_xyyaw"]
            elif not zone_used:
                xyyaw, zone_used = cfg["goal_zone"], True
            else:
                raise ValueError(f"{s.object}: a 2nd on-table goal needs goal_xyyaw in the adaptation config")
            goal.update({"xyyaw": list(xyyaw), "tol_xy_m": float(a.get("tol_xy_m", cfg["tol_zone_xy_m"])),
                         "tol_yaw_deg": float(a.get("tol_yaw_deg", cfg["tol_zone_yaw_deg"]))})
        elif g.relation.type == "inserted_in":
            ref = g.relation.ref
            hole = next(h for h in objects[ref]["holes"] if h["id"] == g.relation.hole)
            o = objects[s.object]
            width = min(o["size_m"][:2]) if posture == o["start_posture"] else min(box)
            clearance = (hole["diameter_m"] - width) / 2
            if clearance <= 0:
                raise ValueError(f"{s.object}: {width * 1000:.1f} mm does not fit hole {hole['id']} of {ref} "
                                 f"(d {hole['diameter_m'] * 1000:.1f} mm)")
            goal.update({"ref": ref, "hole": hole["id"], "hole_xy_m": list(hole["xy_m"]), "hole_diameter_m": hole["diameter_m"],
                         "hole_depth_m": hole["depth_m"], "hole_chamfer_m": hole["chamfer_m"],
                         "clearance_m": round(clearance, 5),
                         "tol_xy_m": float(a.get("tol_xy_m", round(clearance + cfg["tol_insert_extra_m"], 5))),
                         "min_depth_m": round(cfg["insert_min_depth_frac"] * hole["depth_m"], 5)})
        elif g.relation.type == "placed_in":
            ref = g.relation.ref
            cav = next(c for c in objects[ref]["cavities"] if c["id"] == g.relation.cavity)
            ext = extents_at(box, posture)
            cx, cy = cav["size_m"]
            # the part's yaw in the cavity (relative to the ref part): its long side along the cavity's long side
            yaw_rel = 0.0 if (ext[0] >= ext[1]) == (cx >= cy) else 90.0
            fx, fy = (ext[0], ext[1]) if yaw_rel == 0.0 else (ext[1], ext[0])
            if fx > cx or fy > cy:
                raise ValueError(f"{s.object}: footprint {fmt_mm([fx, fy])} does not fit cavity {cav['id']} of {ref} "
                                 f"({fmt_mm(cav['size_m'])})")
            goal.update({"ref": ref, "cavity": cav["id"], "cavity_xy_m": list(cav["xy_m"]),
                         "cavity_size_m": list(cav["size_m"]), "cavity_depth_m": cav["depth_m"],
                         "yaw_rel_deg": yaw_rel, "rest_tol_m": 0.005})
        elif g.relation.type == "pushed_against":
            ref = g.relation.ref
            face = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0), "+y": (0.0, 1.0), "-y": (0.0, -1.0)}[g.relation.face]
            rs = objects[ref]["size_m"]
            half_n = rs[0] / 2 if face[0] else rs[1] / 2       # ref centre -> face, along its outward normal
            length = rs[1] if face[0] else rs[0]               # face extent along its tangent
            goal.update({"ref": ref, "face": g.relation.face, "face_normal_m": list(face),
                         "face_offset_m": round(half_n, 5), "face_length_m": round(length, 5),
                         "gap_tol_m": 0.003, "align_tol_deg": 10.0})
        else:  # on_top_of: offset in the ref part's frame, scaled like the ref part
            ref = g.relation.ref
            goal.update({"ref": ref, "offset_xy_m": [round(v * scale[ref], 4) for v in g.relation.offset_xy_m],
                         "yaw_rel_deg": g.relation.yaw_rel_deg,
                         "tol_xy_m": float(a.get("tol_xy_m", cfg["tol_on_top_xy_m"]))})
        goals[s.object] = goal
    for name, goal in goals.items():
        if goal["relation"] in ("inserted_in", "placed_in") and objects[goal["ref"]]["fixture"] and cfg.get("check_reach", True):
            fit_fixture_to_envelope(name, objects[name], goal, objects[goal["ref"]], goal["ref"], deviations,
                                    robot=cfg.get("robot", "so101"))
    for name, o in objects.items():
        so = next((x.start_on for x in spec.objects if x.id == name), None)
        if so is not None:
            o["start_on"] = start_on_layout(name, o, so, objects[so.ref], cfg, deviations)
            if cfg.get("check_reach", True):
                fit_support_to_envelope(name, o, objects[so.ref], so.ref, deviations, robot=cfg.get("robot", "so101"))
    order = [s.object for s in steps]
    return {"task_id": spec.task_id + "_so101", "from_taskspec": spec.task_id, "instruction": spec.instruction,
            "order": order, "fixtures": [k for k, o in objects.items() if o["fixture"]], "objects": objects,
            "goals": goals, "grasp_width_m": min(min(objects[n]["box_m"]) for n in order), "deviations": deviations,
            "frame": "robot env frame of CTA-SO101 scenes: base at origin, workspace +x, table top z = 0 (m, rad)"}


def start_on_layout(name: str, o: dict, so, fx: dict, cfg: dict, deviations: list) -> dict:
    """Where a part starting on a fixture sits, in the fixture's frame: surface height above the fixture's centre,
    offset, jitter. Refuses a footprint that does not fit the top face / the cavity."""
    ex, ey = o["size_m"][0], o["size_m"][1]
    if so.cavity is None:
        surface = fx["size_m"][2] / 2
        room = fx["size_m"][:2]
        centre = [0.0, 0.0]
        what = "top face"
    else:
        cav = next(c for c in fx["cavities"] if c["id"] == so.cavity)
        surface = fx["size_m"][2] / 2 - cav["depth_m"]
        room, centre, what = cav["size_m"], cav["xy_m"], f"cavity {cav['id']}"
    off = [centre[0] + so.offset_xy_m[0], centre[1] + so.offset_xy_m[1]]
    jx, jy, jyaw = cfg["start_jitter_slot" if so.cavity else "start_jitter"]
    # footprint turned by the yaw jitter (a turned part needs more room)
    fx_ = ex * math.cos(jyaw) + ey * math.sin(jyaw)
    fy_ = ey * math.cos(jyaw) + ex * math.sin(jyaw)
    if (abs(off[0] - centre[0]) + fx_ / 2 + jx > room[0] / 2 + 1e-9 or abs(off[1] - centre[1]) + fy_ / 2 + jy > room[1] / 2 + 1e-9):
        raise ValueError(f"{name}: footprint {fmt_mm([ex, ey])} does not fit the {what} of its support ({fmt_mm(room)})")
    deviations.append(f"{name}: starts on {so.ref} ({what}), drawn after it with +-{jx * 1000:.0f} mm / "
                      f"{math.degrees(jyaw):.0f} deg")
    return {"ref": so.ref, "cavity": so.cavity, "offset_xy_m": off, "surface_dz_m": round(surface, 5),
            "jitter": [jx, jy, jyaw], "cavity_top_dz_m": round(fx["size_m"][2] / 2, 5)}


def fit_support_to_envelope(name: str, o: dict, fx: dict, fx_name: str, deviations: list, robot="so101"):
    """The pick on the support (vertical gripper down to the part's bottom + 2 mm + the fingertip offset) must be in
    the reach envelope: move or refuse the support like a drilled fixture."""
    from cta_learn.datagen.stack_expert import FINGERTIP_BELOW_TCP
    need = fx["size_m"][2] + (o["start_on"]["surface_dz_m"] - fx["size_m"][2] / 2) + 0.002 + FINGERTIP_BELOW_TCP + 0.002
    if o["size_m"][2] > 1.5 * min(o["size_m"][:2]):   # tall part: grasped 35 mm up (gestures.pick_place_box)
        need += 0.035 - 0.002 - FINGERTIP_BELOW_TCP
    o["start_on"]["tcp_height_needed_m"] = round(need, 4)
    fit_fixture_to_envelope(name, o, {"relation": "start_on", "_need": need}, fx, fx_name, deviations, robot=robot)


def _corners(xyyaw, rng):
    x, y = xyyaw[0], xyyaw[1]
    return [(x + sx * rng[0], y + sy * rng[1]) for sx in (-1, 0, 1) for sy in (-1, 0, 1)]


def _fits(xyyaw, rng, need: float, robot: str) -> bool:
    from cta_learn.retarget.envelope import zmax
    return all(zmax(math.degrees(math.atan2(cy, cx)), math.hypot(cx, cy), robot) >= need for cx, cy in _corners(xyyaw, rng))


def fit_fixture_to_envelope(part: str, o: dict, goal: dict, fx: dict, fx_name: str, deviations: list, robot="so101"):
    """Move (or refuse) the drilled fixture so the insertion of ``part`` stays in the vertical-insertion envelope."""
    from cta_learn.datagen.gestures import insertion_tcp_height, place_in_tcp_height
    from cta_learn.retarget.envelope import load, zmax
    if goal["relation"] == "inserted_in":
        need = insertion_tcp_height(o["size_m"][2], goal["hole_depth_m"], fx["size_m"][2])
    elif goal["relation"] == "start_on":
        need = goal["_need"]
    else:
        need = place_in_tcp_height(o["size_m"][2], fx["size_m"][2])
    if goal["relation"] != "start_on":
        goal["tcp_height_needed_m"] = round(need, 4)
    start, rng, ood = list(fx["start_xyyaw"]), list(fx["range"]), list(fx["range_ood"])
    if _fits(start, rng, need, robot):
        if not _fits(start, ood, need, robot):
            fx["range_ood"] = list(rng)
            deviations.append(f"{fx_name}: out-of-range starts limited to the training range (vertical reach)")
        return
    b = math.atan2(start[1], start[0])
    r0 = math.hypot(start[0], start[1])
    radii = sorted((0.10 + 0.0025 * k for k in range(81)), key=lambda r: abs(r - r0))
    for shrink in (1.0, 0.5, 0.25):
        sr = [rng[0] * shrink, rng[1] * shrink, rng[2]]
        for r in radii:
            cand = [r * math.cos(b), r * math.sin(b), start[2]]
            if _fits(cand, sr, need, robot):
                fx["start_xyyaw"] = [round(cand[0], 4), round(cand[1], 4), start[2]]
                fx["range"] = [round(v, 4) for v in sr]
                fx["range_ood"] = [round(v, 4) for v in sr]
                deviations.append(f"{fx_name}: moved from r {r0 * 1000:.0f} to {r * 1000:.0f} mm from the base"
                                  + (f", range x{shrink:g}" if shrink < 1 else "")
                                  + f": {goal['relation']} {part} needs the TCP at {need * 1000:.0f} mm with a vertical gripper")
                return
    best = max(load(robot)["zmax"].values())
    raise ValueError(f"{part}: {goal['relation']} {fx_name} needs the TCP at {need * 1000:.0f} mm with a vertical gripper; "
                     f"the {robot} reaches at most {best * 1000:.0f} mm (retarget.envelope): raise the robot base by "
                     f">= {(need - best) * 1000:.0f} mm (pedestal), or use a lower support")


def fmt_mm(size) -> str:
    return " x ".join(f"{v * 1000:.0f}" for v in size) + " mm"


# ---------------------------------------------------------------- success (array-agnostic: numpy or torch)

def rotate_xyzw(q, v, xp):
    """Rotate vectors v (N, 3) by quaternions q (N, 4) in XYZW order (Isaac Lab 3.0 convention)."""
    qv, w = q[:, :3], q[:, 3:4]
    t = 2 * xp.linalg.cross(qv, v)
    return v + w * t + xp.linalg.cross(qv, t)


def _axis_z(quat, k: int, xp):
    """|z component| of the part's local axis k in the world, per env."""
    e = xp.zeros_like(quat[:, :3])
    e[:, k] = 1.0
    return xp.abs(rotate_xyzw(quat, e, xp)[:, 2])


def posture_ok(quat, size_local: list[float], vertical: float, tol_deg: float, xp):
    """The part rests with a face of height ``vertical`` up. One local axis has that size: it must be vertical
    (within tol). Two have it (square section, e.g. a lying profile): the third must be horizontal (within tol).
    Three (cube): always true."""
    match = [k for k in range(3) if abs(size_local[k] - vertical) < 1e-6]
    if len(match) == 1:
        return _axis_z(quat, match[0], xp) > math.cos(math.radians(tol_deg))
    if len(match) == 2:
        other = ({0, 1, 2} - set(match)).pop()
        return _axis_z(quat, other, xp) < math.sin(math.radians(tol_deg))
    if len(match) == 3:
        return _axis_z(quat, 2, xp) > -1.0
    raise ValueError(f"no local axis of size {vertical} in {size_local}")


def task_success(pos: dict, quat: dict, tcp_pos, zone_xy: dict, layout: dict, xp, *, release_distance: float = 0.05,
                 z_tol: float = 0.01):
    """Per-env success of a layout's goals + the individual checks (dict of bool arrays).

    pos / quat: {part: (N, 3) / (N, 4) XYZW} in the env frame (table top z = 0), moved parts AND fixtures; zone_xy:
    {part: (N, 2)} centre of the place zone of each on-table goal. Checks, for each goal in order: posture, resting
    height (on the table / on the top of its ref part / deep enough in the ref part's hole), place (in its zone / at
    the demonstrated offset over its ref part / on the hole axis); then the gripper away from every moved part."""
    checks = {}
    for name in layout["order"]:
        g, o = layout["goals"][name], layout["objects"][name]
        p = pos[name]
        checks[f"{name}_posture"] = posture_ok(quat[name], o["size_m"], g["vertical_m"], g["tol_posture_deg"], xp)
        if g["relation"] == "on_table":
            checks[f"{name}_on_table"] = p[:, 2] < g["vertical_m"] / 2 + z_tol
            d = ((p[:, 0] - zone_xy[name][:, 0]) ** 2 + (p[:, 1] - zone_xy[name][:, 1]) ** 2) ** 0.5
            checks[f"{name}_in_zone"] = d < g["tol_xy_m"]
        elif g["relation"] == "inserted_in":
            ref = g["ref"]
            pr = pos[ref]
            top = pr[:, 2] + layout["objects"][ref]["size_m"][2] / 2
            checks[f"{name}_in_{ref}"] = p[:, 2] - g["vertical_m"] / 2 < top - g["min_depth_m"]
            ex = xp.zeros_like(p); ex[:, 0] = 1.0
            ax = rotate_xyzw(quat[ref], ex, xp)
            n = (ax[:, 0] ** 2 + ax[:, 1] ** 2) ** 0.5 + 1e-9
            cx, sx = ax[:, 0] / n, ax[:, 1] / n
            hx, hy = g["hole_xy_m"]
            tx, ty = pr[:, 0] + cx * hx - sx * hy, pr[:, 1] + sx * hx + cx * hy
            checks[f"{name}_on_axis"] = ((p[:, 0] - tx) ** 2 + (p[:, 1] - ty) ** 2) ** 0.5 < g["tol_xy_m"]
        elif g["relation"] == "pushed_against":
            ref = g["ref"]
            pr = pos[ref]
            checks[f"{name}_on_table"] = p[:, 2] < g["vertical_m"] / 2 + z_tol
            ex = xp.zeros_like(p); ex[:, 0] = 1.0
            ax = rotate_xyzw(quat[ref], ex, xp)                # ref local x on the table
            n_ = (ax[:, 0] ** 2 + ax[:, 1] ** 2) ** 0.5 + 1e-9
            cx, sx = ax[:, 0] / n_, ax[:, 1] / n_
            fx, fy = g["face_normal_m"]
            nx, ny = cx * fx - sx * fy, sx * fx + cx * fy      # face normal, world
            tx, ty = -ny, nx                                   # face tangent
            dx, dy = p[:, 0] - pr[:, 0], p[:, 1] - pr[:, 1]
            along_n = dx * nx + dy * ny - g["face_offset_m"]   # part centre in front of the face
            along_t = dx * tx + dy * ty
            pa = rotate_xyzw(quat[name], ex, xp)               # part local x on the table
            m_ = (pa[:, 0] ** 2 + pa[:, 1] ** 2) ** 0.5 + 1e-9
            c = xp.abs((pa[:, 0] * nx + pa[:, 1] * ny) / m_)  # |cos| angle between the part's x and the normal
            s = xp.abs(1 - c ** 2) ** 0.5                     # (abs: rounding can give -1e-16)
            ex_, ey_ = o["size_m"][0], o["size_m"][1]
            half_depth = c * ex_ / 2 + s * ey_ / 2             # part half extent along the normal (box projection)
            gap = along_n - half_depth
            checks[f"{name}_against_{ref}"] = (gap > -0.002) & (gap < g["gap_tol_m"])
            tol = math.sin(math.radians(g["align_tol_deg"]))
            checks[f"{name}_aligned"] = (s < tol) | (c < tol)  # a side parallel to the face
            checks[f"{name}_along_face"] = xp.abs(along_t) < g["face_length_m"] / 2
        elif g["relation"] == "placed_in":
            ref = g["ref"]
            pr = pos[ref]
            floor = pr[:, 2] + layout["objects"][ref]["size_m"][2] / 2 - g["cavity_depth_m"]
            checks[f"{name}_on_floor_of_{ref}"] = xp.abs(p[:, 2] - g["vertical_m"] / 2 - floor) < g["rest_tol_m"]
            ex = xp.zeros_like(p); ex[:, 0] = 1.0
            ax = rotate_xyzw(quat[ref], ex, xp)
            n = (ax[:, 0] ** 2 + ax[:, 1] ** 2) ** 0.5 + 1e-9
            cx, sx = ax[:, 0] / n, ax[:, 1] / n
            dx, dy = p[:, 0] - pr[:, 0], p[:, 1] - pr[:, 1]
            lx, ly = cx * dx + sx * dy - g["cavity_xy_m"][0], -sx * dx + cx * dy - g["cavity_xy_m"][1]
            checks[f"{name}_in_cavity"] = (xp.abs(lx) < g["cavity_size_m"][0] / 2) & (xp.abs(ly) < g["cavity_size_m"][1] / 2)
        else:
            ref, gr = g["ref"], layout["goals"][g["ref"]]
            pr = pos[ref]
            top = pr[:, 2] + gr["vertical_m"] / 2
            checks[f"{name}_on_{ref}"] = xp.abs(p[:, 2] - (top + g["vertical_m"] / 2)) < z_tol
            # demonstrated offset, in the ref part's frame (its local x, y axes projected on the table)
            ex = xp.zeros_like(p); ex[:, 0] = 1.0
            ax = rotate_xyzw(quat[ref], ex, xp)
            n = (ax[:, 0] ** 2 + ax[:, 1] ** 2) ** 0.5 + 1e-9
            cx, sx = ax[:, 0] / n, ax[:, 1] / n
            ox, oy = g["offset_xy_m"]
            tx, ty = pr[:, 0] + cx * ox - sx * oy, pr[:, 1] + sx * ox + cx * oy
            checks[f"{name}_at_offset"] = ((p[:, 0] - tx) ** 2 + (p[:, 1] - ty) ** 2) ** 0.5 < g["tol_xy_m"]
    away = None
    for name in layout["order"]:
        a = ((tcp_pos - pos[name]) ** 2).sum(1) ** 0.5 > release_distance
        away = a if away is None else away & a
    checks["released"] = away
    ok = None
    for v in checks.values():
        ok = v if ok is None else ok & v
    return ok, checks
