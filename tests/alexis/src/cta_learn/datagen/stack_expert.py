"""Scripted expert for CTA-SO101-ProfileStack-v0 (P3.2): the TaskSpec's steps as chained pick-and-places.

The plan comes from the SO-101 layout generated from the TaskSpec (configs/tasks/so101_profile_stack.yaml):
the ORDER of the steps, each part's posture and size, where it goes (the short part: a fixed zone on the table;
the long part: on top of the short part WHERE IT ACTUALLY LIES, with the demo's offset and relative yaw).
Each step runs the P0 phase machine (approach, descend, close, lift, transport, lower, release, retreat) with
heights derived from the part geometry. Simulator-free (numpy), unit-tested; the IK is the P0 one.

Gripper conventions (P0): ``yaw`` = world yaw of the gripper closing axis; the TCP sits between the fingers so
that a centred part of section 25 mm is 5 mm from the fixed finger, 10 mm above the fingertips.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from cta_learn.datagen.pick_place_expert import READY_POSE_DEG, ExpertCommand

# "align" and "insert" (insertion gesture, 2026-11-26) are appended so the recorded phase indices of older datasets
# keep their meaning.
PHASES = ("ready", "approach", "descend", "close", "lift", "transport", "lower", "release", "clear", "slide", "retreat",
          "done", "align", "insert", "press_up", "press_close", "press", "push_down", "push", "push_back",
          "pitch", "flip_carry", "flip_lower", "flip_back", "tip")
PICK_SEQUENCE = ("ready", "approach", "descend", "close", "lift", "transport", "lower", "release", "clear", "slide",
                 "retreat", "done")
INSERT_SEQUENCE = ("ready", "approach", "descend", "close", "lift", "transport", "align", "insert", "release",
                   "retreat", "done")
# short part (too short to be held down to the hole bottom): insert part-way, release, rise, close the fingers above
# it and push it down with the closed fingertips
INSERT_PRESS_SEQUENCE = ("ready", "approach", "descend", "close", "lift", "transport", "align", "insert", "release",
                         "press_up", "press_close", "press", "retreat", "done")
# pushing (no grasp): above the part's back, down behind it, push toward the stop face, back off, up
PUSH_SEQUENCE = ("ready", "approach", "push_down", "push", "push_back", "retreat", "done")
# turning a lying bar upright: grasp its OUTER end (closing axis across the arm), lift, turn so it lies along the arm,
# pitch the gripper forward to horizontal (the bar then hangs below it), carry, lower to the table, open, pull back
FLIP_SEQUENCE = ("ready", "approach", "descend", "close", "lift", "flip_carry", "pitch", "flip_lower", "release",
                 "flip_back", "retreat", "done")
# laying a standing bar down, 1st step (no grasp): closed fingers behind it, high up, push its top away from the base
# until it is past its balance angle (it falls lying, along the push), back off, up. 2nd step: a pick-and-place of
# the lying bar (StepPlan.lying_from_z: its long axis is its local z)
TIP_SEQUENCE = ("ready", "approach", "push_down", "tip", "push_back", "retreat", "done")
VERTICAL_PHASES = ("descend", "close", "lower", "release", "clear", "slide", "align", "insert", "press_up",
                   "press_close", "press")
TILT_WEIGHT_HIGH, TILT_WEIGHT_LOW = 0.3, 0.03
FINGERTIP_BELOW_TCP = 0.010  # m


def wrap(angle: float, period: float) -> float:
    """Map an angle to [-period/2, period/2)."""
    return (angle + period / 2) % period - period / 2


def bearing(pos) -> float:
    """Direction of a point seen from the robot base (env frame: base at the origin)."""
    return math.atan2(float(pos[1]), float(pos[0]))


def rot2(yaw: float, v) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


@dataclass
class StepPlan:
    """One pick-and-place, all heights in metres."""

    obj: str
    half_height: float        # part centre above its bottom face
    height: float             # part height as it stands (bottom to top)
    symmetry: float           # yaw symmetry of the part seen from above: pi (lying bar), pi/2 (square section)
    grip_yaw: float           # gripper closing axis relative to the part's local x (pi/2: across a lying bar)
    grasp_z: float            # TCP above the part's bottom when closing
    approach_z: float         # TCP above the part's bottom before descending (fingertips clear of its top)
    support: str | None       # None = table; else the part it is placed on
    target_xy: tuple[float, float]  # absolute (support None) or offset in the support's frame
    target_yaw: float         # absolute part yaw (support None) or relative to the support's yaw
    lift_clear: float         # part bottom above the support's top while transporting
    retreat_z: float          # absolute TCP height after release (and after the slide, if any)
    slide: float = 0.0        # upright part: after opening, slide the open gripper this far horizontally, in the
                              # plane of the fingers (perpendicular to the closing axis, toward the base), before
                              # rising. Rising straight up tilted the wrist and a finger tipped the part (P3.3).
    # insertion gesture (support = the part holding the hole; target_xy = hole axis in its frame)
    insert: bool = False
    support_height: float = 0.0   # height of the support (its top = centre + height / 2)
    hole_depth: float = 0.0
    press: bool = False           # two stages: held down to first_depth, then pushed to hole_depth
    first_depth: float = 0.0
    press_offset: float = 0.0     # closed fingertips centre = TCP - press_offset along the closing axis
    # placing into an open-top cavity of the support (a bin): floor = support top - floor_depth; the part is carried
    # over the walls (support top) and released with the fingers opened only to gripper_open
    into: bool = False
    floor_depth: float = 0.0
    pick_clear: float = 0.0       # extra lift above where the part was taken (part sitting in a rack slot: out of it)
    # pushing against a face of the support (no grasp): face normal in the support's frame, support centre -> face
    push: bool = False
    face_normal: tuple[float, float] = (1.0, 0.0)
    face_offset: float = 0.0
    part_size_xy: tuple[float, float] = (0.0, 0.0)
    push_z: float = 0.0           # TCP height while pushing (fingertips a few mm above the table)
    # turning a lying bar upright (grasped at grasp_from_end from its outer end, length = its long side)
    flip: bool = False
    bar_length: float = 0.0
    grasp_from_end: float = 0.0
    flip_height: float = 0.0      # TCP height for the pitch (the bar sweeps down below it)
    # laying a standing bar down: push its top (TCP at push_z) away from the base, by at most tip_travel
    tip: bool = False
    tip_travel: float = 0.0
    # the part lies on its local z axis (a bar laid down by a tip step): seen as a lying part whose local x is that
    # axis (yaw = its direction on the table, local z = up), so a plain pick-and-place handles it
    lying_from_z: bool = False


@dataclass
class StackParams:
    """Per-episode variations (sampled) shared by the steps."""

    speed: float = 0.12               # max TCP speed (m/s)
    joint_speed: float = 0.5          # ready phase (rad/s)
    grasp_offset_xy: tuple[float, float] = (0.0, 0.0)
    grasp_dz: float = 0.0             # added to every grasp height
    approach_dz: float = 0.0
    lift_dz: float = 0.0
    retreat_dz: float = 0.0
    place_drop: float = 0.003         # part bottom this much above its support when released
    lift_min: float = 0.07            # TCP never transports lower than this
    slide_speed: float = 0.05         # m/s, open gripper sliding away from an upright part
    clear_dist: float = 0.010         # before the slide: move the fixed finger this far away from the released part
    clear_speed: float = 0.03         # (it leaned ~4 deg on that finger and the slide dragged it off the stack, P3.3)
    gripper_open: float = math.radians(35.0)
    gripper_closed: float = math.radians(-10.0)
    gripper_release: float = math.radians(60.0)
    # insertion: peg bottom this far above the support top before going down; slow descent; closed-loop xy correction
    # on the MEASURED peg bottom (gain per step, clipped); "align" done within align_tol of the hole axis
    align_height: float = 0.006
    insert_speed: float = 0.015       # m/s
    align_tol: float = 0.0008
    align_gain: float = 0.25
    align_corr_max: float = 0.006
    insert_done_above_bottom: float = 0.002   # peg bottom within this of the hole bottom -> release
    spiral_step: float = 0.0004       # stalled on the entry: spiral search, radius growth per turn (m)
    stall_time: float = 0.6           # s without going down (peg bottom above the support top) -> stalled
    push_speed: float = 0.03          # m/s
    push_standoff: float = 0.015      # m between the closed fingers and the part's back before pushing
    pusher_half: float = 0.010        # m, closed fingers' half thickness along the push direction (TCP -> front)
    push_done_gap: float = 0.0015     # m, part against the face
    push_align_deg: float = 4.0       # ... and flat on it (a corner touches first: keep pushing, it turns flat)
    push_stall_time: float = 1.0      # s against the face without turning any more -> stop pushing
    pitch_time: float = 2.5           # s to turn the gripper from pointing down to pointing forward
    flip_tilt_weight: float = 0.6     # IK weight of the gripper direction while it is not vertical
    yaw_tie_deg: float = 10.0         # grasp yaws this close in roll from the bearing count as tied (see _grasp_yaw)
    flip_level_gain: float = 0.6      # 1/s, commanded pitch (fraction of 90 deg) per unit of the bar's top tilt
    flip_s_min: float = 0.5           # the commanded pitch never backs off below 45 deg
    flip_level_deg: float = 8.0       # released only once the bar is this close to upright
    flip_hover: float = 0.01          # m, bar foot above the table while it is not level yet
    flip_back_dist: float = 0.03      # m pulled back after releasing the bar (fingers clear its 25 mm section)
    flip_back_time: float = 1.5       # s: then up, even if the last mm are not reached
    tip_done_deg: float = 30.0        # pushed bar tilted at least this much before backing off ...
    tip_margin_deg: float = 8.0       # ... and this much past its balance angle atan(w / h) (it then falls by itself)
    insert_push: float = 0.002        # the TCP goes at most this far below where it holds the peg now (soft push: a
                                      # blocked peg slips up in the soft grip, so the aim is the MEASURED peg bottom)
    close_time: float = 1.2
    release_time: float = 0.8
    reach_tol: float = 0.008
    descend_tol: float = 0.004
    ready_tol_deg: float = 3.0
    phase_timeout: float = 6.0
    lift_check: float = 0.015         # part bottom above where it was grasped, else regrasp
    max_regrasps: int = 2

    @classmethod
    def sample(cls, rng: np.random.Generator) -> "StackParams":
        return cls(
            speed=rng.uniform(0.10, 0.15),
            grasp_offset_xy=tuple(rng.uniform(-0.002, 0.002, size=2)),
            grasp_dz=rng.uniform(-0.002, 0.002),
            approach_dz=rng.uniform(0.0, 0.004),
            lift_dz=rng.uniform(0.0, 0.01),
            retreat_dz=rng.uniform(0.0, 0.01),
            place_drop=rng.uniform(0.002, 0.005),
        )


def plan_from_layout(layout: dict) -> list[StepPlan]:
    """TaskSpec-derived layout -> one StepPlan per step, in the TaskSpec's order."""
    plans = []
    for obj in layout["order"]:
        o, g = layout["objects"][obj], layout["goals"][obj]
        lying = o["start_posture"] == "lying"
        sec, length = o["section_m"], o["length_m"]
        height = sec if lying else length
        if lying:   # grasp across the bar, fingertips 2 mm above the table (P0 grasp height)
            grasp_z, symmetry, grip_yaw = 0.012, math.pi, math.pi / 2
        else:       # upright: fingertips ~25 mm up, the grip around the centre of mass (less swinging)
            grasp_z, symmetry, grip_yaw = 0.035, math.pi / 2, 0.0
        if g["relation"] == "on_table":
            support, txy, tyaw = None, tuple(g["xyyaw"][:2]), g["xyyaw"][2]
            support_h = 0.0
        else:
            support, txy, tyaw = g["ref"], tuple(g["offset_xy_m"]), math.radians(g["yaw_rel_deg"])
            support_h = layout["objects"][support]["section_m"]  # the support lies: its height = its section
        top_after = support_h + height
        plans.append(StepPlan(
            obj=obj, half_height=height / 2, height=height, symmetry=symmetry, grip_yaw=grip_yaw, grasp_z=grasp_z,
            # fingertips 8 mm above the top of an upright part: higher, near the base, the wrist reaches its limit
            # and the TCP stalled ~1 cm off (3/31 approach timeouts at TCP z 0.108-0.112, P3.3)
            approach_z=max(0.05 + 0.03, height + FINGERTIP_BELOW_TCP + 0.008),
            support=support, target_xy=txy, target_yaw=tyaw,
            lift_clear=0.02 if support else 0.03,
            # lying part: rise straight up (fingertips clear of its top); upright part: slide out sideways first
            retreat_z=max(0.08, top_after + FINGERTIP_BELOW_TCP + 0.02) if lying else 0.09,
            slide=0.0 if lying else sec / 2 + 0.045,
        ))
    return plans


@dataclass
class StackExpert:
    plans: list[StepPlan]
    params: StackParams = field(default_factory=StackParams)
    step_index: int = 0
    phase: str = "ready"
    t_phase: float = 0.0
    failed: bool = False
    failure_reason: str = ""
    regrasps: int = 0
    _cmd: np.ndarray | None = None
    _q_cmd: np.ndarray | None = None
    _yaw: float = 0.0
    _grasp: dict | None = None    # fixed at the start of the descent: xy, bottom z, part yaw, gripper yaw
    _place: dict | None = None    # fixed at the start of the transport: xy, TCP z, gripper yaw
    _hold_off: np.ndarray | None = None  # measured TCP - part bottom (xy) while carrying (filtered)
    _rel: dict | None = None      # release point, fixed-finger clearance point, slide end point (xy)
    _corr: np.ndarray | None = None   # insertion: closed-loop xy correction of the TCP aim
    _stall: dict | None = None        # insertion: stall detection and spiral search state
    _tcp_now: np.ndarray | None = None
    _press_xy: np.ndarray | None = None
    _press_top: float = 0.0
    _push: dict | None = None
    _flip: dict | None = None
    _tip: dict | None = None
    _dt: float = 1 / 30
    _approach: np.ndarray | None = None   # desired approach axis of the current command (None = straight down)
    last_goal: np.ndarray | None = None  # goal of the current phase before rate limiting (diagnostics)

    def reset(self, tcp_pos, parts: dict, params: StackParams | None = None, arm_q=None) -> None:
        if params is not None:
            self.params = params
        self.step_index, self.phase, self.t_phase = 0, "ready", 0.0
        self.failed, self.failure_reason, self.regrasps = False, "", 0
        self._cmd = np.asarray(tcp_pos, dtype=np.float64).copy()
        self._q_cmd = None if arm_q is None else np.asarray(arm_q, dtype=np.float64).copy()
        self._grasp = self._place = self._hold_off = self._rel = None
        self._corr, self._stall, self._press_xy, self._push, self._flip = None, None, None, None, None
        self._tip = None
        self._yaw = self._grasp_yaw(self._seen(parts))

    @property
    def done(self) -> bool:
        return self.phase == "done"

    @property
    def plan(self) -> StepPlan:
        return self.plans[min(self.step_index, len(self.plans) - 1)]

    # ---------------------------------------------------------------- geometry
    def _seen(self, parts: dict) -> dict:
        """The parts as the current step sees them: a bar laid down on its local z axis is shown as a lying part
        (yaw = direction of that axis on the table, local z = up)."""
        p = self.plan
        if not p.lying_from_z or len(parts[p.obj]) < 3:
            return parts
        pos, _, up = parts[p.obj][:3]
        up = np.asarray(up, dtype=np.float64)
        out = dict(parts)
        out[p.obj] = (pos, math.atan2(up[1], up[0]), np.array([0.0, 0.0, 1.0]))
        return out

    def _tip_goal(self, parts: dict) -> tuple[np.ndarray, float, float]:
        """Laying a standing bar down: push its top away from the base (radial), closed fingers across the push."""
        p, prm, ph = self.plan, self.params, self.phase
        pos = np.asarray(parts[p.obj][0], dtype=np.float64)
        t = self._tip
        if t is None or ph == "approach":
            d = pos[:2] / max(float(np.linalg.norm(pos[:2])), 1e-9)
            back = pos[:2] - d * (p.part_size_xy[0] / 2 + prm.push_standoff + prm.pusher_half)
            self._tip = t = {"d": d, "back": back, "yaw": math.atan2(d[1], d[0]) + math.pi / 2}
        if ph == "approach":
            return np.array([*t["back"], p.approach_z]), prm.gripper_closed, t["yaw"]
        if ph == "push_down":
            return np.array([*t["back"], p.push_z]), prm.gripper_closed, t["yaw"]
        if ph == "tip":
            return np.array([*(t["back"] + t["d"] * (prm.push_standoff + p.tip_travel)), p.push_z]), prm.gripper_closed, t["yaw"]
        if ph == "push_back":
            t.setdefault("end", self._tcp_now[:2] - t["d"] * 0.02)
            return np.array([*t["end"], p.push_z]), prm.gripper_closed, t["yaw"]
        return np.array([*t.get("end", self._tcp_now[:2]), p.retreat_z]), prm.gripper_closed, t["yaw"]

    def _grasp_yaw(self, parts: dict) -> float:
        """Closing-axis yaw for the grasp. The part's symmetry gives several equivalent yaws: take the one closest
        to the arm's bearing (direction of the part seen from the base), i.e. the smallest wrist roll. Taking the
        one closest to 0 needed ~60 deg of roll for an upright part at -30 deg bearing turned +35 deg, and the IK
        stalled ~1 cm off target (the TCP is off the roll axis): 3/31 approach timeouts (P3.3)."""
        p = self.plan
        b = bearing(parts[p.obj][0])
        best = b + wrap(parts[p.obj][1] + p.grip_yaw - b, p.symmetry)
        # near-tie (closing axis about half a symmetry period off the bearing, e.g. a bar lying along the arm): the
        # equivalent yaw on the other side can be ~180 deg of wrist roll away from where the gripper is; the IK then
        # turns the short way and stops on the roll limit (Isaac 2026-11-26: 77 vs -103 deg, 0.6 deg apart, roll
        # stuck at 160 deg). Then (only when the default is > 135 deg of roll from the current command) take, among
        # the near-tied ones, the one closest to the current command.
        if abs(wrap(best - self._yaw, 2 * math.pi)) <= math.radians(135.0):
            return best
        tie = abs(best - b) + math.radians(self.params.yaw_tie_deg)
        near = [c for c in (best - p.symmetry, best, best + p.symmetry) if abs(c - b) <= tie]
        return min(near, key=lambda c: abs(wrap(c - self._yaw, 2 * math.pi)))

    def _bottom_xy(self, parts: dict) -> np.ndarray:
        """xy of the centre of the part's bottom face (parts[obj][2], if given, = world direction of its local z)."""
        p = self.plan
        pos = np.asarray(parts[p.obj][0], dtype=np.float64)
        if len(parts[p.obj]) < 3:
            return pos[:2]
        return pos[:2] - np.asarray(parts[p.obj][2], dtype=np.float64)[:2] * p.half_height

    def _support_top(self, parts: dict) -> float:
        p = self.plan
        if p.support is None:
            return 0.0
        sp = next(q for q in self.plans if q.obj == p.support)
        return float(parts[p.support][0][2]) + sp.half_height

    def _make_place(self, parts: dict) -> dict:
        p, g, prm = self.plan, self._grasp, self.params
        if p.insert:
            s_pos, s_yaw = parts[p.support][:2]
            xy = np.asarray(s_pos[:2], dtype=np.float64) + rot2(s_yaw, p.target_xy)
            top = float(s_pos[2]) + p.support_height / 2
            grip = p.grasp_z + prm.grasp_dz            # TCP above the peg bottom
            first = p.first_depth if p.press else p.hole_depth
            return {"xy": xy, "top": top, "yaw": g["yaw"],   # round peg: no turn in transport
                    "lift": max(prm.lift_min, top + grip + p.lift_clear) + prm.lift_dz,
                    "align_z": top + prm.align_height + grip,
                    "z": top - first + 0.001 + grip,
                    "bottom_target": top - first,
                    "final_bottom": top - p.hole_depth,
                    "retreat": p.retreat_z + prm.retreat_dz}
        if p.into:
            s_pos, s_yaw = parts[p.support][:2]
            xy = np.asarray(s_pos[:2], dtype=np.float64) + rot2(s_yaw, p.target_xy)
            part_yaw = s_yaw + p.target_yaw
        elif p.support is None:
            xy, part_yaw = np.asarray(p.target_xy, dtype=np.float64), p.target_yaw
        else:
            s_pos, s_yaw = parts[p.support][:2]
            xy = np.asarray(s_pos[:2], dtype=np.float64) + rot2(s_yaw, p.target_xy)
            part_yaw = s_yaw + p.target_yaw
        # among the equivalent final yaws (part symmetry) reachable by turning the gripper at most 90 deg, the one
        # closest to the arm's bearing at the target (small wrist roll). Without the 90 deg limit the lying bar
        # (180 deg symmetry) was often turned half a turn in transport, up to the wrist roll limit (P3.3).
        b = math.atan2(xy[1], xy[0])
        t0 = wrap(part_yaw - g["part_yaw"], p.symmetry)
        turns = [t0 + k * p.symmetry for k in range(-4, 5) if abs(t0 + k * p.symmetry) <= math.pi / 2 + 1e-9]
        turn = min(turns, key=lambda tr: abs(wrap(g["yaw"] + tr - b, 2 * math.pi)))
        if p.into:   # place on the cavity floor, carried over the walls (support top)
            wall_top = float(parts[p.support][0][2]) + p.support_height / 2
            top, clear_top = wall_top - p.floor_depth, wall_top
        else:
            top = clear_top = self._support_top(parts)
        tcp_z = top + p.grasp_z + prm.grasp_dz + prm.place_drop
        lift = max(prm.lift_min, clear_top + p.grasp_z + prm.grasp_dz + p.lift_clear,
                   g["bottom"] + p.grasp_z + prm.grasp_dz + p.lift_clear + p.pick_clear) + prm.lift_dz
        return {"xy": xy, "z": tcp_z, "lift": lift, "yaw": g["yaw"] + turn, "retreat": p.retreat_z + prm.retreat_dz}

    def _make_rel(self) -> dict:
        """Release point = where the TCP was sent; clearance = away from the fixed finger (gripper -x: the fixed
        finger is on the -x side of the part); slide = in the fingers' plane, toward the robot base."""
        pl, p, prm = self._place, self.plan, self.params
        xy = self._cmd[:2].copy()
        closing = np.array([math.cos(pl["yaw"]), math.sin(pl["yaw"])])
        clear_xy = xy - prm.clear_dist * closing if p.slide > 0 else xy
        u = np.array([-closing[1], closing[0]])
        if float(u @ xy) > 0:
            u = -u
        return {"xy": xy, "clear_xy": clear_xy, "out_xy": clear_xy + p.slide * u}

    def _push_geometry(self, parts: dict) -> dict:
        """Push direction d (into the face), the face line, and how far the part still is from it (measured)."""
        p = self.plan
        s_pos, s_yaw = parts[p.support][:2]
        n = rot2(s_yaw, p.face_normal)
        d = -n
        face_pt = np.asarray(s_pos[:2], dtype=np.float64) + n * p.face_offset
        pos, yaw = np.asarray(parts[p.obj][0][:2], dtype=np.float64), parts[p.obj][1]
        rel = yaw - math.atan2(d[1], d[0])
        half = abs(math.cos(rel)) * p.part_size_xy[0] / 2 + abs(math.sin(rel)) * p.part_size_xy[1] / 2
        gap = float((face_pt - pos) @ n * -1.0) - half      # part centre to face along -n, minus its half depth
        mis = abs(((yaw - s_yaw) + math.pi / 4) % (math.pi / 2) - math.pi / 4)   # off parallel to the face (rad)
        return {"d": d, "n": n, "half": half, "gap": gap, "pos": pos, "misalign": mis,
                "yaw": math.atan2(d[1], d[0]) + math.pi / 2}   # closing axis across the push: fingers form a bar

    def _flip_goal(self, parts: dict):
        """(goal, gripper, yaw, approach) of the turn-over phases (approach None = straight down)."""
        p, prm, ph = self.plan, self.params, self.phase
        pos = np.asarray(parts[p.obj][0], dtype=np.float64)
        f = self._flip
        if ph == "approach" or ph == "descend" or ph == "close":
            if f is None or ph == "approach":
                # grasp near the OUTER end (farther from the base): it is the end that stays up once turned
                yaw = parts[p.obj][1]
                axis = np.array([math.cos(yaw), math.sin(yaw)])
                if float(axis @ pos[:2]) < 0:
                    axis = -axis
                gxy = pos[:2] + axis * (p.bar_length / 2 - p.grasp_from_end)
                up0 = float(np.asarray(parts[p.obj][2])[2]) if len(parts[p.obj]) > 2 else 1.0
                self._flip = f = {"gxy": gxy, "yaw": yaw + math.pi / 2, "bottom": pos[2] - p.half_height,
                                  "z0": 1.0 if up0 >= 0 else -1.0}   # which way the bar's local z pointed (lying)
            z = f["bottom"] + (p.approach_z if ph == "approach" else p.grasp_z + prm.grasp_dz)
            grip = prm.gripper_open if ph != "close" else prm.gripper_closed
            return np.array([*f["gxy"], z]), grip, f["yaw"], None
        tcp = self._tcp_now
        goal_xy = np.asarray(p.target_xy, dtype=np.float64)
        if ph == "lift":   # up, turning the bar to lie along the arm
            b = math.atan2(f["gxy"][1], f["gxy"][0])
            return np.array([*f["gxy"], p.flip_height]), prm.gripper_closed, b + math.pi / 2, None
        # from here on: at the goal, along its bearing (fixed, so the yaw and the pitch axis do not wander)
        b = math.atan2(goal_xy[1], goal_xy[0])
        radial = np.array([math.cos(b), math.sin(b), 0.0])
        across = b + math.pi / 2                                       # closing axis across the arm (= pitch axis)
        if ph == "flip_carry":   # carried still lying, gripper vertical (a horizontal gripper reaches far less)
            return np.array([*goal_xy, p.flip_height]), prm.gripper_closed, across, None
        def pitched(s):   # approach axis turned by s * 90 deg from straight down toward the radial
            return np.array([0.0, 0.0, -1.0]) * math.cos(s * math.pi / 2) + radial * math.sin(s * math.pi / 2)

        if ph == "pitch":        # above the goal, turn the gripper forward: the bar swings down, upright
            s = min(1.0, self.t_phase / prm.pitch_time)
            return np.array([*goal_xy, p.flip_height]), prm.gripper_closed, across, pitched(s)
        bottom = pos[2] - p.bar_length / 2
        if ph == "flip_lower":
            # the bar hangs a little off the TCP: offset frozen once turned. Closed loop on the bar's tilt: the arm
            # lags the commanded pitch and the bar pivots in the fingers, so it overshoots upright while lowered
            # (Isaac, 2026-11-26: up to 30 deg past): the commanded pitch backs off while the bar's former top
            # points down, and goes on while it still points up
            hold = f.setdefault("hold", tcp[:2] - pos[:2])
            up = float(np.asarray(parts[p.obj][2])[2]) * f["z0"] if len(parts[p.obj]) > 2 else 0.0
            f["s"] = min(1.0, max(prm.flip_s_min, f.get("s", 1.0) + prm.flip_level_gain * up * self._dt))
            # its foot stays flip_hover above the table until it is level: touching the table tilted, it stays wedged
            # (Isaac 2026-11-26, 80 mm bar: stuck 20 deg past upright); held free, it can swing level in the fingers
            level = abs(float(np.asarray(parts[p.obj][2])[2])) < math.sin(math.radians(prm.flip_level_deg))                 if len(parts[p.obj]) > 2 else True
            foot = 0.002 if level else prm.flip_hover
            return np.array([*(goal_xy + hold), tcp[2] - (bottom - foot)]), prm.gripper_closed, across, pitched(f["s"])
        a = pitched(f.get("s", 1.0))
        if ph == "release":
            f.setdefault("rel", tcp.copy())
            return f["rel"].copy(), prm.gripper_open, across, a
        if ph == "flip_back":    # short: pulled further back, the horizontal gripper leaves its envelope
            f.setdefault("back", f["rel"] - radial * prm.flip_back_dist)
            return f["back"].copy(), prm.gripper_open, across, a
        xy = f.get("back", tcp)[:2]
        return np.array([*xy, p.retreat_z]), prm.gripper_open, across, a

    def _goal(self, parts: dict) -> tuple[np.ndarray, float, float]:
        p, prm = self.plan, self.params
        if p.tip:
            return self._tip_goal(parts)
        if p.flip:
            g, grip, yaw, a = self._flip_goal(parts)
            self._approach = a
            return g, grip, yaw
        if p.push:
            geo = self._push_geometry(parts)
            if self._push is None:
                self._push = {"yaw": geo["yaw"]}
            yaw = self._push["yaw"]
            ph = self.phase
            back = geo["pos"] - geo["d"] * (geo["half"] + prm.push_standoff + prm.pusher_half)
            if ph == "approach":
                return np.array([*back, p.approach_z]), prm.gripper_closed, yaw
            if ph == "push_down":
                self._push["back"] = back
                return np.array([*back, p.push_z]), prm.gripper_closed, yaw
            if ph == "push":
                # straight toward the face through the part's centre (lateral error fed back), up to the contact
                t = np.array([-geo["d"][1], geo["d"][0]])
                lat = float((geo["pos"] - self._tcp_now[:2]) @ t)
                ahead = max(geo["gap"], 0.0) + prm.push_standoff + 0.003
                xy = self._tcp_now[:2] + geo["d"] * ahead + t * 0.5 * lat
                return np.array([*xy, p.push_z]), prm.gripper_closed, yaw
            if ph == "push_back":
                if "end" not in self._push:
                    self._push["end"] = self._tcp_now[:2] - geo["d"] * 0.02
                return np.array([*self._push["end"], p.push_z]), prm.gripper_closed, yaw
            xy = self._push.get("end", self._tcp_now[:2])
            return np.array([*xy, p.retreat_z]), prm.gripper_closed, yaw
        pos = np.asarray(parts[p.obj][0], dtype=np.float64)
        off = np.asarray(prm.grasp_offset_xy, dtype=np.float64)
        bottom = pos[2] - p.half_height
        ph = self.phase
        if ph == "approach":
            return np.array([*(pos[:2] + off), bottom + p.approach_z + prm.approach_dz]), prm.gripper_open, self._yaw
        g = self._grasp
        if ph == "descend":
            return np.array([*g["xy"], g["bottom"] + p.grasp_z + prm.grasp_dz]), prm.gripper_open, g["yaw"]
        if ph == "close":
            return np.array([*g["xy"], g["bottom"] + p.grasp_z + prm.grasp_dz]), prm.gripper_closed, g["yaw"]
        if ph == "lift":
            return np.array([*g["xy"], self._place["lift"]]), prm.gripper_closed, g["yaw"]
        pl = self._place
        # carried part: aim its BOTTOM at the target, not the TCP (it sits a few mm off-centre in the fingers)
        carry_xy = pl["xy"] + (self._hold_off if self._hold_off is not None else 0.0)
        if ph in ("align", "insert"):
            aim = carry_xy + (self._corr if self._corr is not None else 0.0)
            if ph == "insert" and self._stall is not None:
                aim = aim + self._stall["offset"]
            if ph == "align":
                return np.array([*aim, pl["align_z"]]), prm.gripper_closed, pl["yaw"]
            # insert: aim the MEASURED peg bottom at the hole bottom (+1 mm) with the grip as it is now (it may have
            # slipped), never more than insert_push below the current TCP
            bottom_now = float(parts[p.obj][0][2]) - p.half_height
            grip_now = float(self._tcp_now[2]) - bottom_now
            z = max(pl["bottom_target"] + 0.001 + grip_now, float(self._tcp_now[2]) - prm.insert_push)
            return np.array([*aim, z]), prm.gripper_closed, pl["yaw"]
        if ph == "transport":
            return np.array([*carry_xy, pl["lift"]]), prm.gripper_closed, pl["yaw"]
        if ph == "lower":
            return np.array([*carry_xy, pl["z"]]), prm.gripper_closed, pl["yaw"]
        r = self._rel
        open_ = prm.gripper_open if p.into else prm.gripper_release   # in a bin: no wider than the grasp approach
        if ph == "release":
            return np.array([*r["xy"], pl["z"]]), open_, pl["yaw"]
        if ph == "clear":
            return np.array([*r["clear_xy"], pl["z"]]), prm.gripper_release, pl["yaw"]
        if ph == "slide":
            return np.array([*r["out_xy"], pl["z"]]), prm.gripper_release, pl["yaw"]
        if ph in ("press_up", "press_close", "press"):
            # heights FROZEN when the release ends (a part dragged up by the fingers must not be chased upward)
            if self._press_xy is None:
                axis = np.array([math.cos(pl["yaw"]), math.sin(pl["yaw"])])
                self._press_xy = np.asarray(parts[p.obj][0][:2], dtype=np.float64) + p.press_offset * axis
                self._press_top = float(parts[p.obj][0][2]) + p.half_height
            if ph == "press_up":       # straight up, open, fingertips clear of the part's top
                return np.array([*r["xy"], self._press_top + FINGERTIP_BELOW_TCP + 0.012]), prm.gripper_release, pl["yaw"]
            if ph == "press_close":    # over the part, close the fingers in the air
                return np.array([*self._press_xy, self._press_top + FINGERTIP_BELOW_TCP + 0.012]), prm.gripper_closed, pl["yaw"]
            final_top = pl["final_bottom"] + p.height
            z = max(final_top + FINGERTIP_BELOW_TCP - 0.001, float(self._tcp_now[2]) - prm.insert_push,
                    pl["top"] + FINGERTIP_BELOW_TCP + 0.001)       # fingertips never below the support top
            return np.array([*self._press_xy, z]), prm.gripper_closed, pl["yaw"]
        if ph in ("retreat", "done"):
            xy = self._press_xy if (p.press and self._press_xy is not None) else r["out_xy"]
            return np.array([*xy, pl["retreat"]]), (prm.gripper_closed if p.press else open_), pl["yaw"]
        raise ValueError(ph)

    # ---------------------------------------------------------------- control
    def _set_phase(self, phase: str) -> None:
        self.phase, self.t_phase = phase, 0.0

    def _update_insertion(self, parts: dict, dt: float) -> None:
        """Closed loop on the MEASURED peg bottom: integrate the xy error to the hole axis into the TCP aim (the IK and
        the soft grip leave a few mm of error); while inserting, if the peg stops going down above the entry (stalled
        on the chamfer or the top face), add a growing spiral to the aim until it drops in."""
        p, prm, pl = self.plan, self.params, self._place
        err = pl["xy"] - self._bottom_xy(parts)
        gain = prm.align_gain if self.phase == "align" else 0.5 * prm.align_gain
        corr = (self._corr if self._corr is not None else np.zeros(2)) + gain * err
        n = float(np.linalg.norm(corr))
        self._corr = corr if n <= prm.align_corr_max else corr * prm.align_corr_max / n
        if self.phase != "insert":
            return
        bottom = float(parts[p.obj][0][2]) - p.half_height
        st = self._stall or {"best": bottom, "t": 0.0, "angle": 0.0, "radius": 0.0, "offset": np.zeros(2), "spiral_s": 0.0}
        if bottom < st["best"] - 0.0005:
            st["best"], st["t"] = bottom, 0.0
        else:
            st["t"] += dt
        if st["t"] > prm.stall_time and bottom > pl["top"] - 0.002:   # stuck above the entry: spiral search
            st["angle"] += 2 * math.pi * dt                          # one turn per second
            st["radius"] = min(prm.align_corr_max, st["radius"] + prm.spiral_step * dt)
            st["offset"] = st["radius"] * np.array([math.cos(st["angle"]), math.sin(st["angle"])])
            st["spiral_s"] += dt
        self._stall = st

    def _step_ready(self, tcp_pos, arm_q, dt) -> ExpertCommand:
        prm = self.params
        ready = np.radians(READY_POSE_DEG)
        if self._q_cmd is None:
            self._q_cmd = np.asarray(arm_q if arm_q is not None else ready, dtype=np.float64).copy()
        self._q_cmd = self._q_cmd + np.clip(ready - self._q_cmd, -prm.joint_speed * dt, prm.joint_speed * dt)
        self.t_phase += dt
        q_now = self._q_cmd if arm_q is None else np.asarray(arm_q, dtype=np.float64)
        cmd = ExpertCommand(tcp_goal=tcp_pos.copy(), yaw=self._yaw, gripper=prm.gripper_open, phase="ready",
                            joint_goal=self._q_cmd.copy())
        if np.max(np.abs(ready - q_now)) < math.radians(prm.ready_tol_deg):
            self._set_phase("approach")
            self._cmd = tcp_pos.copy()
        elif self.t_phase > prm.phase_timeout:
            self.failed, self.failure_reason = True, "timeout in phase 'ready'"
        return cmd

    def step(self, tcp_pos, parts: dict, dt: float, arm_q=None) -> ExpertCommand:
        """``parts``: {obj: (centre position (3,) env frame, yaw rad[, world direction of the part's local z (3,)])}
        measured now. With the direction, the carried part's bottom (not its centre) is aimed at the target."""
        tcp_pos = np.asarray(tcp_pos, dtype=np.float64)
        self._tcp_now, self._dt = tcp_pos, dt
        if self.phase == "ready":
            return self._step_ready(tcp_pos, arm_q, dt)
        parts = self._seen(parts)
        p, prm = self.plan, self.params
        if self.phase == "approach" and not p.push and not p.flip and not p.tip:
            self._yaw = self._grasp_yaw(parts)   # follow the part until the descent starts
        if self.phase == "descend" and self._grasp is None and not p.push and not p.flip:
            pos = np.asarray(parts[p.obj][0], dtype=np.float64)
            self._grasp = {"xy": pos[:2] + np.asarray(prm.grasp_offset_xy), "bottom": pos[2] - p.half_height,
                           "part_yaw": parts[p.obj][1], "yaw": self._yaw}
            self._place = self._make_place(parts)  # lift height needs the support; refreshed at transport
        if self.phase == "transport" and self.t_phase == 0.0:
            self._place = self._make_place(parts)
        if self.phase in ("lift", "transport") and not p.flip:   # the part's offset in the grip (frozen during 'lower')
            off = tcp_pos[:2] - self._bottom_xy(parts)
            self._hold_off = off if self._hold_off is None else 0.8 * self._hold_off + 0.2 * off
        if self.phase in ("align", "insert") and p.insert:
            self._update_insertion(parts, dt)
        if self.phase == "release" and self._rel is None and not p.flip:
            self._rel = self._make_rel()

        goal, grip, yaw = self._goal(parts)
        self.last_goal = goal
        delta = goal - self._cmd
        dist = float(np.linalg.norm(delta))
        max_step = {"slide": prm.slide_speed, "clear": prm.clear_speed, "insert": prm.insert_speed,
                    "push": prm.push_speed, "push_back": prm.push_speed,
                    "tip": prm.push_speed}.get(self.phase, prm.speed) * dt
        self._cmd = goal.copy() if dist <= max_step else self._cmd + delta / dist * max_step
        self.t_phase += dt
        tol = prm.descend_tol if self.phase == "descend" else prm.reach_tol
        reached = dist <= max_step and float(np.linalg.norm(goal - tcp_pos)) < tol
        if p.insert and self.phase == "align":     # on the axis (measured peg bottom) and at the entry height
            err = float(np.linalg.norm(self._place["xy"] - self._bottom_xy(parts)))
            reached = err < prm.align_tol and abs(float(goal[2] - tcp_pos[2])) < 0.003
        elif p.push and self.phase == "push":         # the part is against the face AND flat on it (measured)
            geo = self._push_geometry(parts)
            touching = geo["gap"] < prm.push_done_gap
            flat = geo["misalign"] < math.radians(prm.push_align_deg)
            st = self._push.setdefault("stall", {"t": 0.0, "mis": geo["misalign"]})
            if touching and abs(geo["misalign"] - st["mis"]) < math.radians(0.2):
                st["t"] += dt
            else:
                st["t"], st["mis"] = 0.0, geo["misalign"]
            reached = touching and (flat or st["t"] > prm.push_stall_time)
        elif p.press and self.phase == "press_close":
            reached = reached and self.t_phase >= prm.close_time
        elif p.press and self.phase == "press":     # pushed to the hole bottom (measured)
            bottom = float(parts[p.obj][0][2]) - p.half_height
            reached = bottom < self._place["final_bottom"] + prm.insert_done_above_bottom
        elif p.insert and self.phase == "insert":   # deep enough, ON the hole axis and upright (measured): a part
            bottom = float(parts[p.obj][0][2]) - p.half_height        # that fell off the support is low too
            off_axis = float(np.linalg.norm(self._place["xy"] - self._bottom_xy(parts)))
            up = parts[p.obj][2][2] if len(parts[p.obj]) > 2 else 1.0
            reached = (bottom < self._place["bottom_target"] + prm.insert_done_above_bottom
                       and off_axis < prm.align_corr_max and up > math.cos(math.radians(15.0)))
            if bottom < self._place["top"] - 0.01 and (off_axis > 0.02 or up < math.cos(math.radians(45.0))):
                self.failed, self.failure_reason = True, f"step {self.step_index}: part lost during the insertion"

        if p.flip and self.phase == "lift" and reached:   # missed grasp: the bar did not come up
            if float(parts[p.obj][0][2]) - p.half_height - self._flip["bottom"] < prm.lift_check:
                self.failed, self.failure_reason = True, f"step {self.step_index}: grasp missed (turn-over)"
        if p.flip and self.phase == "pitch":   # turned: the bar's former top (local z) no longer points up
            # (an overshoot past upright is fine here: flip_lower levels it in closed loop)
            reached = (self.t_phase >= prm.pitch_time
                       and float(parts[p.obj][2][2]) * self._flip["z0"] < 0.3)
        elif p.flip and self.phase == "flip_lower":   # down AND level (released tilted 15 deg, it may fall)
            reached = (float(parts[p.obj][0][2]) - p.bar_length / 2 < 0.004
                       and abs(float(parts[p.obj][2][2])) < math.sin(math.radians(prm.flip_level_deg)))
        elif p.flip and self.phase == "flip_back":
            reached = reached or self.t_phase >= prm.flip_back_time
        elif p.tip and self.phase == "tip":         # past its balance angle: it falls by itself (measured)
            up = float(parts[p.obj][2][2]) if len(parts[p.obj]) > 2 else 1.0
            balance = math.degrees(math.atan2(p.part_size_xy[0], p.height))   # it falls by itself past this
            reached = up < math.cos(math.radians(max(prm.tip_done_deg, balance + prm.tip_margin_deg)))
        if self.phase == "lift" and reached and not p.flip:
            bottom = float(parts[p.obj][0][2]) - p.half_height
            if bottom - self._grasp["bottom"] < prm.lift_check:   # missed grasp: reopen and start the step over
                if self.regrasps >= prm.max_regrasps:
                    self.failed, self.failure_reason = True, f"step {self.step_index}: grasp missed too many times"
                else:
                    self.regrasps += 1
                    self._grasp = self._place = self._hold_off = None
                    self._set_phase("approach")
                reached = False
        phase_now = self.phase
        if self.phase == "close":
            if self.t_phase >= prm.close_time:
                self._set_phase("lift")
        elif self.phase == "release":
            if self.t_phase >= prm.release_time:
                self._set_phase("clear" if p.slide > 0 else ("press_up" if p.press else ("flip_back" if p.flip else "retreat")))
        elif self.phase == "retreat" and reached:
            if self.step_index + 1 < len(self.plans):
                self.step_index += 1
                self._grasp = self._place = self._hold_off = self._rel = None
                self._push = self._flip = self._tip = None
                self._set_phase("approach")
                self._yaw = yaw
            else:
                self._set_phase("done")
        elif self.phase not in ("done", "retreat") and reached:
            seq = TIP_SEQUENCE if p.tip else FLIP_SEQUENCE if p.flip else (PUSH_SEQUENCE if p.push else (
                (INSERT_PRESS_SEQUENCE if p.press else INSERT_SEQUENCE) if p.insert else PICK_SEQUENCE))
            self._set_phase(seq[seq.index(self.phase) + 1])
        if self.phase != "done" and self.t_phase > prm.phase_timeout:
            self.failed, self.failure_reason = True, f"step {self.step_index}: timeout in phase '{self.phase}'"
        tilt = TILT_WEIGHT_HIGH if phase_now in VERTICAL_PHASES else TILT_WEIGHT_LOW
        approach = self._approach if p.flip else None
        if approach is not None:
            tilt = prm.flip_tilt_weight
        return ExpertCommand(tcp_goal=self._cmd.copy(), yaw=yaw, gripper=grip, phase=phase_now, tilt_weight=tilt,
                             approach=None if approach is None else np.asarray(approach, dtype=np.float64).copy())
