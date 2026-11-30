"""TaskSpec — robot-independent description of a demonstrated task (contract between the video half and the
robot half of architecture C, ADR-001).

Plain dataclasses + JSON (stdlib only) so the same file is read in .venv-learn, .venv-perception and
isaacsim-env (where nothing is installed). Hand-editable: a wrong extraction is fixed by editing the JSON,
then ``TaskSpec.load`` re-validates it.

Frame: the table frame of the TPV calibration (origin front-right corner, x back, y left, z up), metres,
degrees. Goals are stored twice: the absolute pose seen in the demo, and the relation that generalises
(e.g. "upright on top of profile_short, offset (dx, dy) in its frame") — P3 randomises scenes and keeps relations.

Posture of a part (its bounding box, sizes L >= M >= S): "lying" = shortest size vertical, "upright" = longest size
vertical, "on_edge" = middle size vertical, "unknown" = the video does not tell which face is down (e.g. a near-cube
seen from one camera). Schema 0.2 added "on_edge" and "unknown"; a 0.1 file is still read (subset of 0.2).

Schema 0.3 (2026-11-26, insertion gesture) adds, all optional so 0.1 / 0.2 files still read:
  * object ``shape`` "cylinder" (``size_m`` = its bounding box: two equal sizes = the diameter, the third = its axis);
  * object ``fixture`` = true: a part fixed in the cell (clamped), never moved by a step; it may still start at a
    different place in each episode;
  * object ``holes``: vertical holes in the part's TOP face as it rests in its initial posture (position in the
    part's frame: x along its length, y across, origin at its centre; diameter, depth, entry chamfer);
  * relation ``inserted_in``: the step's part ends inserted in hole ``hole`` of part ``ref`` (a fixture, or a part
    placed by an earlier step); the goal pose is the demonstrated pose of the inserted part;
  * object ``cavities``: open-top rectangular cavities in the part's top face (a bin, a tray pocket): position in the
    part's frame, inner size, depth; relation ``placed_in`` + ``cavity``: the step's part ends resting on the floor of
    that cavity (2026-11-26, "déposer dans un bac");
  * object ``start_on`` {ref, cavity, offset_xy_m}: the part starts resting ON a fixture (its top face) or IN one of
    its cavities (a rack slot), at an offset in the fixture's frame (2026-11-26, "prendre sur un support");
  * relation ``pushed_against`` + ``face`` ("+x", "-x", "+y", "-y" of the ref part's frame): the step's part ends on
    the table, pushed flat against that face (2026-11-26, "pousser contre une butée").
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

SCHEMA_VERSION = "0.3"
READABLE_VERSIONS = ("0.1", "0.2", "0.3")
SHAPES = ("box", "cylinder")
RELATIONS = ("on_table", "on_top_of", "inserted_in", "placed_in", "pushed_against")
FACES = ("+x", "-x", "+y", "-y")
POSTURES = ("lying", "on_edge", "upright", "unknown")
PHASES = ("reach", "grasp", "transport", "place", "release", "retreat")


class TaskSpecError(ValueError):
    pass


@dataclass
class Pose:
    x: float
    y: float
    yaw_deg: float
    posture: str            # one of POSTURES
    z_base: float = 0.0     # height of the part's base above the table

    def validate(self, where: str) -> None:
        if self.posture not in POSTURES:
            raise TaskSpecError(f"{where}: posture must be one of {POSTURES}, got {self.posture!r}")
        if self.z_base < 0:
            raise TaskSpecError(f"{where}: z_base < 0")


@dataclass
class Hole:
    id: str
    xy_m: list[float]           # hole axis in the part's frame (x along its length, y across, origin at its centre)
    diameter_m: float
    depth_m: float
    chamfer_m: float = 0.0      # 45 deg entry chamfer (radial size)

    def validate(self, where: str) -> None:
        if len(self.xy_m) != 2:
            raise TaskSpecError(f"{where}: xy_m must be [x, y]")
        if self.diameter_m <= 0 or self.depth_m <= 0 or self.chamfer_m < 0:
            raise TaskSpecError(f"{where}: diameter_m and depth_m must be > 0, chamfer_m >= 0")


@dataclass
class Cavity:
    id: str
    xy_m: list[float]           # cavity centre in the part's frame (x along its length, y across)
    size_m: list[float]         # inner size [along x, along y] of the part's frame
    depth_m: float              # from the part's top face down to the cavity floor

    def validate(self, where: str) -> None:
        if len(self.xy_m) != 2 or len(self.size_m) != 2 or min(self.size_m) <= 0 or self.depth_m <= 0:
            raise TaskSpecError(f"{where}: xy_m [x, y], size_m [x, y] > 0 and depth_m > 0 are required")


@dataclass
class StartOn:
    ref: str                    # the fixture the part starts on
    cavity: str | None = None   # None: on its top face; else: in this cavity (on its floor)
    offset_xy_m: list[float] = field(default_factory=lambda: [0.0, 0.0])   # in the fixture's frame (cavity centre if any)


@dataclass
class ObjectSpec:
    id: str
    shape: str                  # one of SHAPES; "box" = bounding box of the part
    size_m: list[float]         # [length, width, height] of the part, length = longest
    mass_kg: float
    initial: Pose
    description: str = ""
    fixture: bool = False       # fixed in the cell (clamped), never moved by a step
    holes: list[Hole] = field(default_factory=list)   # vertical holes in its top face
    cavities: list[Cavity] = field(default_factory=list)   # open-top cavities in its top face (bins, pockets)
    start_on: StartOn | None = None   # starts resting on / in a fixture instead of the table

    def validate(self) -> None:
        if self.shape not in SHAPES:
            raise TaskSpecError(f"object {self.id}: shape must be one of {SHAPES}, got {self.shape!r}")
        if len(self.size_m) != 3 or min(self.size_m) <= 0:
            raise TaskSpecError(f"object {self.id}: size_m must be 3 positive numbers")
        if self.shape == "cylinder" and len({round(v, 9) for v in self.size_m}) > 2:
            raise TaskSpecError(f"object {self.id}: a cylinder needs two equal sizes (its diameter) in size_m")
        if len({h.id for h in self.holes}) != len(self.holes):
            raise TaskSpecError(f"object {self.id}: hole ids must be unique")
        for h in self.holes:
            h.validate(f"object {self.id} hole {h.id}")
        if len({c.id for c in self.cavities}) != len(self.cavities):
            raise TaskSpecError(f"object {self.id}: cavity ids must be unique")
        for c in self.cavities:
            c.validate(f"object {self.id} cavity {c.id}")
        if self.mass_kg <= 0:
            raise TaskSpecError(f"object {self.id}: mass_kg must be > 0")
        self.initial.validate(f"object {self.id} initial")


@dataclass
class Relation:
    type: str                   # one of RELATIONS
    ref: str | None = None      # object id for on_top_of / inserted_in
    offset_xy_m: list[float] | None = None   # centre offset in the ref object's frame (x along its length)
    yaw_rel_deg: float | None = None         # yaw relative to the ref object
    hole: str | None = None     # inserted_in: hole id of the ref object
    cavity: str | None = None   # placed_in: cavity id of the ref object
    face: str | None = None     # pushed_against: face of the ref object (one of FACES, in its frame)


@dataclass
class Goal:
    pose: Pose                  # absolute, as demonstrated
    relation: Relation
    tolerance_xy_m: float = 0.02
    tolerance_yaw_deg: float = 15.0


@dataclass
class Phase:
    name: str                   # one of PHASES
    t: list[float]              # [start, end] seconds in the synced clips


@dataclass
class Step:
    index: int
    object: str
    hand: str                   # "left" | "right" | "unknown" (the demonstrator's hand)
    hand_confidence: float
    t_grasp: float
    t_release: float
    phases: list[Phase]
    goal: Goal


@dataclass
class TaskSpec:
    task_id: str
    instruction: dict[str, str]                 # {"fr": ..., "en": ...}
    frame: str
    objects: list[ObjectSpec]
    steps: list[Step]
    success: list[str]                          # human-readable criteria derived from the goals
    signals: dict[str, list[float] | None] = field(default_factory=dict)  # demonstrator start/end gestures
    source: dict = field(default_factory=dict)  # provenance (pair, files, calibration, versions)
    schema_version: str = SCHEMA_VERSION

    # ---------- validation ----------
    def validate(self) -> "TaskSpec":
        if self.schema_version not in READABLE_VERSIONS:
            raise TaskSpecError(f"schema_version {self.schema_version} not in {READABLE_VERSIONS}")
        if not self.instruction.get("en"):
            raise TaskSpecError("instruction['en'] is required (text prompt of language-conditioned policies)")
        ids = [o.id for o in self.objects]
        if len(set(ids)) != len(ids):
            raise TaskSpecError("object ids must be unique")
        for o in self.objects:
            o.validate()
        if [s.index for s in self.steps] != list(range(len(self.steps))):
            raise TaskSpecError("steps must be indexed 0..n-1 in order")
        placed: set[str] = set()
        by_id = {o.id: o for o in self.objects}
        moved = {s.object for s in self.steps}
        for o in self.objects:
            if o.fixture and o.id in moved:
                raise TaskSpecError(f"object {o.id}: a fixture cannot be moved by a step")
            if o.start_on is not None:
                ref = by_id.get(o.start_on.ref)
                if ref is None or not ref.fixture:
                    raise TaskSpecError(f"object {o.id}: start_on must refer to a fixture (got {o.start_on.ref!r})")
                if o.start_on.cavity is not None and o.start_on.cavity not in {c.id for c in ref.cavities}:
                    raise TaskSpecError(f"object {o.id}: start_on cavity {o.start_on.cavity!r} is not a cavity of {ref.id}")
        prev_release = -1e9
        for s in self.steps:
            w = f"step {s.index}"
            if s.object not in ids:
                raise TaskSpecError(f"{w}: unknown object {s.object!r}")
            if s.hand not in ("left", "right", "unknown") or not 0 <= s.hand_confidence <= 1:
                raise TaskSpecError(f"{w}: bad hand / hand_confidence")
            if not s.t_grasp < s.t_release:
                raise TaskSpecError(f"{w}: t_grasp must be < t_release")
            if s.t_grasp < prev_release - 1e-6:
                raise TaskSpecError(f"{w}: starts before the previous step's release")
            prev_release = s.t_release
            last = -1e9
            for ph in s.phases:
                if ph.name not in PHASES:
                    raise TaskSpecError(f"{w}: unknown phase {ph.name!r}")
                if not (len(ph.t) == 2 and ph.t[0] <= ph.t[1] and ph.t[0] >= last - 1e-6):
                    raise TaskSpecError(f"{w}: phase {ph.name} times must be ordered and non-overlapping")
                last = ph.t[1]
            s.goal.pose.validate(f"{w} goal")
            r = s.goal.relation
            if r.type == "on_top_of":
                if r.ref not in placed:
                    raise TaskSpecError(f"{w}: on_top_of {r.ref!r} must refer to an object placed by an earlier step")
                if r.offset_xy_m is None or r.yaw_rel_deg is None:
                    raise TaskSpecError(f"{w}: on_top_of needs offset_xy_m and yaw_rel_deg")
            elif r.type == "inserted_in":
                ref = by_id.get(r.ref)
                if ref is None or not (ref.fixture or r.ref in placed):
                    raise TaskSpecError(f"{w}: inserted_in {r.ref!r} must refer to a fixture or to an object placed by an earlier step")
                if r.hole not in {h.id for h in ref.holes}:
                    raise TaskSpecError(f"{w}: inserted_in needs a hole of {r.ref!r} (got {r.hole!r})")
            elif r.type == "placed_in":
                ref = by_id.get(r.ref)
                if ref is None or not (ref.fixture or r.ref in placed):
                    raise TaskSpecError(f"{w}: placed_in {r.ref!r} must refer to a fixture or to an object placed by an earlier step")
                if r.cavity not in {c.id for c in ref.cavities}:
                    raise TaskSpecError(f"{w}: placed_in needs a cavity of {r.ref!r} (got {r.cavity!r})")
            elif r.type == "pushed_against":
                ref = by_id.get(r.ref)
                if ref is None or not (ref.fixture or r.ref in placed):
                    raise TaskSpecError(f"{w}: pushed_against {r.ref!r} must refer to a fixture or to an object placed by an earlier step")
                if r.face not in FACES:
                    raise TaskSpecError(f"{w}: pushed_against needs a face in {FACES} (got {r.face!r})")
            elif r.type != "on_table":
                raise TaskSpecError(f"{w}: relation type must be one of {RELATIONS}")
            placed.add(s.object)
        return self

    # ---------- (de)serialisation ----------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TaskSpec":
        def pose(p):
            return Pose(**p)
        objs = [ObjectSpec(**{**o, "initial": pose(o["initial"]), "holes": [Hole(**h) for h in o.get("holes", [])],
                              "cavities": [Cavity(**c) for c in o.get("cavities", [])],
                              "start_on": StartOn(**o["start_on"]) if o.get("start_on") else None})
                for o in d["objects"]]
        steps = [Step(**{**s, "phases": [Phase(**p) for p in s["phases"]],
                         "goal": Goal(**{**s["goal"], "pose": pose(s["goal"]["pose"]), "relation": Relation(**s["goal"]["relation"])})})
                 for s in d["steps"]]
        spec = cls(**{**d, "objects": objs, "steps": steps}).validate()
        spec.schema_version = SCHEMA_VERSION  # 0.1 / 0.2 are subsets of 0.3: read as is, written back as 0.3
        return spec

    def save(self, path: Path) -> None:
        self.validate()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TaskSpec":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
