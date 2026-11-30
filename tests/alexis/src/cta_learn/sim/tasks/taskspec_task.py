"""CTA-SO101-TaskSpec-v0: the scene of ANY task, built from its SO-101 layout (no code per task).

The layout (configs/tasks/so101_<task_id>.yaml) is written by scripts/sim/make_robot_layout.py from the TaskSpec and
its adaptation config (cta_learn.retarget.layout). Pick it with the environment variable CTA_LAYOUT (path, absolute
or relative to the repo; default: the profile task). For each part of the layout: a box (size, mass, aluminium
look), a reset event placing it uniformly in its start range, a privileged observation (position, quaternion) for
the scripted expert, an off-table termination. Success: cta_learn.sim.mdp.taskspec_success (the layout's goals,
parts at rest and gripper away for 1 s). Same table, robot, cameras, rates and action space as P0 / P3; the P3
profile scene (profile_stack.py) is left as it is (published results).

Insertion (TaskSpec 0.3, 2026-11-26): a ``cylinder`` part spawns as a cylinder (axis = its odd size); a ``fixture``
(layout ``fixtures``: never moved by a step) is KINEMATIC and still placed at random at each reset; a fixture with a
hole spawns as a drilled block (exact triangle-mesh collision, sim.fixture_spawner). Small parts and fixtures use a
1 mm contact offset (PhysX default is ~2 cm, far more than the 1 mm clearance of the pin in its hole).

Look (2026-11-26): ``CTA_LOOK=real`` gives any task the look of the real-robot scene (pick_place_real.py): white arm,
printed wrist camera mount with the wrist camera at its centre (pose jittered per episode), wooden table, front
camera "D" (closer, 90 deg). Physics, expert and success are unchanged.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
import yaml
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg

from cta_learn import CONFIGS_DIR, REPO_ROOT
from cta_learn.core.geometry import quat_from_euler_deg
from cta_learn.sim import mdp
from cta_learn.sim.fixture_spawner import BinCfg, DrilledBlockCfg
from cta_learn.sim.tasks import pick_place as p0

TASK_ID = "CTA-SO101-TaskSpec-v0"
DEFAULT_LAYOUT = CONFIGS_DIR / "tasks" / "so101_cta_profile_upright.yaml"
ALU = (0.78, 0.79, 0.82)
STEEL = (0.62, 0.63, 0.66)
CONTACT_OFFSET = 0.001  # m (insertion parts)
SUCCESS_HOLD_STEPS = 30
SECONDS_PER_STEP = 20.0   # P0: 20 s for one pick-and-place, P3: 40 s for two
SECONDS_PER_INSERTION = 25.0   # slow descent + 1 s hold: at 20 s a finished insertion could miss its hold (1/20)
_P0_SCENE = p0.PickPlaceSceneCfg(num_envs=1, env_spacing=2.0)
_P0_EVENTS = p0.EventCfg()
_ROBOT_ORDERED = SceneEntityCfg("robot", joint_names=p0.JOINT_ORDER, preserve_order=True)


def look() -> str:
    return os.environ.get("CTA_LOOK", "default")


def apply_real_look(cfg) -> None:
    """The real-robot scene's look on a TaskSpec scene (see the module doc)."""
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.sensors import TiledCameraCfg

    from cta_learn.sim.tasks import pick_place_real as R

    cfg.scene.table_wood = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/TableWood",
                                        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.20, 0.0, 0.0002)),
                                        spawn=sim_utils.UsdFileCfg(usd_path=str(R.TABLE_WOOD_USD)))
    cfg.scene.camera_mount = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Robot/gripper/camera_mount",
                                          init_state=AssetBaseCfg.InitialStateCfg(pos=R.MOUNT_POS, rot=R.MOUNT_QUAT),
                                          spawn=sim_utils.UsdFileCfg(usd_path=str(R.MOUNT_USD)))
    cfg.scene.wrist = cfg.scene.wrist.replace(
        offset=TiledCameraCfg.OffsetCfg(pos=R.WRIST_POS, rot=R.WRIST_QUAT_ROS, convention="ros"))
    cfg.scene.front = cfg.scene.front.replace(
        offset=TiledCameraCfg.OffsetCfg(pos=R.FRONT_CAM_EYE, rot=R.FRONT_CAM_QUAT, convention="world"),
        spawn=p0._pinhole(R.FRONT_FOCAL_MM))
    ev = R.PickPlaceRealEventCfg()
    cfg.events.table_color = None
    for k in ("front_camera", "table_wood", "robot_color", "wrist_camera"):
        setattr(cfg.events, k, getattr(ev, k))


def layout_path() -> Path:
    p = Path(os.environ.get("CTA_LAYOUT", DEFAULT_LAYOUT))
    return p if p.is_absolute() else REPO_ROOT / p


def load_layout(path: Path | None = None) -> dict:
    return yaml.safe_load((path or layout_path()).read_text(encoding="utf-8"))


def _range(o: dict, key: str = "range") -> dict:
    dx, dy, dyaw = o[key]
    return {"x": (-dx, dx), "y": (-dy, dy), "yaw": (-dyaw, dyaw)}


def prim_name(name: str) -> str:
    return "".join(w.capitalize() for w in name.split("_"))


def part_cfg(name: str, o: dict) -> RigidObjectCfg:
    x, y, yaw = o["start_xyyaw"]
    fixture = bool(o.get("fixture", False))
    insertion = fixture or o.get("shape") == "cylinder" or bool(o.get("holes")) or bool(o.get("cavities"))
    common = dict(
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            solver_position_iteration_count=16, solver_velocity_iteration_count=1, max_depenetration_velocity=1.0,
            kinematic_enabled=fixture, disable_gravity=fixture,
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=o["mass_kg"]),
        collision_props=(sim_utils.CollisionPropertiesCfg(contact_offset=CONTACT_OFFSET, rest_offset=0.0) if insertion
                         else sim_utils.CollisionPropertiesCfg()),
        physics_material=RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=STEEL if o.get("shape") == "cylinder" else ALU,
                                                    metallic=0.6, roughness=0.35),
    )
    size = [float(v) for v in o["size_m"]]
    if o.get("cavities"):
        if len(o["cavities"]) != 1 or o.get("holes") or o.get("shape", "box") != "box":
            raise NotImplementedError(f"{name}: only a box with ONE cavity is supported (sim.fixture_mesh)")
        c = o["cavities"][0]
        spawn = BinCfg(size=tuple(size), pocket_xy=tuple(c["xy_m"]), pocket_size=tuple(c["size_m"]),
                       pocket_depth=c["depth_m"], **common)
    elif o.get("holes"):
        if len(o["holes"]) != 1 or o.get("shape", "box") != "box":
            raise NotImplementedError(f"{name}: only a box with ONE hole is supported (sim.fixture_mesh)")
        h = o["holes"][0]
        spawn = DrilledBlockCfg(size=tuple(size), hole_xy=tuple(h["xy_m"]), hole_diameter=h["diameter_m"],
                                hole_depth=h["depth_m"], hole_chamfer=h["chamfer_m"], **common)
    elif o.get("shape") == "cylinder":
        odd = [k for k in range(3) if all(abs(size[k] - size[j]) > 1e-9 for j in range(3) if j != k)]
        axis = odd[0] if odd else 2
        diam = size[(axis + 1) % 3]
        spawn = sim_utils.CylinderCfg(radius=diam / 2, height=size[axis], axis="XYZ"[axis], **common)
    else:
        spawn = sim_utils.CuboidCfg(size=tuple(size), **common)
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + prim_name(name),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, size[2] / 2 + (0.0 if fixture else 0.001)),
                                                  rot=quat_from_euler_deg(0.0, 0.0, math.degrees(yaw))),
        spawn=spawn,
    )


def all_parts(layout: dict) -> list[str]:
    """Moved parts (task order) then fixtures."""
    return list(layout["order"]) + [f for f in layout.get("fixtures", []) if f not in layout["order"]]


@configclass
class TaskSpecSceneCfg(InteractiveSceneCfg):
    ground = _P0_SCENE.ground
    light = _P0_SCENE.light
    table = _P0_SCENE.table
    robot = _P0_SCENE.robot
    # parts: added by TaskSpecEnvCfg.__post_init__ (one attribute per part of the layout)
    ee_frame = FrameTransformerCfg(prim_path="{ENV_REGEX_NS}/Robot/base", debug_vis=False, target_frames=[])
    front = _P0_SCENE.front
    wrist = _P0_SCENE.wrist


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_ordered, params={"asset_cfg": _ROBOT_ORDERED})
        front = ObsTerm(func=base_mdp.image, params={"sensor_cfg": SceneEntityCfg("front"), "data_type": "rgb", "normalize": False})
        wrist = ObsTerm(func=base_mdp.image, params={"sensor_cfg": SceneEntityCfg("wrist"), "data_type": "rgb", "normalize": False})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class ExpertCfg(ObsGroup):
        """Privileged state for the scripted expert (parts added per layout). Never given to a policy."""

        tcp_pos = ObsTerm(func=mdp.frame_pos_env, params={"frame_cfg": SceneEntityCfg("ee_frame"), "name": "tcp"})
        gripper_quat = ObsTerm(func=mdp.frame_quat, params={"frame_cfg": SceneEntityCfg("ee_frame"), "name": "gripper"})
        joint_pos = ObsTerm(func=mdp.joint_pos_ordered, params={"asset_cfg": _ROBOT_ORDERED})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
    expert: ExpertCfg = ExpertCfg()


@configclass
class EventCfg:
    # robot only; the part events, then forget_contacts (must come AFTER them) and the visual randomisations are
    # appended in TaskSpecEnvCfg.__post_init__ (the event manager runs them in attribute order)
    reset_robot = EventTerm(func=mdp.reset_articulations_to_default, mode="reset")


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)


@configclass
class RewardsCfg:
    """No rewards: imitation learning and evaluation only."""


@configclass
class TaskSpecEnvCfg(ManagerBasedRLEnvCfg):
    scene: TaskSpecSceneCfg = TaskSpecSceneCfg(num_envs=1, env_spacing=2.0, replicate_physics=False)
    observations: ObservationsCfg = ObservationsCfg()
    actions: p0.ActionsCfg = p0.ActionsCfg()
    events: EventCfg = EventCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    task_description: str = ""

    def use_ood_ranges(self) -> None:
        """Out-of-range evaluation trials: wider start ranges."""
        for name in all_parts(self.layout):
            if getattr(self.events, f"place_{name}", None) is None:   # on a support: follows it
                continue
            getattr(self.events, f"place_{name}").params["pose_range"] = _range(self.layout["objects"][name], "range_ood")

    def __post_init__(self) -> None:
        self.layout = load_layout()
        lay = self.layout
        names = list(lay["order"])
        self.task_description = lay["instruction"]["en"]
        # TCP: the part's face 5 mm from the fixed finger (P0 rule), 10 mm above the fingertips
        tcp = (p0.FIXED_FINGER_INNER_X + 0.005 + lay["grasp_width_m"] / 2, 0.0, p0.FIXED_FINGER_TIP_Z + 0.010)
        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base", debug_vis=False,
            target_frames=[FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/Robot/gripper", name="gripper"),
                           FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/Robot/gripper", name="tcp",
                                                        offset=OffsetCfg(pos=tcp))])
        for n in all_parts(lay):
            o = lay["objects"][n]
            setattr(self.scene, n, part_cfg(n, o))
            setattr(self.observations.expert, f"{n}_pos", ObsTerm(func=mdp.object_pos_env, params={"asset_cfg": SceneEntityCfg(n)}))
            setattr(self.observations.expert, f"{n}_quat", ObsTerm(func=mdp.object_quat, params={"asset_cfg": SceneEntityCfg(n)}))
            setattr(self.events, f"place_{n}", EventTerm(func=base_mdp.reset_root_state_uniform, mode="reset",
                    params={"pose_range": _range(o), "velocity_range": {}, "asset_cfg": SceneEntityCfg(n)}))
            if n not in names:   # fixture: no goal, never dropped
                continue
            g = lay["goals"][n]
            if g["relation"] == "on_table":
                setattr(self.observations.expert, f"{n}_goal_xy", ObsTerm(func=mdp.goal_xy_const, params={"xy": tuple(g["xyyaw"][:2])}))
            setattr(self.terminations, f"{n}_dropped", DoneTerm(func=mdp.object_off_table, params={"object_cfg": SceneEntityCfg(n)}))
        for n in names:   # parts starting on a fixture: placed after every fixture's own placement
            so = lay["objects"][n].get("start_on")
            if so:
                setattr(self.events, f"place_{n}", None)
                setattr(self.events, f"place_{n}_on_{so['ref']}", EventTerm(func=mdp.place_on_support, mode="reset", params={
                    "asset_cfg": SceneEntityCfg(n), "support_cfg": SceneEntityCfg(so["ref"]),
                    "offset_xy": tuple(so["offset_xy_m"]), "surface_dz": so["surface_dz_m"],
                    "half_height": lay["objects"][n]["size_m"][2] / 2, "jitter": tuple(so["jitter"])}))
        self.events.forget_contacts = EventTerm(func=mdp.break_rigid_contacts, mode="reset", params={"asset_names": tuple(all_parts(lay))})
        self.events.light = _P0_EVENTS.light
        self.events.table_color = EventTerm(func=mdp.randomize_shader_color, mode="reset",
                                            params={"prim_suffix": "Table", "color_low": (0.22, 0.22, 0.22), "color_high": (0.52, 0.50, 0.48)})
        self.events.front_camera = _P0_EVENTS.front_camera
        self.terminations.success = DoneTerm(func=mdp.taskspec_success,
                                             params={"ee_frame_cfg": SceneEntityCfg("ee_frame"), "layout": lay,
                                                     "hold_steps": SUCCESS_HOLD_STEPS})
        if look() == "real":
            apply_real_look(self)
        self.decimation = 2
        # insertion and turn-over: slower gestures (turn-over: a finished one could end at 18-20 s, Isaac 2026-11-26);
        # laying down = tip over + a pick-and-place: 2 steps
        def seconds(k):
            start, goal = lay["objects"][k]["start_posture"], lay["goals"][k]["posture"]
            if start == "upright" and goal == "lying":
                return 2 * SECONDS_PER_STEP
            if lay["goals"][k]["relation"] == "inserted_in" or (start, goal) == ("lying", "upright"):
                return SECONDS_PER_INSERTION
            return SECONDS_PER_STEP
        self.episode_length_s = sum(seconds(k) for k in names)
        self.sim.dt = 1.0 / 60.0
        self.sim.render_interval = self.decimation
        self.sim.render.rendering_mode = "balanced"
        self.sim.physics = PhysxCfg(bounce_threshold_velocity=0.01, friction_correlation_distance=0.00625)
        self.viewer.eye = (0.75, -0.55, 0.55)
        self.viewer.lookat = (0.15, 0.0, 0.0)
