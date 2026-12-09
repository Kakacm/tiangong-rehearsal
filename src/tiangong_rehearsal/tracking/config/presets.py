"""Ordered tracking terms. Their order also fixes floating-point reward accumulation."""

from dataclasses import dataclass, field, replace

from ..mdp import rewards as r
from .curriculum import CurriculumCfg, Schedule
from .run import AlgoCfg, EvalCfg, RunConfig
from .task import BODY_V5_NECK_PREVIEW_STEPS, ActionCfg, TaskCfg
from .terms import ObservationCfg, RewTerm, TerminationCfg

DRIFT_FORMS = {
    "exp50": dict(form="exp", scale=0.05),
    "exp150": dict(form="exp", scale=0.15),
    "pseudo_huber100": dict(form="pseudo_huber", scale=0.10),
}


def term(func, weight, **params):
    return RewTerm(func, weight, params)


def penalty(func, weight, **params):
    return RewTerm(func, weight, params, positive=False)


def common():
    return {
        "body_position": term(r.body_position, 1, scale=0.3),
        "body_orientation": term(r.body_orientation, 1, scale=0.4),
        "body_velocity": term(r.body_velocity, 1, scale=1.0),
        "body_angular_velocity": term(r.body_angular_velocity, 1, scale=3.14),
        "root_height": term(r.root_height, 0.5, scale=0.3),
        "root_orientation": term(r.root_orientation, 0.5, scale=0.4),
        "camera_position": term(r.camera_position, 0.5, scale=0.08),
        "camera_orientation": term(r.camera_orientation, 0.5, scale=0.20),
        "action_rate": penalty(r.action_rate, 0.1, scaled=True),
        "joint_limit": penalty(r.joint_limit, 2, all_axes=False, fraction=0.45),
        "self_collision": penalty(r.collision_cost, 0.5, scale=0.03),
    }


def fixed_positions(weight):
    return {
        "stance_body_position": term(r.fixed_world_positions, 0.5 * weight, start=0, stop=3, scale=0.20),
        "arm_body_position": term(r.fixed_world_positions, 0.5 * weight, start=3, stop=7, scale=0.20),
    } if weight else {}


def standing(action_dim, drift):
    return {
        "wrist_position": term(r.wrist_position, 1, scale=0.04),
        "wrist_orientation": term(r.wrist_orientation, 1, scale=0.3),
        "upper_joints": term(r.joint_group, 1, axes=[12, action_dim], scale=0.3, mean=False),
        "foot_slip": penalty(r.foot_slip, 1, scale=0.1, contact_height=0.010, contact_width=0.002),
        "pelvis_xy": penalty(r.pelvis_offset, 1, **DRIFT_FORMS[drift]),
    }


def coarse_standing(action_dim):
    return {
        "wrist_position": term(r.wrist_position, 0.5, scale=0.04),
        "wrist_position_coarse": term(r.wrist_position, 0.5, scale=0.15),
        "upper_joints": term(r.joint_group, 0.5, axes=[12, action_dim], scale=0.1),
        "upper_joints_coarse": term(r.joint_group, 0.5, axes=[12, action_dim], scale=0.3),
    }


def limbs():
    terms = {}
    groups = (("left_leg", 0, 6, 0.5), ("right_leg", 6, 12, 0.5), ("waist", 12, 15, 0.2),
              ("left_arm", 15, 22, 0.4), ("right_arm", 22, 29, 0.4))
    for name, start, stop, weight in groups:
        terms[name] = term(r.joint_group, 0.5 * weight, axes=[start, stop], scale=0.1)
        terms[name + "_coarse"] = term(r.joint_group, 0.5 * weight, axes=[start, stop], scale=0.3, kind="cauchy")
    return terms | {
        "fingertips_camera": term(r.camera_fingertips, 0.5, scale=0.025, per_hand=True),
        "fingertips_camera_coarse": term(r.camera_fingertips, 0.5, scale=0.15, kind="cauchy", per_hand=True),
        "self_collision": penalty(r.arm_torso_clearance, 1, margin=0.005, scale=0.01),
    }


def planted():
    return {
        "root_planar_velocity": term(r.root_planar_velocity, 1, scale=0.1),
        "feet_planted": penalty(r.feet_planted, 0.5, speed_scale=0.1, height_scale=0.02),
    }


def fingers_camera():
    return {"fingers_camera": term(r.camera_fingertips, 0.5, scale=0.025)}


def body_common():
    return common() | fixed_positions(1)


def standing_v2(n):
    return standing(n, "exp150") | coarse_standing(n)


def standing_v3():
    terms = standing_v2(29)
    del terms["upper_joints"], terms["upper_joints_coarse"]
    return terms | limbs()


@dataclass(eq=False)
class BodyV1(TaskCfg):
    action: ActionCfg = field(default_factory=lambda: ActionCfg("body"))
    rewards: dict = field(default_factory=lambda: body_common() | standing(29, "pseudo_huber100"))
    fall_penalty: float = 1.0


@dataclass(eq=False)
class BodyV2(BodyV1):
    rewards: dict = field(default_factory=lambda: body_common() | standing_v2(29) | planted())
    terminations: TerminationCfg = field(default_factory=lambda: TerminationCfg(drift_limit=0.5))
    observations: ObservationCfg = field(default_factory=lambda: ObservationCfg(critic_reset_offset=True))


@dataclass(eq=False)
class BodyV3(BodyV2):
    rewards: dict = field(default_factory=lambda: body_common() | standing_v3() | planted())


@dataclass(eq=False)
class BodyV4(BodyV3):
    curriculum: CurriculumCfg = field(default_factory=lambda: CurriculumCfg(
        drift_limit=Schedule(1.5, 0.5, 0, 8000, "cosine"), push_scale=Schedule(0, 1, 1000, 6000)))
    observations: ObservationCfg = field(default_factory=lambda: ObservationCfg(True, 1.5))


def standing_v5():
    """Heavy-tailed upper-body/fingertip tracking with bounded bilateral stance."""
    terms = body_common() | standing_v3() | planted()
    terms.update({
        "body_orientation": term(r.body_orientation, 0.5, scale=0.4),
        "body_orientation_coarse": term(r.body_orientation, 0.5, scale=0.8, kind="cauchy"),
        "arm_body_position": term(r.fixed_world_positions, 1.0, start=3, stop=7, scale=0.25),
        "wrist_position": term(r.wrist_position, 0.75, scale=0.03),
        "wrist_position_coarse": term(r.wrist_position, 0.75, scale=0.20, kind="cauchy"),
        "wrist_orientation": term(r.wrist_orientation, 0.5, scale=0.25),
        "wrist_orientation_coarse": term(r.wrist_orientation, 0.5, scale=0.80, kind="cauchy"),
        "left_arm": term(r.joint_group, 0.4, axes=[15, 22], scale=0.10),
        "left_arm_coarse": term(r.joint_group, 0.4, axes=[15, 22], scale=0.50, kind="cauchy"),
        "right_arm": term(r.joint_group, 0.4, axes=[22, 29], scale=0.10),
        "right_arm_coarse": term(r.joint_group, 0.4, axes=[22, 29], scale=0.50, kind="cauchy"),
        "fingertips_camera": term(r.camera_fingertips, 1.0, scale=0.020, per_hand=True),
        "fingertips_camera_medium": term(r.camera_fingertips, 1.0, scale=0.06, kind="cauchy", per_hand=True),
        "fingertips_camera_coarse": term(r.camera_fingertips, 1.0, scale=0.25, kind="cauchy", per_hand=True),
        "bilateral_stance": penalty(
            r.bilateral_stance,
            0.5,
            share_tolerance=0.12,
            share_scale=0.15,
            lift_tolerance=0.008,
            lift_scale=0.025,
            angle_tolerance=0.05236,
            angle_scale=0.15,
            max_cost=1.0,
        ),
    })
    return terms


@dataclass(eq=False)
class BodyV5(BodyV4):
    rewards: dict = field(default_factory=standing_v5)
    action: ActionCfg = field(default_factory=lambda: ActionCfg("body", neck_preview_steps=BODY_V5_NECK_PREVIEW_STEPS))
    observations: ObservationCfg = field(default_factory=lambda: ObservationCfg(True, 1.5, head_hand_conditioning=True, current_head_hand_state=True))
    curriculum: CurriculumCfg = field(default_factory=lambda: CurriculumCfg(
        drift_limit=Schedule(1.0, 0.5, 0, 3000, "cosine"), push_scale=Schedule(0.5, 1, 0, 3000), relative=True))


@dataclass(eq=False)
class PassthroughV1(BodyV1):
    action: ActionCfg = field(default_factory=lambda: ActionCfg("passthrough"))
    rewards: dict = field(default_factory=lambda: body_common() | fingers_camera() | standing(31, "pseudo_huber100"))


@dataclass(eq=False)
class PassthroughV2(BodyV2):
    action: ActionCfg = field(default_factory=lambda: ActionCfg("passthrough"))
    rewards: dict = field(default_factory=lambda: body_common() | fingers_camera() | standing_v2(31) | planted())


TASKS = {"body_v1": BodyV1, "body_v2": BodyV2, "body_v3": BodyV3, "body_v4": BodyV4, "body_v5": BodyV5, "passthrough_v1": PassthroughV1}

_BODY = AlgoCfg(fsq=True, full_width=True)
_LATE_BODY = (replace(_BODY, lr_decay_start=10000), EvalCfg(long_eval_steps=1500))
RUN_SETTINGS = {
    "body_v1": (_BODY, EvalCfg()),
    "body_v2": _LATE_BODY,
    "body_v3": _LATE_BODY,
    "body_v4": _LATE_BODY,
    "body_v5": _LATE_BODY,
    "passthrough_v1": (AlgoCfg(full_width=True, hand_geometry="retarget", hand_weight=1000, context_dim=32), EvalCfg()),
}


def run_preset(name):
    if name is None:
        return RunConfig(PassthroughV1(rewards=common() | fingers_camera() | standing(31, "exp50"), fall_penalty=0))
    algo, evaluation = RUN_SETTINGS.get(name, (AlgoCfg(), EvalCfg()))
    return RunConfig(TASKS[name](), name, algo=replace(algo), eval=replace(evaluation))
