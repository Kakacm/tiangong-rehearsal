"""Resolve historical flat runs and read/write the versioned setup.json configuration."""

import json
import math
from dataclasses import asdict, fields
from pathlib import Path

from ..mdp import rewards as r
from .presets import DRIFT_FORMS, TASKS, BodyV2, BodyV3, PassthroughV2, common, fixed_positions, hand_terms
from .run import GROUPS, RunConfig
from .task import ActionCfg, TaskCfg
from .terms import ObservationCfg, RewTerm, TerminationCfg

FUNCTIONS = {f"mdp.rewards.{fn.__name__}": fn for fn in (
    r.body_position, r.body_orientation, r.body_velocity, r.body_angular_velocity, r.root_height, r.root_orientation,
    r.camera_position, r.camera_orientation, r.action_rate, r.joint_limit, r.collision_cost, r.arm_torso_clearance,
    r.fixed_world_positions, r.camera_fingertips, r.wrist_fingertips, r.wrist_position, r.wrist_orientation,
    r.joint_group, r.foot_slip, r.pelvis_offset, r.root_planar_velocity, r.feet_planted,
)}


def historical_task(mode, profile):
    if mode in ("body", "passthrough"):
        if (mode, profile) == ("passthrough", "v3"):
            raise ValueError("The v3 joint groups cover exactly the 29 body joints")
        factory = (TASKS | {"passthrough_v2": PassthroughV2}).get(f"{mode}_{profile}")
        if factory is None:
            raise ValueError(f"Unknown reward profile {profile}")
        return factory()
    if mode not in ("legacy", "midpoint", "residual"):
        raise ValueError(f"Unknown command interface {mode}")
    if profile != "v1":
        raise ValueError("Standing reward profiles need a standing command interface")
    return TaskCfg(ActionCfg(mode), common(mode == "legacy") | ({} if mode == "legacy" else hand_terms()))


def reward_aliases(task, *, body_position_weight=None, fall_penalty=None, pelvis_drift=None):
    for value in (body_position_weight, fall_penalty):
        if value is not None and not (math.isfinite(value) and value >= 0):
            raise ValueError("Body position weight and fall penalty must be finite and nonnegative")
    if fall_penalty is not None:
        task.fall_penalty = fall_penalty
    if pelvis_drift is not None:
        if pelvis_drift not in DRIFT_FORMS:
            raise ValueError(f"Unknown pelvis drift cost {pelvis_drift}")
        if "pelvis_xy" in task.rewards:
            task.rewards["pelvis_xy"].params = DRIFT_FORMS[pelvis_drift].copy()
    if body_position_weight is not None:
        fixed = fixed_positions(body_position_weight)
        rewards = {}
        for name, t in task.rewards.items():
            if name not in ("stance_body_position", "arm_body_position"):
                rewards[name] = t
            if name == "self_collision":
                rewards.update(fixed)
        task.rewards = rewards | fixed
    return task


def legacy_task_cfg(flat):
    task = historical_task(flat.get("action_mode", "legacy"), flat.get("reward_profile", "v1"))
    return reward_aliases(task, body_position_weight=flat.get("body_position_weight", 0.0),
                          fall_penalty=flat.get("fall_penalty", 0.0), pelvis_drift=flat.get("pelvis_drift", "exp50"))


def cli_task(task, options):
    mode = options.get("action_mode", task.action.mode)
    if mode != task.action.mode or "reward_profile" in options:
        profile = "v3" if isinstance(task, BodyV3) else "v2" if isinstance(task, BodyV2) else "v1"
        new = historical_task(mode, options.get("reward_profile", profile))
        weight = sum(task.rewards[k].weight for k in ("arm_body_position", "stance_body_position") if k in task.rewards)
        old_drift = task.rewards.get("pelvis_xy")
        if "pelvis_xy" in new.rewards:
            new.rewards["pelvis_xy"].params = (old_drift.params if old_drift else DRIFT_FORMS["exp50"]).copy()
        task = reward_aliases(new, body_position_weight=weight, fall_penalty=task.fall_penalty)
    return reward_aliases(task, **{k: options[k] for k in ("fall_penalty", "pelvis_drift", "body_position_weight")
                                  if k in options})


def run_config_dict(cfg):
    task = asdict(cfg.task)
    for term in task["rewards"].values():
        fn = term["func"]
        name = f"mdp.rewards.{fn.__name__}"
        if FUNCTIONS.get(name) is not fn:
            raise ValueError(f"Unregistered reward function {name}")
        term["func"] = name
    groups = {group: {k: str(v) if isinstance(v, Path) else v for k, v in vars(getattr(cfg, group)).items()}
              for group in GROUPS}
    return dict(schema=2, task_preset=cfg.task_preset, task=task, **groups)


def resolved_task(data, preset):
    rewards = {}
    for name, term in data["rewards"].items():
        fn = term["func"]
        if fn not in FUNCTIONS:
            raise ValueError(f"Unregistered reward function {fn}")
        rewards[name] = RewTerm(**(term | {"func": FUNCTIONS[fn]}))
    cls = TASKS.get(preset, TaskCfg)
    return cls(**(data | dict(action=ActionCfg(**data["action"]), rewards=rewards,
                              terminations=TerminationCfg(**data["terminations"]),
                              observations=ObservationCfg(**data["observations"]))))


def load_group(cls, values):
    values = values.copy()
    for f in fields(cls):
        if f.type in (Path, Path | None) and values.get(f.name) is not None:
            values[f.name] = Path(values[f.name])
    return cls(**values)


def load_run_config(setup):
    if isinstance(setup, RunConfig):
        return setup
    if isinstance(setup, (str, Path)):
        setup = json.loads(Path(setup).read_bytes())
    cfg = setup.get("config", setup)
    if "schema" in cfg:
        if cfg["schema"] != 2:
            raise ValueError(f"Unsupported run config schema {cfg['schema']}")
        preset = cfg["task_preset"]
        groups = {k: load_group(cls, cfg[k]) for k, cls in GROUPS.items()}
        return RunConfig(resolved_task(cfg["task"], preset), preset, **groups)
    groups = {k: load_group(cls, {f.name: cfg[f.name] for f in fields(cls) if f.name in cfg})
              for k, cls in GROUPS.items()}
    return RunConfig(legacy_task_cfg(cfg), cfg.get("preset"), **groups)
