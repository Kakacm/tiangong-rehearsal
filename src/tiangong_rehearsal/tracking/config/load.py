"""Reconstruct the task that actually scored a saved run."""

import json
import math
from dataclasses import fields
from pathlib import Path

from .presets import DRIFT_FORMS, TASKS, PassthroughV2, common, fixed_positions, hand_terms
from .task import ActionCfg, TaskCfg


def legacy_task_cfg(flat):
    mode = flat.get("action_mode", "legacy")
    profile = flat.get("reward_profile", "v1")
    drift = flat.get("pelvis_drift", "exp50")
    weight = flat.get("body_position_weight", 0.0)
    fall = flat.get("fall_penalty", 0.0)
    if not all(math.isfinite(x) and x >= 0 for x in (weight, fall)):
        raise ValueError("Body position weight and fall penalty must be finite and nonnegative")
    if drift not in DRIFT_FORMS:
        raise ValueError(f"Unknown pelvis drift cost {drift}")
    if mode in ("body", "passthrough"):
        if (mode, profile) == ("passthrough", "v3"):
            raise ValueError("The v3 joint groups cover exactly the 29 body joints")
        factory = (TASKS | {"passthrough_v2": PassthroughV2}).get(f"{mode}_{profile}")
        if factory is None:
            raise ValueError(f"Unknown reward profile {profile}")
        cfg = factory()
        cfg.rewards["pelvis_xy"].params = DRIFT_FORMS[drift].copy()
        for key, t in fixed_positions(1).items():
            if weight:
                cfg.rewards[key].weight = weight * t.weight
            else:
                del cfg.rewards[key]
        cfg.fall_penalty = fall
        return cfg
    if mode not in ("legacy", "midpoint", "residual"):
        raise ValueError(f"Unknown command interface {mode}")
    if profile != "v1":
        raise ValueError("Standing reward profiles need a standing command interface")
    rewards = common(mode == "legacy") | fixed_positions(weight)
    if mode != "legacy":
        rewards.update(hand_terms())
    return TaskCfg(ActionCfg(mode), rewards, fall_penalty=fall)


def load_run_config(setup):
    from ..runners.config import RunConfig

    if isinstance(setup, RunConfig):
        return setup
    if isinstance(setup, (str, Path)):
        setup = json.loads(Path(setup).read_bytes())
    flat = setup.get("config", setup)
    values = {f.name: flat[f.name] for f in fields(RunConfig) if f.name in flat}
    values.setdefault("action_mode", "legacy")
    values.setdefault("method", "sm")
    values.setdefault("out", ".")
    for key in ("out", "codec", "warm_start", "codec_splits", "eval_panel"):
        if values.get(key) is not None:
            values[key] = Path(values[key])
    return RunConfig(**values)
