"""Shared physical and imagined tracking rewards. Rates integrate over a 20 ms control step."""

from ..config.presets import DRIFT_FORMS
from ..config.terms import TerminationCfg
from ..mdp.context import RewardContext, wrist_camera as wrist_camera
from ..mdp.rewards import aligned_body_positions as aligned_body_positions, drift_cost, slip_rate, wrist_angle_sq as wrist_angle_sq
from ..mdp.terminations import fall_margins as fall_margins


def reward_options(config):
    """Evaluate historical runs with their original 50 mm exponential standing cost."""
    return dict(
        body_position_weight=config.get("body_position_weight", 0.0),
        fall_penalty=config.get("fall_penalty", 0.0),
        pelvis_drift=config.get("pelvis_drift", "exp50"),
        reward_profile=config.get("reward_profile", "v1"),
    )


REWARD_PROFILES = ("v1", "v2", "v3")
PROFILE_CEILING = {"v1": 0.0, "v2": 1.0, "v3": 3.0}


def reward_ceiling(action_mode):
    if action_mode == "passthrough":
        return 9.5
    if action_mode == "body":
        return 9.0
    return 7 if action_mode == "legacy" else 8


def standing_costs(now, previous, pelvis, origin, floor, drift_profile="exp50"):
    slip = slip_rate(now, previous, floor, 0.1, 0.010, 0.002)
    offset_sq = (pelvis[..., :2] - origin).square().sum(-1)
    return slip, drift_cost(offset_sq, **DRIFT_FORMS[drift_profile])


FALL_HEIGHT = TerminationCfg.height_limit
FALL_TILT = TerminationCfg.tilt_limit


def tracking_reward(task, next_state, now, prev, bank, frame, action, previous_action, breakdown=False, origin_xy=None):
    ctx = RewardContext(next_state, now, prev, bank.arr, frame, action, previous_action, origin_xy, task)
    return task.reward_manager(ctx, breakdown)


def imagined_actor_reward(fall_penalty, reward, fall, alive):
    """Replace the hard first-fall event with its differentiable conditional probability."""
    if fall_penalty:
        return reward + fall_penalty * (fall.to(reward.dtype) - (1 - alive))
    return reward
