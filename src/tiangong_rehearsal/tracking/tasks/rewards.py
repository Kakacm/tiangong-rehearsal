"""Shared physical and imagined tracking rewards. Rates integrate over a 20 ms control step."""

from ..config.presets import DRIFT_FORMS
from ..config.terms import TerminationCfg
from ..mdp.context import RewardContext, wrist_camera as wrist_camera
from ..mdp.rewards import aligned_body_positions as aligned_body_positions, drift_cost, slip_rate, wrist_angle_sq as wrist_angle_sq
from ..mdp.terminations import fall_margins as fall_margins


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
