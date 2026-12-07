"""Floating-base state, policy observations and relative orientations."""

from typing import NamedTuple

import torch

from ...third_party.dex_supermimic import rotations as rot  # noqa: F401  (re-exported)

DT = 0.02


def matvec(R, x):
    return (R @ x.unsqueeze(-1)).squeeze(-1)


class StateParts(NamedTuple):
    """Fields of the 104-value physical or predicted state, in simulator order."""

    position: torch.Tensor
    rotation: torch.Tensor
    linear_velocity: torch.Tensor
    angular_velocity: torch.Tensor
    joint_pos: torch.Tensor
    joint_vel: torch.Tensor


def split(s) -> StateParts:
    p, r, v, w, q, qd = s.split((3, 9, 3, 3, 43, 43), dim=-1)
    return StateParts(p, r.unflatten(-1, (3, 3)), v, w, q, qd)


def state(p, R, v, w, q, qd):
    return torch.cat((p, R.flatten(-2), v, w, q, qd), dim=-1)


def invariant(s):
    """Height, gravity, local twist and joints form the 96 dynamics inputs."""
    p, R, v, w, q, qd = split(s)
    return torch.cat((p[..., 2:3], -R[..., 2, :], matvec(R.mT, v), matvec(R.mT, w) * 0.25, q, qd * 0.1), -1)


def proprio_dim(action_dim, head_hand=False):
    return 6 + 3 * action_dim + (28 if head_hand else 0)


def proprio(s, prev, neutral, head_hand=False):
    """Actor history frame with optional measured neck and finger positions and velocities."""
    _, R, _, w, q, qd = split(s)
    n = prev.shape[-1]
    parts = [-R[..., 2, :], matvec(R.mT, w) * 0.25, q[..., :n] - neutral[:n], qd[..., :n] * 0.1, prev]
    if head_hand:
        parts.extend((q[..., 29:] - neutral[29:], 0.1 * qd[..., 29:]))
    return torch.cat(parts, -1)


def history_step(h, obs):
    return torch.cat((h[..., 1:, :], obs.unsqueeze(-2)), -2)


def reset_offset(s, origin_xy, limit=0.5):
    """Episode reset XY in the robot's heading frame, clamped to the drift termination radius."""
    position, rotation, *_ = split(s)
    heading = torch.nn.functional.normalize(rotation[..., :2, 0], dim=-1, eps=1e-6)
    offset = origin_xy - position[..., :2]
    local = torch.stack(
        (
            (heading * offset).sum(-1),
            heading[..., 0] * offset[..., 1] - heading[..., 1] * offset[..., 0],
        ),
        -1,
    )
    length = (local.square().sum(-1, keepdim=True) + 1e-12).sqrt()
    return local * (limit / length.clamp_min(limit))


def critic_observation(s, frame, bank, context, origin_xy=None, reset_offset_clamp=0.5):
    """Privileged joint errors, target root orientation and optionally the reset offset, for both critics."""
    _, rotation, _, _, joints, _ = split(s)
    reference_rotation = bank.arr["root_R"][frame]
    relative_rotation = (rotation.mT @ reference_rotation)[..., :2].flatten(-2)
    parts = [invariant(s), bank.arr["q"][frame] - joints, relative_rotation, context]
    if origin_xy is not None:
        parts.append(reset_offset(s, origin_xy, reset_offset_clamp))
    return torch.cat(parts, -1)
