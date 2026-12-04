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


def proprio(s, prev, neutral):
    """Only RL-controlled axes enter the actor history. All 43 drives remain in the world model."""
    _, R, _, w, q, qd = split(s)
    n = prev.shape[-1]
    return torch.cat(
        (-R[..., 2, :], matvec(R.mT, w) * 0.25, q[..., :n] - neutral[:n], qd[..., :n] * 0.1, prev), -1
    )


def history_step(h, obs):
    return torch.cat((h[..., 1:, :], obs.unsqueeze(-2)), -2)


def critic_observation(s, frame, bank, context):
    """Privileged joint errors and target root orientation, shared by both critics."""
    _, rotation, _, _, joints, _ = split(s)
    reference_rotation = bank.arr["root_R"][frame]
    relative_rotation = (rotation.mT @ reference_rotation)[..., :2].flatten(-2)
    return torch.cat((invariant(s), bank.arr["q"][frame] - joints, relative_rotation, context), -1)
