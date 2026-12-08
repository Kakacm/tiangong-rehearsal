"""Map policy outputs to the plant's 43 drive targets."""

import torch

from ..asset import HAND, HEAD


def direct_head_hand_targets(servo_poses, next_frame, end_frame, neck_preview_steps):
    """Select the outgoing hand pose and the neck preview on the same 50 Hz trajectory."""
    neck_frame = (next_frame + neck_preview_steps).clamp_max(end_frame)
    return torch.cat((servo_poses[neck_frame, :2], servo_poses[next_frame, 2:]), -1)


class StandingAction:
    needs_reference = False

    def __init__(self, env):
        self.env = env
        names = env.drives
        nominal = {"hip_pitch": -0.312, "knee_pitch": 0.669, "ankle_pitch": -0.363,
                   "elbow_pitch": -0.6, "shoulder_pitch": 0.2}
        shoulder_roll = {"shoulder_roll_l_joint": 0.2, "shoulder_roll_r_joint": -0.2}
        self.neutral = torch.tensor(
            [shoulder_roll.get(n, nominal.get(n[:-8], 0.0)) for n in names], device=env.device
        ).clamp(env.lo, env.hi)
        params = env.meta["parameters"]
        self.scale = torch.tensor(
            [0.25 * params[n]["effort_limit_sim"] / params[n]["stiffness"] for n in names], device=env.device
        )
        self.hand = [names.index(n) for n in HAND]
        self.head_hand = [names.index(n) for n in (*HEAD, *HAND)]
        self.nonhand = [i for i, n in enumerate(names) if n not in HAND]
        if self.hand != list(range(31, 43)) or names[29:31] != HEAD:
            raise ValueError("Expected DEX 29, neck 2, Revo2 12 drive order")
        ix = self.head_hand
        self.neutral[ix] = (env.hi[ix] + env.lo[ix]) * 0.5
        self.scale[ix] = (env.hi[ix] - env.lo[ix]) * 0.5
        self.limit_axes = list(range(self.action_dim))

    def _command(self, a, offset, other):
        n = self.action_dim
        offset = offset[..., :n] if torch.is_tensor(offset) and offset.ndim else offset
        body = self.neutral[:n] + self.scale[:n] * a + offset
        return torch.cat((body, other.detach()), -1).clamp(self.env.lo, self.env.hi)


class BodyAction(StandingAction):
    mode = "body"
    action_dim = 29
    needs_reference = True

    def command(self, a, offset, reference=None, hand_angles=None, *, head_hand_commands=None):
        other = head_hand_commands
        if other is None and reference is not None:
            other = reference[..., self.action_dim:]
        if a.shape[-1] != self.action_dim or other is None or other.shape != (*a.shape[:-1], 14):
            raise ValueError("Need 29 body actions and 14 neck/Revo2 targets")
        return self._command(a, offset, other)


class PassthroughAction(StandingAction):
    mode = "passthrough"
    action_dim = 31

    def command(self, a, offset, reference=None, hand_angles=None):
        if a.shape[-1] != self.action_dim or hand_angles is None or hand_angles.shape != (*a.shape[:-1], 12):
            raise ValueError("Need 31 policy actions and 12 angles decoded from the same token")
        return self._command(a, offset, hand_angles)


ACTIONS = {cls.mode: cls for cls in (PassthroughAction, BodyAction)}
