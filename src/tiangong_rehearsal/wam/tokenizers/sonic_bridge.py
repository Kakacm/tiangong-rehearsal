"""Tiangong action targets: 64 body FSQ coordinates and 14 continuous servo positions."""

from dataclasses import dataclass
import hashlib

import torch
from torch import Tensor, nn

from ...tracking.models.head_hand import joint_bounds
from ...tracking.models.sonic import FSQ_LEVELS
from ...tracking.tasks.kinematics import Kinematics


@dataclass
class SonicActionPacket:
    body_fsq: Tensor
    head_hand_cmd_rad: Tensor
    subtask_progress: Tensor | None = None
    episode_progress: Tensor | None = None
    subtask_done: Tensor | None = None
    task_done: Tensor | None = None

    @property
    def wire(self):
        return torch.cat((self.body_fsq, self.head_hand_cmd_rad), -1)


class SonicBridge(nn.Module):
    dim = 78
    layout = "body64_servo14_frame_v2"

    def __init__(self):
        super().__init__()
        self.register_buffer("bounds", joint_bounds(Kinematics()), persistent=False)

    @property
    def bounds_sha256(self):
        data = self.bounds.detach().cpu().numpy().astype("<f4").tobytes()
        return hashlib.sha256(data).hexdigest()

    def normalize(self, rad):
        lo, hi = self.bounds.unbind(-1)
        return (2 * (rad.float() - lo) / (hi - lo) - 1).clamp(-1, 1)

    def radians(self, value):
        lo, hi = self.bounds.unbind(-1)
        return lo + (hi - lo) * ((value.float().clamp(-1, 1) + 1) / 2)

    def from_reference(self, body, servo_rad):
        return torch.cat((body.float(), self.normalize(servo_rad)), -1)

    def from_wire(self, wire):
        self.validate(wire)
        return self.from_reference(wire[..., :64], wire[..., 64:])

    def validate(self, action):
        if action.shape[-1] != self.dim or not action.is_floating_point() or not torch.isfinite(action).all():
            raise ValueError("Expected a finite 78D floating-point action")

    def to_s0_packet(self, trunk):
        self.validate(trunk)
        half = FSQ_LEVELS // 2
        body = (trunk[..., :64].float() * half).round().clamp(-half, half - 1) / half
        return SonicActionPacket(body, self.radians(trunk[..., 64:]))
