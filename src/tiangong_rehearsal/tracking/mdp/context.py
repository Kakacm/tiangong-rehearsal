"""Tensor inputs shared by the terms of one physical or imagined transition."""

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

from torch import Tensor

from ..tasks.state import rot, split

if TYPE_CHECKING:
    from ..tasks.tiangong import TiangongTrackingTask


def wrist_camera(body_position, body_rotation, camera, camera_rotation):
    wrists = [10, 13]
    position = (body_position[..., wrists, :] - camera.unsqueeze(-2)) @ camera_rotation
    orientation = camera_rotation.mT.unsqueeze(-3) @ body_rotation[..., wrists, :, :]
    return position, orientation


@dataclass
class RewardContext:
    next_state: Tensor
    now: dict
    prev: dict
    ref: dict
    frame: Tensor
    action: Tensor
    previous_action: Tensor
    origin_xy: Tensor | None
    task: "TiangongTrackingTask"

    @cached_property
    def split(self):
        return split(self.next_state)

    @cached_property
    def next_frame(self):
        return self.frame + 1

    @cached_property
    def root(self):
        return self.ref["root_p"][self.next_frame]

    @cached_property
    def root_rotation(self):
        return self.ref["root_R"][self.next_frame]

    @cached_property
    def yaw(self):
        return rot.yaw_mat(self.split.rotation @ self.root_rotation.mT)

    @cached_property
    def target_joints(self):
        return self.ref["q"][self.next_frame]

    @cached_property
    def wrist_errors(self):
        keys = ("bp", "br", "c", "cr")
        p, R = wrist_camera(*(self.now[k] for k in keys))
        target, orientation = wrist_camera(*(self.ref[k][self.next_frame] for k in keys))
        return (p - target).square().sum(-1), R, orientation

    @cached_property
    def tip_error_sq(self):
        return (self.now["tips"] - self.ref["tips"][self.next_frame]).square().sum(-1)

    @cached_property
    def offset_sq(self):
        if self.origin_xy is None:
            raise ValueError("Standing rewards require the physical episode reset XY")
        return (self.split.position[..., :2] - self.origin_xy).square().sum(-1)
