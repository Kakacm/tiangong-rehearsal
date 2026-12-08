"""All non-robot branches predict the anchor's two body pre-FSQ slots."""

import torch
from torch import nn

from ..tracking.models.sonic import block


class MotionEncoder(nn.Module):
    def __init__(self, dim, widths, steps):
        super().__init__()
        self.steps = steps
        self.body = block(dim, 32, widths, time_in=steps, time_out=2)

    def forward(self, motion):
        return self.body(motion.contiguous())


def build_encoder(name, cfg):
    dim, widths, steps = {
        "human_ego": (cfg.human_dim, cfg.human_widths, 10),
        "smpl": (cfg.smpl_dim, cfg.smpl_widths, 10),
        "teleop": (cfg.teleop_dim, cfg.teleop_widths, cfg.teleop_steps),
    }[name]
    return MotionEncoder(dim, widths, steps)


def heading(rotation):
    """Gravity-aligned heading matrix of the first pose in a reference window."""
    angle = torch.atan2(rotation[..., 0, 1, 0], rotation[..., 0, 0, 0])
    c, s = angle.cos(), angle.sin()
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, zero, s, c, zero, zero, zero, one), -1).unflatten(-1, (3, 3))


def _pose(reference, origin, heading_frame):
    pos = (reference[..., :3, 3] - origin[..., None, :]) @ heading_frame
    rotation = heading_frame.transpose(-2, -1)[..., None, :, :] @ reference[..., :3, :3]
    rot6 = rotation[..., :, :2].transpose(-2, -1).flatten(-2)
    return torch.cat((pos, rot6), -1)


def sensor_features(name, raw):
    """Build one or many native 100 ms windows from metric sensor poses, world twists and visibility."""
    first = {"human_ego": "head_world", "teleop": "hmd_world", "smpl": "pelvis_world"}[name]
    with torch.autocast(raw[first].device.type, enabled=False):
        root = raw[first].float()
        yaw = heading(root[..., :3, :3])
        root_p = root[..., 0, :3, 3]
        root_pose = _pose(root, root_p, yaw)
        if name == "teleop":
            hands = raw["controllers_world"].float().unbind(-3)
            controls = [_pose(hand, root_p, yaw) for hand in hands]
            curls = raw["finger_curls"].float()
            return torch.cat((root_pose, *controls, curls), -1)
        twist = raw["world_twist"].float()
        world_v, world_w = twist.split(3, -1)
        base = torch.cat((root_pose, world_v @ yaw, world_w @ yaw), -1)
        if name == "smpl":
            joints = raw["joint_rotations"].float()[..., :, :2].transpose(-2, -1).flatten(-3)
            return torch.cat((base, joints), -1)
        wrists = raw["wrists_world_pose"].float()
        visible = raw["hand_visible"]
        wrist_poses = []
        for side in range(2):
            pose = _pose(wrists[..., side, :, :], root_p, yaw)
            wrist_poses.append(torch.where(visible[..., side, None], pose, 0.0))
        return torch.cat((base, *wrist_poses, visible.float()), -1)
