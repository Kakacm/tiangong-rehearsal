"""All non-robot branches predict the anchor's two pre-FSQ slots and a normalized servo pose."""

import torch
from torch import nn

from ..tracking.models.sonic import block


class MotionEncoder(nn.Module):
    def __init__(self, dim, hand_dim, widths, hh_widths, steps):
        super().__init__()
        self.steps = steps
        self.body = block(dim, 32, widths, time_in=steps, time_out=2)
        self.hand = block(hand_dim, 14, hh_widths, time_in=steps)

    def forward(self, motion, hands=None):
        h = self.body(motion.contiguous())
        command = None if hands is None else self.hand(hands.contiguous()).tanh()
        return h, command


def build_encoder(name, cfg):
    dims = {
        "human_ego": (cfg.human_dim, cfg.human_hand_dim, cfg.human_widths, 10),
        "smpl": (cfg.smpl_dim, cfg.smpl_hand_dim, cfg.smpl_widths, 10),
        "teleop": (cfg.teleop_dim, cfg.teleop_hand_dim, cfg.teleop_widths, cfg.teleop_steps),
    }
    dim, hand_dim, widths, steps = dims[name]
    return MotionEncoder(dim, hand_dim, widths, cfg.hh_widths, steps)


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
            return torch.cat((root_pose, *controls, curls), -1), torch.cat((raw["head_angles"].float(), curls), -1)
        twist = raw["world_twist"].float()
        world_v, world_w = twist.split(3, -1)
        base = torch.cat((root_pose, world_v @ yaw, world_w @ yaw), -1)
        if name == "smpl":
            joints = raw["joint_rotations"].float()[..., :, :2].transpose(-2, -1).flatten(-3)
            return torch.cat((base, joints), -1), raw.get("mano_features")
        wrists = raw["wrists_world_pose"].float()
        visible = raw["hand_visible"]
        wrist_poses = []
        for side in range(2):
            pose = _pose(wrists[..., side, :, :], root_p, yaw)
            wrist_poses.append(torch.where(visible[..., side, None], pose, 0.0))
        body = torch.cat((base, *wrist_poses, visible.float()), -1)
        local = (raw["hand_points_world"].float() - wrists[..., :3, 3].unsqueeze(-2)) @ wrists[..., :3, :3]
        local = torch.where(visible[..., None, None], local, 0.0)
        hands = torch.cat((raw["head_angles"].float(), local.flatten(-3)), -1)
        return body, hands
