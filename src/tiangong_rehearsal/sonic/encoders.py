"""All non-robot branches predict the anchor's two pre-FSQ slots and a normalized servo pose."""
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
    dims = {"human_ego": (cfg.human_dim, cfg.human_hand_dim, cfg.human_widths, 10),
            "smpl": (cfg.smpl_dim, cfg.smpl_hand_dim, cfg.smpl_widths, 10),
            "teleop": (cfg.teleop_dim, cfg.teleop_hand_dim, cfg.teleop_widths, cfg.teleop_steps)}
    dim, hand_dim, widths, steps = dims[name]
    return MotionEncoder(dim, hand_dim, widths, cfg.hh_widths, steps)

