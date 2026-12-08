"""TrackingRunner adapter for S0-B. Each lane keeps one encoder until its next reset."""

import torch
from torch import nn

from ..tracking.models.sonic import body_features, policy_from_config
from .config import load_sonic_config
from .unified_policy import build_policy


class SuperMimicPolicy(nn.Module):
    token_dim, proprio_dim, action_dim, head_hand_token_dim = 64, 121, 29, 0

    def __init__(self, net):
        super().__init__()
        self.net = net
        cfg = net.cfg
        self.encoders = tuple(k for k, weight in cfg.rollout_mixture.items() if weight > 0)
        if not self.encoders or self.encoders[0] != "robot" or set(self.encoders[1:]) - net.encoders.keys():
            raise ValueError("Rollouts require the robot teacher and configured sensor branches")
        self.register_buffer("mixture", torch.tensor([cfg.rollout_mixture[m] for m in self.encoders]), persistent=False)
        self.aux_weights = {"align": cfg.align, "recon": cfg.recon}
        net.anchor.control.requires_grad_(True)

    def commands(self, ref, root_rotation, history, branch, auxiliary=False, per_sample=False):
        body = body_features(ref, root_rotation)
        teacher = self.net.anchor.robot(body.contiguous())
        token = self.net.code(teacher)
        losses = {k: teacher.new_zeros(teacher.shape[:-2]) for k in self.aux_weights}
        for i, name in enumerate(self.encoders[1:], 1):
            h = self.net.encoders[name](ref[name])
            active = branch == i
            z = self.net.code(h)
            token = torch.where(active[..., None, None], z, token)
            if auxiliary:
                losses["align"] += (h - teacher.detach()).square().mean((-1, -2)) * active
                losses["recon"] += (self.net.anchor.kin(z.contiguous()) - body).square().mean((-1, -2)) * active
        action = self.net.anchor.execute(token.flatten(-2), history)
        return action, None, losses if per_sample else {k: v.mean() for k, v in losses.items()}

    def actor_optimizer(self):
        cfg = self.net.cfg
        groups = [
            {"params": self.net.anchor.control.parameters(), "initial_lr": cfg.control_lr, "lr": cfg.control_lr},
            {"params": self.net.encoders.parameters(), "initial_lr": cfg.encoder_lr, "lr": cfg.encoder_lr},
        ]
        return torch.optim.AdamW(groups, betas=(0.9, 0.95))

    def gradient_inputs(self):
        return {m: self.net.encoders[m].body.module[0].weight for m in self.encoders[1:]}


def tracking_policy(cfg):
    if cfg.algo.unified_config is None:
        return policy_from_config(cfg)
    if (
        cfg.algo.method != "sm"
        or not cfg.task.observations.head_hand_conditioning
        or not cfg.task.observations.current_head_hand_state
        or cfg.task.action.head_hand != "reference"
    ):
        raise ValueError("Unified co-training requires the conditioned body_v5 SuperMimic task")
    return SuperMimicPolicy(build_policy(load_sonic_config(cfg.algo.unified_config)))
