"""Paired reference encoders → shared continuous/FSQ token → control and kinematic decoders."""

import torch
from omegaconf import OmegaConf
from torch import nn
from vector_quantize_pytorch import FSQ

from ...third_party.gear_sonic.trl.modules.base_module import BaseModule
from .hand_features import hand_shapes, retarget_shapes
from .token_losses import AUX, passthrough_losses, token_losses


ACT = 43
PROPRIO = 6 + 3 * ACT
ROBOT = 2 * ACT + 6
BODY = 29  # DEX legs, waist and arms; the neck and Revo2 follow their reference directly
BODY_PROPRIO = 6 + 3 * BODY
BODY_ROBOT = 2 * BODY + 6
HUMAN = 10 * 24 + 23 + 6  # leg reference, optical observations and relative root orientation
TOKEN_SLOTS = 2
SLOT_DIM = 32
HAND_DIM = 16
HISTORY = 10


def block(inputs, outputs, widths, time_in=None, time_out=None):
    config = OmegaConf.create(
        {"layer_config": {"type": "MLP", "activation": "SiLU", "hidden_dims": list(widths)}}
    )
    return BaseModule(
        input_dim=inputs,
        output_dim=outputs,
        module_config_dict=config,
        num_input_temporal_dims=time_in,
        num_output_temporal_dims=time_out,
    )


def _widths(small):
    if small:
        return (256, 192, 128, 128), (384, 256, 192, 128, 96, 96)
    return (2048, 1024, 512, 512), (2048, 2048, 1024, 1024, 512, 512)


def relative_rotation_6d(ref, robot_rotation):
    relative_rotation = robot_rotation.transpose(-1, -2).unsqueeze(-3) @ ref["root_R"]
    return relative_rotation[..., :2].flatten(-2)


def body_features(ref, robot_rotation):
    """Per reference frame: 29 body angles, their velocities and the root orientation in the robot pelvis."""
    rotation_6d = relative_rotation_6d(ref, robot_rotation)
    return torch.cat((ref["q"][..., :BODY], ref["qd"][..., :BODY], rotation_6d), -1)


def features(ref, robot_rotation):
    """Build both encoder inputs relative to the current physical or imagined pelvis."""
    rotation_6d = relative_rotation_6d(ref, robot_rotation)
    robot = torch.cat((ref["q"], ref["qd"], rotation_6d), -1)
    legs = torch.cat((ref["q"][..., :12], ref["qd"][..., :12]), -1).flatten(-2)
    human = torch.cat((legs, ref["human"], rotation_6d[..., 0, :]), -1)
    return robot, human


class TokenPolicy(nn.Module):
    """Both encoders emit the same slot layout. Attribute names identify checkpoint weights."""

    token_dim = TOKEN_SLOTS * SLOT_DIM
    encoders = ("robot", "human")

    def code(self, h):
        return self.fsq.quantize(h.float()).to(h.dtype) if self.quantized else h.tanh()

    @staticmethod
    def levels(z):
        return (z * 16 + 16).round().to(torch.uint8)

    @staticmethod
    def _quantizer():
        # A 32-level scalar fits in uint8, a packed index for the entire slot overflows int64.
        return FSQ([32], return_indices=False, materialize_codebook=False)

    def actor(self, ref, root_R, history, use_human, auxiliary=False, per_sample=False):
        action, _, losses = self.commands(ref, root_R, history, use_human, auxiliary, per_sample)
        return (action, losses) if auxiliary else action


class Sonic(TokenPolicy):
    """Original 43-action interfaces used by the legacy, midpoint and residual experiments."""

    def __init__(self, quantized=True, small=False):
        super().__init__()
        encoder, controller = _widths(small)
        self.robot = block(ROBOT, SLOT_DIM, encoder, time_in=HISTORY, time_out=TOKEN_SLOTS)
        self.human = block(HUMAN, SLOT_DIM, encoder, time_out=TOKEN_SLOTS)
        self.control = block(64 + HISTORY * PROPRIO, ACT, controller)
        self.kin = block(SLOT_DIM, ROBOT, encoder, time_in=TOKEN_SLOTS, time_out=HISTORY)
        self.fsq = self._quantizer()
        self.quantized = quantized
        self.action_dim = ACT
        self.proprio_dim = PROPRIO
        self.aux_weights = AUX

    def commands(self, ref, root_R, history, branch, auxiliary=False, per_sample=False):
        target, human_input = features(ref, root_R)
        robot_latent = self.robot(target.contiguous())
        human_latent = self.human(human_input)
        token = self.code(torch.where(branch[..., None, None], human_latent, robot_latent))
        action = self.control(torch.cat((token.flatten(-2), history.flatten(-2)), -1))
        losses = {}
        if auxiliary:
            reconstructed = self.kin(token.contiguous())
            human_motion = self.kin(self.code(human_latent).contiguous())
            cycled = self.robot(human_motion.contiguous())
            losses = token_losses(target, reconstructed, robot_latent, human_latent, cycled)
            if not per_sample:
                losses = {key: value.mean() for key, value in losses.items()}
        return action, None, losses


class HandKinematics(nn.Module):
    """Decode a reference window and the next 20 ms hand targets from the same token."""

    def __init__(self, widths, context_dim=16):
        super().__init__()
        self.context_dim = context_dim
        self.motion = block(context_dim + HAND_DIM, ROBOT, widths, time_in=TOKEN_SLOTS, time_out=HISTORY)
        self.hand = nn.Sequential(
            nn.Linear(HAND_DIM, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 6)
        )

    def forward(self, z):
        return self.motion(z.contiguous())

    def next_hands(self, z):
        return self.hand(z[..., self.context_dim :]).flatten(-2)


class PassthroughSonic(TokenPolicy):
    """Each slot has an always-observed context and one hand. Only body/neck actions explore."""

    action_dim = 31
    proprio_dim = 99

    def __init__(
        self, quantized=False, small=False, hand_weight=100.0, hand_geometry="landmarks", context_dim=16
    ):
        super().__init__()
        if hand_geometry not in ("landmarks", "retarget"):
            raise ValueError("Unknown hand geometry")
        if context_dim not in (16, 32):
            raise ValueError("Expected 16 or 32 context coordinates per slot")
        self.context_dim = context_dim
        self.token_dim = TOKEN_SLOTS * (context_dim + HAND_DIM)
        self.hand_geometry = hand_geometry
        encoder, controller = _widths(small)
        # Historical checkpoints have 32 encoder outputs even when only the first 16 feed context.
        encoder_dim = context_dim + HAND_DIM if hand_geometry == "landmarks" else SLOT_DIM
        self.robot = block(ROBOT, encoder_dim, encoder, time_in=HISTORY, time_out=TOKEN_SLOTS)
        self.human = block(240 + 137 + 6, encoder_dim, encoder, time_out=TOKEN_SLOTS)
        self.robot_hand = block(120, HAND_DIM, (192, 192, 128))
        self.human_hand = block(64 if hand_geometry == "landmarks" else 99, HAND_DIM, (256, 256, 192))
        self.kin = HandKinematics(encoder, context_dim)
        self.control = block(self.token_dim + HISTORY * self.proprio_dim, self.action_dim, controller)
        self.fsq = self._quantizer()
        self.quantized = quantized
        self.aux_weights = dict(AUX, hand_next=hand_weight)

    def robot_latent(self, x):
        hand_positions = x[..., 31:43].unflatten(-1, (2, 6))
        hand_velocities = x[..., 74:86].unflatten(-1, (2, 6))
        per_hand_window = torch.cat((hand_positions, 0.1 * hand_velocities), -1).transpose(-3, -2).flatten(-2)
        context = self.robot(x.contiguous())
        shape = self.robot_hand(per_hand_window)
        if self.hand_geometry == "landmarks":
            shape = context[..., self.context_dim :] + shape
        return torch.cat((context[..., : self.context_dim], shape), -1)

    def paired(self, ref, root_R):
        target, human_input = features(ref, root_R)
        robot_latent = self.robot_latent(target)
        context = self.human(human_input)
        if self.hand_geometry == "landmarks":
            shape = context[..., self.context_dim :] + self.human_hand(hand_shapes(ref["human"]))
        else:
            shape = self.human_hand(retarget_shapes(ref["human"]))
        human_latent = torch.cat((context[..., : self.context_dim], shape), -1)
        return target, robot_latent, human_latent

    def auxiliary(self, ref, x, hr, hh, zr, zh):
        return passthrough_losses(self.kin, self.robot_latent, ref, x, hr, hh, zr, zh)

    def execute(self, z, history):
        control_input = torch.cat((z.flatten(-2), history.flatten(-2)), -1)
        return self.control(control_input), self.kin.next_hands(z)

    def commands(self, ref, root_R, history, branch, auxiliary=False, per_sample=False):
        target, robot_latent, human_latent = self.paired(ref, root_R)
        robot_token, human_token = self.code(robot_latent), self.code(human_latent)
        action, hand = self.execute(torch.where(branch[..., None, None], human_token, robot_token), history)
        losses = {}
        if auxiliary:
            losses = self.auxiliary(ref, target, robot_latent, human_latent, robot_token, human_token)
            if not per_sample:
                losses = {key: value.mean() for key, value in losses.items()}
        return action, hand, losses


class BodySonic(TokenPolicy):
    """SONIC robot-motion encoder over the 29 body joints. The neck and Revo2 are commanded outside the token."""

    action_dim = BODY
    proprio_dim = BODY_PROPRIO
    encoders = ("robot",)

    def __init__(self, quantized=False, small=False):
        super().__init__()
        encoder, controller = _widths(small)
        self.robot = block(BODY_ROBOT, SLOT_DIM, encoder, time_in=HISTORY, time_out=TOKEN_SLOTS)
        self.control = block(self.token_dim + HISTORY * BODY_PROPRIO, BODY, controller)
        self.kin = block(SLOT_DIM, BODY_ROBOT, encoder, time_in=TOKEN_SLOTS, time_out=HISTORY)
        self.fsq = self._quantizer()
        self.quantized = quantized
        self.aux_weights = {"recon": AUX["recon"]}

    def commands(self, ref, root_R, history, branch=None, auxiliary=False, per_sample=False):
        target = body_features(ref, root_R)
        token = self.code(self.robot(target.contiguous()))
        action = self.control(torch.cat((token.flatten(-2), history.flatten(-2)), -1))
        losses = {}
        if auxiliary:
            reconstruction = (self.kin(token.contiguous()) - target).square().mean((-1, -2))
            losses = {"recon": reconstruction if per_sample else reconstruction.mean()}
        return action, None, losses


def build_policy(mode, quantized, small, hand_weight=100.0, hand_geometry="landmarks", context_dim=16):
    if mode == "body":
        return BodySonic(quantized, small)
    if mode == "passthrough":
        return PassthroughSonic(quantized, small, hand_weight, hand_geometry, context_dim)
    return Sonic(quantized, small)


def policy_from_config(config):
    """Resolve saved and current run settings through the same checkpoint-compatible factory."""
    return build_policy(
        config.get("action_mode", "legacy"),
        config["fsq"],
        not config["full_width"],
        config.get("hand_weight", 100.0),
        config.get("hand_geometry", "landmarks"),
        config.get("context_dim", 16),
    )
