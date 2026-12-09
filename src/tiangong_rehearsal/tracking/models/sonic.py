"""Paired reference encoders → shared continuous/FSQ token → control and kinematic decoders."""

import math

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn
from vector_quantize_pytorch import FSQ

from ...third_party.gear_sonic.trl.modules.base_module import BaseModule
from ..config.load import load_run_config
from .hand_features import hand_shapes, retarget_shapes
from .token_losses import AUX, passthrough_losses


ROBOT = 2 * 43 + 6
BODY = 29  # DEX legs, waist and arms; the neck and Revo2 follow their reference directly
BODY_PROPRIO = 6 + 3 * BODY
BODY_ROBOT = 2 * BODY + 6
HUMAN = 10 * 24 + 137 + 6  # leg reference, optical observations and relative root orientation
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
        self.human = block(HUMAN, encoder_dim, encoder, time_out=TOKEN_SLOTS)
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

    def __init__(self, quantized=False, small=False, token_norm="none", token_hinge_weight=0.0):
        super().__init__()
        encoder, controller = _widths(small)
        self.robot = block(BODY_ROBOT, SLOT_DIM, encoder, time_in=HISTORY, time_out=TOKEN_SLOTS)
        self.control = block(self.token_dim + HISTORY * BODY_PROPRIO, BODY, controller)
        self.kin = block(SLOT_DIM, BODY_ROBOT, encoder, time_in=TOKEN_SLOTS, time_out=HISTORY)
        self.fsq = self._quantizer()
        self.quantized = quantized
        if token_norm not in ("none", "layernorm", "rmsnorm") or not math.isfinite(token_hinge_weight) or token_hinge_weight < 0:
            raise ValueError("Invalid body token normalization or hinge weight")
        self.token_norm = token_norm
        self.aux_weights = {"recon": AUX["recon"]}
        if token_hinge_weight:
            self.aux_weights["token_hinge"] = token_hinge_weight

    def quantizer_input(self, raw):
        # Fixed unit scale and no affine parameters, independently for each slot.
        if self.token_norm == "rmsnorm":
            return F.rms_norm(raw.float(), (SLOT_DIM,), eps=1e-5)
        return F.layer_norm(raw.float(), (SLOT_DIM,)) if self.token_norm == "layernorm" else raw

    def code(self, raw):
        return super().code(self.quantizer_input(raw)).to(raw.dtype)

    def commands(self, ref, root_R, history, branch=None, auxiliary=False, per_sample=False):
        target = body_features(ref, root_R)
        raw = self.robot(target.contiguous())
        token = self.code(raw)
        action = self.control(torch.cat((token.flatten(-2), history.flatten(-2)), -1))
        losses = {}
        if auxiliary:
            reconstruction = (self.kin(token.contiguous()) - target).square().mean((-1, -2))
            losses = {"recon": reconstruction if per_sample else reconstruction.mean()}
            if "token_hinge" in self.aux_weights:
                hinge = (raw.float().abs() - 1.5).relu().square().mean((-2, -1))
                losses["token_hinge"] = hinge if per_sample else hinge.mean()
        return action, None, losses


def build_policy(mode, quantized, small, hand_weight=100.0, hand_geometry="landmarks", context_dim=16,
                 token_norm="none", token_hinge_weight=0.0):
    if mode == "body":
        return BodySonic(quantized, small, token_norm, token_hinge_weight)
    if token_norm != "none" or token_hinge_weight:
        raise ValueError("Token stability options apply only to the body encoder")
    if mode == "passthrough":
        return PassthroughSonic(quantized, small, hand_weight, hand_geometry, context_dim)
    raise ValueError(f"Unsupported action mode {mode!r}")


def policy_from_config(config):
    """Resolve saved and current run settings through the same checkpoint-compatible factory."""
    cfg = load_run_config(config)
    return build_policy(
        cfg.task.action.mode, cfg.algo.fsq, not cfg.algo.full_width, cfg.algo.hand_weight, cfg.algo.hand_geometry, cfg.algo.context_dim,
        cfg.algo.token_norm, cfg.algo.token_hinge_weight,
    )
