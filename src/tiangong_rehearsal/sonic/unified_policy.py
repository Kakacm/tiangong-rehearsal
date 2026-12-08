from pathlib import Path
import torch
from torch import nn

from ..tracking.asset import sha
from ..tracking.models.sonic import BodySonic, block, body_features
from ..wam.contracts.deploy_contract import ContractMismatchError
from ..wam.tokenizers.sonic_bridge import SonicBridge
from .encoders import build_encoder


class UnifiedSonicPolicy(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        if sha(cfg.body_checkpoint) != cfg.body_sha256:
            raise ContractMismatchError(f"Checkpoint hash mismatch for {cfg.body_checkpoint}")
        anchor = BodySonic(quantized=True, head_hand_conditioning=True, current_head_hand_state=True)
        payload = torch.load(Path(cfg.body_checkpoint), map_location="cpu", weights_only=True)
        anchor.load_state_dict(payload["policy"], strict=True)
        self.anchor = anchor.eval().requires_grad_(False)
        self.bridge = SonicBridge()
        self.encoders = nn.ModuleDict(
            {"robot": self.anchor.robot, **{m: build_encoder(m, cfg) for m in cfg.modalities}}
        )
        self.smpl_kin = (
            block(32, 153, cfg.smpl_widths, time_in=2, time_out=10)
            if cfg.smpl_decoder and "smpl" in self.encoders
            else None
        )

    def code(self, h):
        with torch.autocast(h.device.type, enabled=False):
            return self.anchor.code(h.float())

    def encode_reference(self, ref, root_rotation):
        features = body_features(ref, root_rotation)
        body = self.code(self.anchor.robot(features.contiguous()))
        return self.bridge.from_reference(body.flatten(-2), ref["q"][..., 0, 29:])

    def encode_modality(self, modality, motion, servo_rad):
        body = self.code(self.encoders[modality](motion)).flatten(-2)
        return self.bridge.from_reference(body, servo_rad)

    def step_controller_50hz(self, body_fsq, history):
        if body_fsq.shape[-1] != 64 or history.shape[-2:] != (10, 121):
            raise ValueError("Expected 64 body FSQ coordinates and 10 x 121 measured proprio history")
        if not torch.isfinite(body_fsq).all() or not torch.isfinite(history).all():
            raise ValueError("Nonfinite body action or measured history")
        return self.anchor.execute(body_fsq, history)


def build_policy(cfg):
    policy = UnifiedSonicPolicy(cfg)
    if cfg.unified_checkpoint:
        if sha(cfg.unified_checkpoint) != cfg.unified_sha256:
            raise ContractMismatchError("Unified SONIC checkpoint fingerprint mismatch")
        payload = torch.load(cfg.unified_checkpoint, map_location="cpu", weights_only=True)
        if payload["body_sha256"] != cfg.body_sha256 or payload.get("action_layout") != policy.bridge.layout:
            raise ContractMismatchError("Unified SONIC anchor provenance mismatch")
        if "unified" in payload:
            state = payload["unified"]
        else:
            state = {k.removeprefix("net."): v for k, v in payload["policy"].items()}
        policy.load_state_dict(state, strict=True)
    return policy
