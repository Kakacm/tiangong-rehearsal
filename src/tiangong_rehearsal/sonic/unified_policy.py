from pathlib import Path
import torch
from torch import nn

from ..tracking.asset import sha
from ..tracking.models.head_hand import load_tokenizer
from ..tracking.models.sonic import BodySonic, block, body_features
from ..wam.contracts.deploy_contract import ContractMismatchError
from ..wam.tokenizers.sonic_bridge import SonicBridge
from .encoders import build_encoder


class UnifiedSonicPolicy(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        for path, digest in ((cfg.body_checkpoint, cfg.body_sha256), (cfg.head_hand_checkpoint, cfg.head_hand_sha256)):
            if sha(path) != digest:
                raise ContractMismatchError(f"Checkpoint hash mismatch for {path}")
        anchor = BodySonic(quantized=True, small=False, head_hand_conditioning=True)
        payload = torch.load(Path(cfg.body_checkpoint), map_location="cpu", weights_only=True)
        anchor.load_state_dict(payload["policy"], strict=True)
        self.anchor = anchor.eval().requires_grad_(False)
        self.bridge = SonicBridge(load_tokenizer(cfg.head_hand_checkpoint))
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
        with torch.autocast(body.device.type, enabled=False):
            hh, _ = self.bridge.tokenizer(ref["q"][..., 29:].float(), ref["qd"][..., 29:].float())
        return torch.cat((body.flatten(-2), hh), -1)

    def encode_modality(self, modality, motion, hands=None):
        h, command = self.encoders[modality](motion, hands)
        if command is None:
            command = self.bridge.normalize(torch.zeros_like(h.flatten(-2)[..., :14]))
        return self.bridge.to_s0_packet(torch.cat((self.code(h).flatten(-2), command), -1)).tokens

    def step_controller_50hz(self, packet, history):
        if packet.shape[-1] != 104 or history.shape[-2:] != (10, 121):
            raise ValueError("Expected a native 104D packet and 10 x 121 measured proprio history")
        if not torch.isfinite(packet).all() or not torch.isfinite(history).all():
            raise ValueError("Nonfinite S0 wire or measured history")
        return self.anchor.execute(packet[..., :64], packet[..., 64:], history)


def build_policy(cfg):
    policy = UnifiedSonicPolicy(cfg)
    if cfg.unified_checkpoint:
        if sha(cfg.unified_checkpoint) != cfg.unified_sha256:
            raise ContractMismatchError("Unified SONIC checkpoint fingerprint mismatch")
        payload = torch.load(cfg.unified_checkpoint, map_location="cpu", weights_only=True)
        if payload["body_sha256"] != cfg.body_sha256 or payload["head_hand_sha256"] != cfg.head_hand_sha256:
            raise ContractMismatchError("Unified SONIC anchor provenance mismatch")
        if "unified" in payload:
            state = payload["unified"]
        else:
            state = {k.removeprefix("net."): v for k, v in payload["policy"].items()}
        policy.load_state_dict(state, strict=True)
    return policy
