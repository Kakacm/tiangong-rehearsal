"""Read-only diagnostics for the body FSQ and reference-conditioned body actions."""

import logging

import torch

from ..models.sonic import body_features
from ..tasks.state import split


class BodyTokenProbe:
    """Use the same held-out windows and neutral standing history on every update."""

    def __init__(self, held, policy, scale):
        if policy.encoders != ("robot",):
            raise ValueError("Body token diagnostics require the body policy")
        self.scale = scale[:policy.action_dim]
        # Interleave 32 positions per clip. Adjacent entries come from different clips.
        phase = torch.arange(32, device=held.starts.device)[:, None]
        self.frames = (held.starts + phase * (held.ends - held.starts) // 31).flatten()
        self.alerting = False
        self.held_shift = -1 if len(held.starts) > 1 else -len(self.frames) // 2
        self.reference = held.window(self.frames)
        self.root = torch.eye(3, device=self.scale.device).expand(len(self.frames), 3, 3)
        self.history = self.scale.new_zeros(len(self.frames), 10, policy.proprio_dim)
        self.history[:, :, 2] = -1

    @torch.no_grad()
    def measure(self, policy, ref, rotation, history, shift=-1):
        def encode(reference):
            features = body_features(reference, rotation)
            latent = policy.robot(features.contiguous())
            return latent, policy.code(latent)

        h, token = encode(ref)
        other = {k: v.roll(shift, 0) for k, v in ref.items()}
        _, swapped = encode(other)
        batch = torch.cat((token, swapped)).flatten(1)
        hist = history.repeat(2, 1, 1)
        hh = ref.get("head_hand_tokens")
        hh_batch = None if hh is None else hh.repeat(2, 1)
        a, b = policy.execute(batch, hist, hh_batch).chunk(2)
        delta = a - b
        quantizer_input = policy.quantizer_input(h).float()
        discrete = token if policy.quantized else policy.fsq.quantize(quantizer_input)
        codes = policy.levels(discrete).flatten(1)
        counts = torch.unique(codes, dim=0, return_counts=True)[1]
        magnitude = quantizer_input.abs()
        p50, p95 = magnitude.quantile(magnitude.new_tensor([0.50, 0.95])).tolist()
        return {
            "windows": len(h),
            "shadow_fsq": int(not policy.quantized),
            "raw_abs_max": h.float().abs().max().item(),
            "pre_abs_p50": p50,
            "pre_abs_p95": p95,
            "pre_abs_max": magnitude.max().item(),
            "abs_ge_10_fraction": (magnitude >= 10).float().mean().item(),
            "outer_bin_fraction": ((codes == 0) | (codes == 31)).float().mean().item(),
            "distinct_tokens": len(counts),
            "modal_fraction": counts.max().item() / len(h),
            "varying_dims": (codes.amax(0) != codes.amin(0)).sum().item(),
            "swap_action_rms": delta.square().mean().sqrt().item(),
            "swap_target_rms_rad": (delta * self.scale).square().mean().sqrt().item(),
            "swap_arm_target_rms_rad": (delta[:, 15:29] * self.scale[15:29]).square().mean().sqrt().item(),
            "swap_ref_arm_rms_rad": (ref["q"][:, 0, 15:29] - other["q"][:, 0, 15:29]).square().mean().sqrt().item(),
        }

    def record(self, policy, bank, row):
        held = self.measure(policy, self.reference, self.root, self.history, self.held_shift)
        held["outer_warning"] = int(held["outer_bin_fraction"] > 0.20)
        held["diversity_warning"] = int(2 * held["distinct_tokens"] < held["windows"])
        alert = bool(held["outer_warning"] or held["diversity_warning"])
        if alert and not self.alerting:
            logging.getLogger(__name__).warning("Body token alert: outer=%.3f, distinct=%d/%d",
                held["outer_bin_fraction"], held["distinct_tokens"], held["windows"])
        self.alerting = alert
        n = min(256, len(row["f"]))
        lanes = torch.arange(n, device=self.scale.device) * len(row["f"]) // n
        return {
            "held": held,
            "physical": self.measure(policy, bank.window(row["f"][lanes]), split(row["s"][lanes])[1], row["hist"][lanes]),
        }
