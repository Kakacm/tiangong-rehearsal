"""The wire always carries native body_v5 FSQ codes. WAM can model servo positions smoothly."""

from dataclasses import dataclass
import torch
from torch import Tensor, nn

from ...tracking.models.sonic import FSQ_LEVELS


@dataclass
class SonicActionPacket:
    body_fsq: Tensor
    head_hand_fsq: Tensor
    head_hand_cmd_rad: Tensor
    subtask_progress: Tensor | None = None
    episode_progress: Tensor | None = None
    subtask_done: Tensor | None = None
    task_done: Tensor | None = None

    @property
    def tokens(self):
        return torch.cat((self.body_fsq, self.head_hand_fsq), -1)


class SonicBridge(nn.Module):
    def __init__(self, tokenizer, mode="carry_safe_continuous"):
        super().__init__()
        self.tokenizer = tokenizer
        self.mode = mode
        self.dim = {"carry_safe_continuous": 78, "direct_104d": 104}[mode]
        if not tokenizer.config["quantized"]:
            raise ValueError("The S0 wire requires the 32-level tokenizer")

    def normalize(self, rad):
        lo, hi = self.tokenizer.bounds.unbind(-1)
        return (2 * (rad - lo) / (hi - lo) - 1).clamp(-1, 1)

    def radians(self, value):
        lo, hi = self.tokenizer.bounds.unbind(-1)
        return lo + (hi - lo) * ((value.clamp(-1, 1) + 1) / 2)

    def _command_tokens(self, rad):
        # A held setpoint creates a zero-velocity ten-frame reference at this tick.
        q = rad.unsqueeze(-2).expand(*rad.shape[:-1], 10, 14)
        return self.tokenizer(q, torch.zeros_like(q))

    def from_reference(self, body_token, q_window, qd_window):
        with torch.autocast(q_window.device.type, enabled=False):
            hh, rad = self.tokenizer(q_window.float(), qd_window.float())
            tail = hh if self.dim == 104 else self.normalize(rad)
            return torch.cat((body_token.float().reshape(*rad.shape[:-1], 64), tail), -1)

    def convert(self, trunk):
        if not trunk.is_floating_point() or not torch.isfinite(trunk).all():
            raise ValueError("Expected finite floating-point action tokens")
        with torch.autocast(trunk.device.type, enabled=False):
            trunk = trunk.float()
            if trunk.shape[-1] == self.dim:
                return trunk
            body, tail = trunk[..., :64], trunk[..., 64:]
            if self.dim == 78 and tail.shape[-1] == 40:
                rad, _ = self.tokenizer.decode(tail)
                return torch.cat((body, self.normalize(rad)), -1)
            if self.dim == 104 and tail.shape[-1] == 14:
                hh, _ = self._command_tokens(self.radians(tail))
                return torch.cat((body, hh), -1)
            raise ValueError("Expected 78D or 104D action trunk")

    def to_s0_packet(self, trunk):
        x = self.convert(trunk)
        with torch.autocast(x.device.type, enabled=False):
            half = FSQ_LEVELS // 2
            codes = (x * half).round().clamp(-half, half - 1) / half
            if self.dim == 78:
                hh, rad = self._command_tokens(self.radians(x[..., 64:]))
            else:
                hh = codes[..., 64:]
                rad, _ = self.tokenizer.decode(hh)
            return SonicActionPacket(codes[..., :64], hh, rad)
