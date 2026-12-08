"""Capture times in ns. Future motion is standardized [q, root xyz, root 6D, wrists].
Keyframe motion carries [SONIC token, q, root 6D, root xyz, wrists] in radians and metres.
"""

from dataclasses import dataclass, fields, replace
import torch
from torch import Tensor

from ...tracking.tasks.state import proprio_dim


def tensor(name, value, shape, dtype):
    if not isinstance(value, Tensor) or tuple(value.shape) != tuple(shape) or value.dtype != dtype:
        raise ValueError(f"{name} must be {shape} {dtype}")
    if value.is_floating_point() and not torch.isfinite(value).all():
        raise ValueError(f"Nonfinite {name}")


class TensorBatch:
    def to(self, device):
        return replace(
            self, **{f.name: v.to(device) for f in fields(self) if isinstance(v := getattr(self, f.name), Tensor)}
        )


@dataclass
class WAMObservationBatch(TensorBatch):
    anchor_ns: Tensor
    image_ns: Tensor
    proprio_ns: Tensor
    proprio: Tensor
    view_mask: Tensor
    instruction_emb: Tensor
    instruction_mask: Tensor
    rtc_prefix: Tensor
    rtc_mask: Tensor
    images: Tensor | None = None
    vis_latent: Tensor | None = None

    def validate(self, cfg):
        g, c = cfg.grid, cfg.codec
        b, v = self.view_mask.shape
        if not 1 <= v <= cfg.model.max_views:
            raise ValueError(f"Expected 1 to {cfg.model.max_views} camera slots, got {v}")
        length = self.instruction_emb.shape[1]
        tensor("anchor_ns", self.anchor_ns, (b,), torch.int64)
        tensor("view_mask", self.view_mask, (b, v), torch.bool)
        for name, n, step in (("image_ns", g.history, g.dt_vis_ms * 1_000_000), ("proprio_ns", 10, g.dt_ns)):
            ns = getattr(self, name)
            tensor(name, ns, (b, n), torch.int64)
            grid = self.anchor_ns[:, None] + (torch.arange(n, device=ns.device) + 1 - n) * step
            if (ns > grid).any() or (ns.diff() <= 0).any() or (grid - ns >= step).any():
                raise ValueError(f"Noncausal, reversed, or stale {name}")
        if self.images is None and self.vis_latent is None:
            raise ValueError("Missing visual observations")
        if self.images is not None:
            tensor("images", self.images, (b, v, g.history, 3, g.height, g.width), torch.uint8)
        if self.vis_latent is not None:
            tensor(
                "vis_latent",
                self.vis_latent,
                (b, v, 2, c.latent_channels, g.height // c.spatial_stride, g.width // c.spatial_stride),
                torch.bfloat16,
            )
        tensor("proprio", self.proprio, (b, 10, proprio_dim(29, True)), torch.float32)
        tensor("instruction_emb", self.instruction_emb, (b, length, c.language_dim), torch.bfloat16)
        tensor("instruction_mask", self.instruction_mask, (b, length), torch.bool)
        if not self.view_mask.any(-1).all() or not self.instruction_mask.any(-1).all():
            raise ValueError("Each sample needs a visible view and a T1 instruction")
        tensor("rtc_prefix", self.rtc_prefix, (b, g.horizon, c.action_dim), torch.float32)
        tensor("rtc_mask", self.rtc_mask, (b, g.horizon), torch.bool)
        if (self.rtc_mask[:, 1:] & ~self.rtc_mask[:, :-1]).any():
            raise ValueError("RTC commitment must be a contiguous prefix")


@dataclass
class WAMSupervisionBatch(TensorBatch):
    obs: WAMObservationBatch
    kf_vis_latent: Tensor
    has_kf_vis: Tensor
    kf_mot_target: Tensor
    has_kf_mot: Tensor
    progress: Tensor
    done: Tensor
    has_subtask: Tensor
    action_trunk: Tensor
    action_mask: Tensor
    fut_vis_latent: Tensor
    has_fut_vis: Tensor
    robot_motion: Tensor
    robot_motion_mask: Tensor
    smpl_motion: Tensor
    smpl_motion_mask: Tensor

    def to(self, device):
        return replace(super().to(device), obs=self.obs.to(device))

    def validate(self, cfg):
        self.obs.validate(cfg)
        g, c = cfg.grid, cfg.codec
        b, v = self.obs.view_mask.shape
        for name, shape in (
            ("has_subtask", (b,)),
            ("has_kf_vis", (b, v)),
            ("has_fut_vis", (b, v)),
            ("has_kf_mot", (b,)),
            ("action_mask", (b, g.horizon)),
            ("robot_motion_mask", (b, g.horizon)),
            ("smpl_motion_mask", (b, g.horizon)),
        ):
            tensor(name, getattr(self, name), shape, torch.bool)
        for name, steps in (("kf_vis_latent", 1), ("fut_vis_latent", g.future_frames // 4)):
            tensor(
                name,
                getattr(self, name),
                (b, v, steps, c.latent_channels, g.height // c.spatial_stride, g.width // c.spatial_stride),
                torch.bfloat16,
            )
        for name, shape in (
            ("progress", (b, 2)),
            ("done", (b, 2)),
            ("kf_mot_target", (b, c.action_dim + 58)),
            ("action_trunk", (b, g.horizon, c.action_dim)),
            ("robot_motion", (b, g.horizon, 58)),
            ("smpl_motion", (b, g.horizon, 153)),
        ):
            tensor(name, getattr(self, name), shape, torch.float32)
        if ((self.progress < 0) | (self.progress > 1)).any() or ((self.done != 0) & (self.done != 1)).any():
            raise ValueError("Invalid progress or completion label")
        if (self.action_trunk.abs() > 1.00001).any():
            raise ValueError("Action outside normalized SONIC range")
