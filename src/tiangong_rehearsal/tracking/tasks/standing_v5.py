"""Inference-only body_v5 tracking with direct head/hand drives and chest feedback."""

from dataclasses import replace
from math import radians

import torch

from ..models.sonic import HEAD_HAND_TOKEN_DIM
from .reference_bank import ReferenceMotionBank
from .state import rot
from .tiangong import TrackingTask


class DirectReferenceBank(ReferenceMotionBank):
    def prepare_preview(self):
        # Each span has extra lookahead for the body encoder; hold at the evaluated span end.
        self.end_for_frame = torch.repeat_interleave(
            self.ends, self.ends.new_tensor([row["samples"] for row in self.manifest])
        )

    def window(self, frame, supervision=False):
        ref = super().window(frame, supervision)
        ref["head_hand_tokens"] = ref["q"].new_zeros((*frame.shape, HEAD_HAND_TOKEN_DIM))
        return ref


class DirectStandingV5(TrackingTask):
    def __init__(self, env, cfg, *, gain):
        if cfg.action.mode != "body" or not cfg.observations.head_hand_conditioning:
            raise ValueError("A body_v5 checkpoint with its original proprioceptive history is required")
        direct = replace(
            cfg,
            action=replace(
                cfg.action, head_hand="reference", head_hand_checkpoint=None, head_hand_checkpoint_sha256=None
            ),
            observations=replace(cfg.observations, head_hand_conditioning=False),
        )
        super().__init__(env, direct)
        self.cfg = replace(cfg, action=replace(cfg.action, head_hand="reference"))
        self.gain = gain
        names = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
        model = self.fk.model
        self.waist = [env.drives.index(name) for name in names]
        joints = [model.joint(name).id for name in names]
        self.waist_links = model.jnt_bodyid[joints].tolist()
        self.axes = self.fk.tensor(model.jnt_axis[joints])
        self.identity = torch.eye(3, device=env.device)

    def reference_bank(self, spans):
        bank = DirectReferenceBank(spans, self.fk, self.device, self.action_mode, self.reward_max)
        bank.prepare_preview()
        return bank

    def drive_command(self, action, offset, bank, next_frame, window, hand):
        cmd = super().drive_command(action, offset, bank, next_frame, window, hand)
        preview = torch.minimum(next_frame + 2, bank.end_for_frame[next_frame])
        cmd[:, 29:31] = bank.arr["q"][preview, 29:31]
        if self.gain:
            _, rotation = self.actual_fk()
            target = bank.arr["br"][next_frame, 7]
            err = rot.so3_log(target @ rotation[:, self.waist_links[-1]].mT)
            jac = (rotation[:, self.waist_links] @ self.axes[..., None]).squeeze(-1).mT
            delta = jac.mT @ torch.linalg.solve(jac @ jac.mT + 0.01 * self.identity, err.unsqueeze(-1))
            cmd[:, self.waist] += (self.gain * delta.squeeze(-1)).clamp(-radians(12), radians(12))
        return cmd.clamp(self.env.lo, self.env.hi)
