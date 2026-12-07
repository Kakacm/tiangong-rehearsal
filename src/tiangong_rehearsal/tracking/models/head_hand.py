"""Supervised 2 + 6 + 6 drive tokenizer, independent of the body policy."""
from math import atanh
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..asset import HAND, HEAD
from .sonic import TokenPolicy


def joint_bounds(fk):
    if fk.drives[29:] != HEAD + HAND:
        raise ValueError("Unexpected neck/Revo2 drive order")
    limits = {n: fk.model.joint(n).range.copy() for n in HEAD + HAND}
    for follower, (drive, scale) in fk.meta["followers"].items():
        if drive in limits:
            lo, hi = sorted(fk.model.joint(follower).range / scale)
            limits[drive] = [max(lo, limits[drive][0]), min(hi, limits[drive][1])]
    bounds = np.array(list(limits.values()))
    if not np.allclose(bounds[2:8], bounds[8:]):
        raise ValueError("Shared hand encoder expects matching flexion ranges")
    return torch.as_tensor(bounds, dtype=torch.float32)


def mlp(inputs, outputs, width):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, outputs))


class JointSlot(nn.Module):
    def __init__(self, n, slots, width, hand, quantized):
        super().__init__()
        self.n, self.hand, self.quantized = n, hand, quantized
        self.encoder = mlp(20*n + int(hand), slots-n, width)
        self.window = mlp(slots + int(hand), 20*n, width)
        self.next = nn.Linear(slots + int(hand), n)
        nn.init.zeros_(self.next.weight)
        nn.init.zeros_(self.next.bias)
        self.fsq = TokenPolicy._quantizer()

    def digits(self, value):
        # Two base-32 digits per joint preserve sub-degree next targets inside the finite token.
        value = value.clamp(0, 1) * 1023
        coarse = ((value.detach()+.5)/32).floor().clamp(0, 31)
        fine = (value-32*coarse).clamp(0, 31)
        digits = torch.cat((coarse, fine), -1)
        if self.quantized:
            half = 15.5 * 1.001  # inverse of FSQ.bound before rounding
            logits = torch.atanh((digits-15.5)/half) - atanh(.5/half)
            return self.fsq.quantize(logits)
        return ((digits-16)/16).clamp(-.999999, .999999).atanh().tanh()

    def encode(self, x, side):
        inputs = x.flatten(-2)
        if self.hand:
            inputs = torch.cat((inputs, side), -1)
        correction, context = self.encoder(inputs).split((self.n, self.encoder[-1].out_features-self.n), -1)
        q, v = x.split(self.n, -1)
        # A 20 ms point on the cubic between the first two 100 ms-spaced reference samples.
        estimate = .896*q[..., 0, :] + .104*q[..., 1, :] + .128*v[..., 0, :] - .032*v[..., 1, :]
        command = self.digits(estimate + .01*correction)
        context = self.fsq.quantize(context) if self.quantized else context.tanh()
        return torch.cat((command, context), -1)

    def decode(self, token, side, reconstruct):
        inputs = torch.cat((token, side), -1) if self.hand else token
        coarse, fine = (16*token[..., :2*self.n] + 16).split(self.n, -1)
        command = (32*coarse+fine)/1023 + self.next(inputs)/1023
        if not reconstruct:
            return command, None
        window = self.window(inputs).unflatten(-1, (10, 2*self.n))
        q, v = window.split(self.n, -1)
        return command, torch.cat((q+command.detach().unsqueeze(-2), v), -1)


class HeadHandTokenizer(nn.Module):
    def __init__(self, bounds, width=128, quantized=True):
        super().__init__()
        self.register_buffer("bounds", torch.as_tensor(bounds, dtype=torch.float32).clone())
        if self.bounds.shape != (14, 2) or not (self.bounds[:, 1] > self.bounds[:, 0]).all():
            raise ValueError("Expected 14 ordered joint limits")
        self.config = dict(width=width, quantized=quantized)
        self.neck = JointSlot(2, 8, width, False, quantized)
        self.hand = JointSlot(6, 16, width, True, quantized)

    def features(self, q, qd):
        lo, hi = self.bounds.unbind(-1)
        pos, vel = (q-lo)/(hi-lo), 0.1*qd/(hi-lo)
        neck = torch.cat((pos[..., :2], vel[..., :2]), -1)
        hands = torch.cat((pos[..., 2:].unflatten(-1, (2, 6)), vel[..., 2:].unflatten(-1, (2, 6))), -1)
        return neck, hands.transpose(-3, -2)

    def forward(self, q, qd, reconstruct=False):
        neck, hands = self.features(q, qd)
        side = hands.new_tensor([-1., 1.]).expand(*hands.shape[:-3], 2).unsqueeze(-1)
        hn = self.neck.encode(neck, None)
        hh = self.hand.encode(hands, side)
        tokens = torch.cat((hn, hh.flatten(-2)), -1)
        commands, windows = self.decode(tokens, reconstruct)
        if reconstruct:
            return tokens, commands, windows
        return tokens, commands

    def decode(self, tokens, reconstruct=False):
        n, h = tokens.split((8, 32), -1)
        h = h.unflatten(-1, (2, 16))
        side = h.new_tensor([-1., 1.]).expand(*h.shape[:-2], 2).unsqueeze(-1)
        nc, nw = self.neck.decode(n, None, reconstruct)
        hc, hw = self.hand.decode(h, side, reconstruct)
        lo, hi = self.bounds.unbind(-1)
        commands = lo + (hi-lo)*torch.cat((nc, hc.flatten(-2)), -1).clamp(0, 1)
        return commands, (nw, hw)

    def loss(self, batch):
        q, v, visible, target, next_visible = batch
        _, command, (nw, hw) = self(q, v, reconstruct=True)
        span = self.bounds[:, 1]-self.bounds[:, 0]
        error = ((command-target)/span).abs()
        n, h = self.features(q, v)
        def masked(x, mask):
            return (x*mask).sum()/mask.sum().clamp_min(1)
        next_error = error[..., :2].mean() + masked(error[..., 2:].unflatten(-1, (2, 6)).mean(-1),
                                                    visible[..., 0, :] & next_visible)
        window = (nw-n).square().mean() + masked((hw-h).square().mean(-1), visible.transpose(-2,-1))
        return next_error, window


def load_tokenizer(path, device="cpu"):
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    if payload["drives"] != HEAD + HAND:
        raise ValueError("Head/hand checkpoint has a different drive order")
    model = HeadHandTokenizer(payload["state"]["bounds"], **payload["config"]).to(device)
    model.load_state_dict(payload["state"])
    return model.eval().requires_grad_(False)
