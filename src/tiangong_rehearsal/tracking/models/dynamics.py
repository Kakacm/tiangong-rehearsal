"""Predict frame-local state increments from the four applied Newton substep targets."""

import itertools

import torch
import torch.distributed as dist
from torch import nn

from ..distributed import size
from ..tasks.state import invariant, matvec, rot, split, state


def mlp(dims):
    layers = []
    for i, (a, b) in enumerate(itertools.pairwise(dims)):
        layers.append(nn.Linear(a, b))
        if i < len(dims) - 2:
            layers.extend((nn.LayerNorm(b), nn.SiLU()))
    return nn.Sequential(*layers)


def delta(s, s1):
    p, R, v, w, q, qd = split(s)
    p1, R1, v1, w1, q1, qd1 = split(s1)
    H = rot.yaw_mat(R)
    return torch.cat(
        (
            matvec(H.mT, p1 - p),
            rot.so3_log(R.mT @ R1),
            matvec(R.mT, v1 - v),
            matvec(R.mT, w1 - w),
            q1 - q,
            qd1 - qd,
        ),
        -1,
    )


def integrate(s, ds):
    p, R, v, w, q, qd = split(s)
    dp, dr, dv, dw, dq, dqd = ds.split((3, 3, 3, 3, 43, 43), -1)
    return state(
        p + matvec(rot.yaw_mat(R), dp),
        R @ rot.so3_exp(dr),
        v + matvec(R, dv),
        w + matvec(R, dw),
        q + dq,
        qd + dqd,
    )


class Moments(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("var", torch.ones(n))
        self.register_buffer("count", torch.zeros(()))

    @torch.no_grad()
    def update(self, x):
        x = x.flatten(0, -2)
        v, m = torch.var_mean(x, dim=0, unbiased=False)
        n = len(x)
        if size() > 1:
            mean64 = m.double()
            moments = torch.stack((mean64, v.double() + mean64.square()))
            dist.all_reduce(moments)
            moments /= size()  # each rank contributes the same number of physical environments
            m = moments[0].to(x.dtype)
            v = (moments[1] - moments[0].square()).clamp_min(0).to(x.dtype)
            n *= size()
        ratio = n / (self.count + n)
        diff = m - self.mean
        self.var.copy_((1 - ratio) * self.var + ratio * v + (ratio * (1 - ratio)) * diff.square())
        self.mean.add_(ratio * diff)
        self.count.add_(n)

    def std(self):
        return self.var.clamp_min(1e-8).sqrt()


class Dynamics(nn.Module):
    def __init__(self, ctx_dim, width=384):
        super().__init__()
        size = 96 + 4 * 43 + ctx_dim + 6
        self.inputs = Moments(size)
        self.outputs = Moments(98)
        self.net = mlp([size, width, width, width, 98])
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer(
            "error_scale",
            torch.tensor([0.01] * 3 + [0.02] * 3 + [1.0] * 3 + [3.14] * 3 + [0.1] * 43 + [3.14] * 43),
        )

    def x(self, s, applied, context, push):
        return torch.cat((invariant(s), applied, context, push), -1)

    def step(self, s, applied, context, push):
        x = self.x(s, applied, context, push)
        # Fixed or near-constant inputs should keep the scale of physical departures bounded.
        pred = self.net(((x - self.inputs.mean) / self.inputs.std().clamp_min(0.05)).clamp(-15.0, 15.0))
        return integrate(s, pred * self.outputs.std() + self.outputs.mean)

    def norm_update(self, row):
        self.inputs.update(self.x(row["s"], row["applied"], row["context"], row["push"]))
        self.outputs.update(delta(row["s"], row["s1"]))
