import torch
from torch import nn
from torch.nn import functional as F

from ...tracking.tasks.state import proprio_dim


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))


class StateEncoder(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.body_dim = proprio_dim(29)
        self.project = mlp(10 * self.body_dim + 28, d, n * d)
        self.n = n

    def forward(self, x):
        state = torch.cat((x[..., : self.body_dim].flatten(1), x[:, -1, self.body_dim :]), -1)
        return self.project(state).unflatten(-1, (self.n, -1))


class KeyframeHead(nn.Module):
    def __init__(self, d, dim, n):
        super().__init__()
        self.encode = nn.Linear(dim, d * n)
        self.decode = nn.Linear(d * n, dim)


class ActionHead(nn.Module):
    def __init__(self, d, dim):
        super().__init__()
        self.encode = mlp(dim, d, d)
        self.decode = nn.Linear(d, dim)


class MotionDecodeHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.model.hidden_size
        self.query = nn.Parameter(torch.randn(1, cfg.grid.horizon, d) * 0.02)
        self.robot = mlp(d, d, 58) if cfg.model.enable_robot_motion_head else None
        self.smpl = mlp(d, d, 153) if cfg.model.enable_smpl_motion_head else None

    def forward(self, x):
        return (self.robot(x) if self.robot is not None else None, self.smpl(x) if self.smpl is not None else None)


class ProgressHead(nn.Sequential):
    def __init__(self, d):
        super().__init__(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 4))


def patchify(z, p):
    b, v, t, c, h, w = z.shape
    return F.pixel_unshuffle(z.reshape(-1, c, h, w), p).flatten(-2).transpose(1, 2).reshape(b, -1, c * p * p)


def unpatch(x, shape, p):
    b, v, t, c, h, w = shape
    z = x.reshape(b * v * t, h // p * w // p, c * p * p).transpose(1, 2).reshape(-1, c * p * p, h // p, w // p)
    return F.pixel_shuffle(z, p).reshape(shape)
