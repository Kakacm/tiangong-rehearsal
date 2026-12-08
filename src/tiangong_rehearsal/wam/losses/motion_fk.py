import torch
from torch.nn import functional as F

from .flow_matching import mean_valid


def rotation6d(x):
    with torch.autocast(x.device.type, enabled=False):
        a, b = x.float().reshape(*x.shape[:-1], 2, 3).unbind(-2)
        axes = torch.eye(3, device=x.device)
        a = F.normalize(torch.where(a.norm(dim=-1, keepdim=True) > 1e-6, a, axes[0]), dim=-1)
        b = b - (a * b).sum(-1, keepdim=True) * a
        # Extend Gram-Schmidt to zero or collinear network outputs.
        axis = axes[a.abs().argmin(-1)]
        fallback = axis - (a * axis).sum(-1, keepdim=True) * a
        b = F.normalize(torch.where(b.norm(dim=-1, keepdim=True) > 1e-6, b, fallback), dim=-1)
        return torch.stack((a, b, torch.cross(a, b, dim=-1)), -1)


def orthogonalize(x):
    return rotation6d(x)[..., :, :2].transpose(-1, -2).flatten(-2)


def physical_motion(stats, name, normalized):
    x = stats.denormalize(name, normalized.float())
    if name == "robot_motion":
        return torch.cat((x[..., :46], orthogonalize(x[..., 46:52]), x[..., 52:]), -1)
    return torch.cat((x[..., :3], orthogonalize(x[..., 3:].unflatten(-1, (-1, 6))).flatten(-2)), -1)


def motion_loss(pred, batch, stats):
    loss = pred.prog_logits.new_zeros((), dtype=torch.float32)
    if pred.robot_motion is not None:
        p, t = pred.robot_motion.float(), batch.robot_motion
        mask = batch.robot_motion_mask
        delta = F.smooth_l1_loss(p, t, reduction="none")
        loss = mean_valid(torch.cat((delta[..., :46], delta[..., 52:]), -1), mask)
        a, b = (rotation6d(stats.denormalize("robot_motion", x)[..., 46:52]) for x in (p, t))
        loss = loss + mean_valid((a - b).square(), mask)
    if pred.smpl_motion is not None:
        loss = loss + mean_valid(
            F.smooth_l1_loss(pred.smpl_motion.float(), batch.smpl_motion, reduction="none"), batch.smpl_motion_mask
        )
    return loss


def fk_consistency(action, motion, mask, sonic, bridge, stats):
    with torch.autocast(action.device.type, enabled=False):
        body = sonic.anchor.kin(action[..., :64].float().unflatten(-1, (2, 32)).contiguous())[..., 0, :29]
        hh = bridge.radians(action[..., 64:]) if bridge.dim == 78 else bridge.tokenizer.decode(action[..., 64:])[0]
        q = torch.cat((body, hh), -1)
        target = stats.denormalize("robot_motion", motion.float())[..., :43]
        return mean_valid(F.smooth_l1_loss(q, target, reduction="none"), mask)
