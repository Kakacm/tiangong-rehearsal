import torch


def fall_margins(position, rotation, target_position, target_rotation):
    height = (position[..., 2] - target_position[..., 2]).abs()
    tilt = (rotation[..., 2, 2] - target_rotation[..., 2, 2]).abs()
    return height, tilt


def terminations(ctx, cfg):
    height, tilt = fall_margins(ctx.split.position, ctx.split.rotation, ctx.root, ctx.root_rotation)
    fall = (height > cfg.height_limit) | (tilt > cfg.tilt_limit)
    alive = torch.sigmoid((cfg.height_limit - height) / cfg.height_width)
    alive = alive * torch.sigmoid((cfg.tilt_limit - tilt) / cfg.tilt_width)
    if cfg.drift_limit is not None:
        drift = (ctx.offset_sq + 1e-12).sqrt()
        fall = fall | (drift > cfg.drift_limit)
        alive = alive * torch.sigmoid((cfg.drift_limit - drift) / cfg.drift_width)
    return fall, alive
