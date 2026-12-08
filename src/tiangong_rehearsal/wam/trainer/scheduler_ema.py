import math
import torch
from torch import nn


def build_optimizer(model, cfg):
    embeddings = {id(p) for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters()}
    groups = [[], []]
    for name, p in model.named_parameters():
        if p.requires_grad:
            decay = p.ndim > 1 and id(p) not in embeddings and not name.endswith("bias")
            groups[int(decay)].append(p)
    return torch.optim.AdamW(
        [dict(params=groups[0], weight_decay=0.0), dict(params=groups[1], weight_decay=cfg.weight_decay)],
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
    )


def build_schedule(opt, cfg):
    warm = min(cfg.warmup_steps, cfg.steps)
    stable = int((cfg.steps - warm) * cfg.stable_ratio / (cfg.stable_ratio + cfg.decay_ratio))

    def rate(step):
        if step < warm:
            return (step + 1) / warm
        progress = max(0.0, min(1.0, (step - warm - stable) / max(1, cfg.steps - warm - stable - 1)))
        return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * (0.5 + 0.5 * math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, rate)


@torch.no_grad()
def update_ema(ema, model, decay):
    for a, b in zip(ema.parameters(), model.parameters(), strict=True):
        a.lerp_(b.detach(), 1 - decay)
    for a, b in zip(ema.buffers(), model.buffers(), strict=True):
        a.copy_(b)
