from dataclasses import dataclass, replace
import torch

from ..models.wam_model import FlowTimes, Streams


def sample_time(n, device, c, generator=None):
    if c.distribution == "uniform":
        s = torch.rand(n, device=device, generator=generator)
    elif c.distribution == "logit_normal":
        s = (torch.randn(n, device=device, generator=generator) * c.logit_std + c.logit_mean).sigmoid()
    else:
        raise ValueError(f"Unknown flow time distribution {c.distribution}")
    return c.shift * s / (1 + (c.shift - 1) * s)


def expand_time(s, x):
    return s.reshape(*s.shape, *([1] * (x.ndim - s.ndim)))


def perturb(clean, time, generator=None):
    x = clean.float()
    v = torch.randn(x.shape, device=x.device, generator=generator) - x
    return x + expand_time(time, x) * v, v


def mean_valid(error, mask):
    weights = expand_time(mask, error).expand_as(error)
    return torch.where(weights, error.float(), 0.0).sum() / weights.sum().clamp_min(1)


@dataclass
class FlowBatch:
    obs: object
    noisy: Streams
    velocity: Streams
    times: FlowTimes
    action_mask: torch.Tensor


def training_inputs(batch, cfg, generator=None):
    obs = batch.obs
    c, rtc = cfg.loss, cfg.rtc
    b, h = batch.action_mask.shape
    dev = obs.proprio.device
    sk, sa, sw = (sample_time(b, dev, c, generator) for _ in range(3))
    teacher = torch.rand(b, device=dev, generator=generator) < c.teacher_action
    sa = sa[:, None].expand(-1, h).masked_fill(teacher[:, None], 0)
    probs = torch.tensor(c.cond_probability, device=dev)
    sc = torch.tensor(c.cond_sigma, device=dev)[torch.multinomial(probs, b, True, generator=generator)]
    prefix, mask = obs.rtc_prefix, obs.rtc_mask
    if rtc.train_prefix:
        d = torch.randint(rtc.min_ticks, rtc.max_ticks + 1, (b, 1), device=dev, generator=generator)
        mask = torch.arange(h, device=dev)[None, :] < d
        prefix = batch.action_trunk + rtc.noise_std * torch.randn(
            batch.action_trunk.shape, device=dev, generator=generator
        )
    sa = sa.masked_fill(mask, 0)
    aug, _ = perturb(obs.vis_latent, sc, generator)
    obs = replace(obs, vis_latent=aug.bfloat16(), rtc_prefix=torch.where(mask[..., None], prefix, 0.0), rtc_mask=mask)
    k, kv = perturb(batch.kf_vis_latent, sk, generator)
    m, mv = perturb(batch.kf_mot_target, sk, generator)
    a, av = perturb(batch.action_trunk, sa, generator)
    f, fv = perturb(batch.fut_vis_latent, sw, generator)
    return FlowBatch(
        obs,
        Streams(k, m, torch.where(mask[..., None], prefix, a), f),
        Streams(kv, mv, av, fv),
        FlowTimes(sc, sk, sa, sw),
        batch.action_mask & ~mask & ~teacher[:, None],
    )
