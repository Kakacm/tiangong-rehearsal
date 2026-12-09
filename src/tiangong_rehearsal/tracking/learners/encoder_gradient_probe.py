"""Attribute a body actor update without writing to the live parameters or optimizer state."""

import copy

import torch
import torch.distributed as dist


def global_gradient(loss, parameters):
    """Densify unused parameters so the two terms share the same distributed layout."""
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    flat = torch.cat([
        (g if g is not None else torch.zeros_like(p)).flatten() for p, g in zip(parameters, gradients)
    ])
    if dist.is_initialized():
        dist.all_reduce(flat)
        flat.div_(dist.get_world_size())
    return flat


def clip_coefficient(norm):
    # Same 1.0 global norm cap and epsilon as the real actor's clip_grad_norm_.
    return (1.0 / (norm + 1e-6)).clamp(max=1.0)


class EncoderGradientProbe:
    """Measure pre-clip component gradients and replay a single update on disposable encoder copies."""

    def __init__(self, policy, optimizers, panel_features=None):
        if policy.encoders != ("robot",) or set(policy.aux_weights) != {"recon"}:
            raise ValueError("Split attribution is defined for the body-only reconstruction objective")
        self.policy = policy
        self.optimizers = optimizers
        self.panel = panel_features
        self.parameters = tuple(policy.parameters())
        self.encoder = policy.robot
        ids = {id(p) for p in self.encoder.parameters()}
        self.encoder_indices = [i for i, p in enumerate(self.parameters) if id(p) in ids]
        self.sizes = [p.numel() for p in self.parameters]
        self.metrics = {"updated": 0, "track_encoder_l2": 0.0, "recon_encoder_l2": 0.0}
        self.before_values = {}

    def encoder_part(self, flat):
        parts = flat.split(self.sizes)
        return torch.cat([parts[i] for i in self.encoder_indices])

    @torch.no_grad()
    def values(self, encoder):
        h = encoder(self.panel)
        levels = self.policy.levels(self.policy.code(h))
        return torch.stack((h.abs().mean(), ((levels == 0) | (levels == 31)).float().mean()))

    @torch.no_grad()
    def trial(self, direction):
        """One same-state Adam/Muon step. The full-policy clip factor was applied by the caller."""
        shadow = copy.deepcopy(self.encoder)
        pairs = dict(zip(self.encoder.parameters(), shadow.parameters()))
        gradients = direction.split([p.numel() for p in shadow.parameters()])
        for p, g in zip(shadow.parameters(), gradients):
            p.grad = g.view_as(p).clone()
        for live in self.optimizers:
            groups = []
            for group in live.param_groups:
                selected = [pairs[p] for p in group["params"] if p in pairs]
                if selected:
                    options = copy.deepcopy({k: v for k, v in group.items() if k != "params"})
                    groups.append(dict(options, params=selected))
            if not groups:
                continue
            optimizer = type(live)(groups)
            for src, dst in pairs.items():
                if src in live.state:
                    optimizer.state[dst] = copy.deepcopy(live.state[src])
            optimizer.step()
        return self.values(shadow)

    def before(self, tracking_loss, reconstruction_loss):
        track = global_gradient(tracking_loss, self.parameters)
        recon = global_gradient(reconstruction_loss, self.parameters)
        if self.panel is None:
            return
        g_track, g_recon = self.encoder_part(track), self.encoder_part(recon)
        # Work in double for dot products when FSQ's backward gradients get very small.
        t, r = g_track.double(), g_recon.double()
        tn, rn = t.norm(), r.norm()
        radial = self.encoder(self.panel).abs().mean()
        radial_grad = torch.cat([g.flatten() for g in torch.autograd.grad(radial, tuple(self.encoder.parameters()))]).double()
        self.metrics = {
            "updated": 1,
            "track_encoder_l2": tn.item(),
            "recon_encoder_l2": rn.item(),
            "gradient_cosine": (t.dot(r) / (tn * rn).clamp_min(1e-75)).item(),
            "track_outward_raw": -radial_grad.dot(t).item(),
            "recon_outward_raw": -radial_grad.dot(r).item(),
        }
        # Counterfactuals include the same incoming moments, full-policy norm clipping and element clipping.
        self.expected = ((g_track + g_recon) * clip_coefficient((track + recon).norm())).clamp(-0.1, 0.1)
        self.before_values = {
            "pre": self.values(self.encoder),
            "carry": self.trial(torch.zeros_like(g_track)),
            "track": self.trial((g_track * clip_coefficient(track.norm())).clamp(-0.1, 0.1)),
            "recon": self.trial((g_recon * clip_coefficient(recon.norm())).clamp(-0.1, 0.1)),
        }

    @torch.no_grad()
    def after(self):
        if self.panel is None:
            return
        post = self.values(self.encoder)
        pre, carry, track, recon = (self.before_values[k] for k in ("pre", "carry", "track", "recon"))
        # Split joint, nonlinear optimizer effects symmetrically over the two component orders.
        marginal_track = ((track - carry) + (post - recon)) * 0.5
        marginal_recon = ((recon - carry) + (post - track)) * 0.5
        for i, key in enumerate(("mean_abs", "outer_fraction")):
            for name, change in (("carry", carry-pre), ("track", marginal_track),
                                 ("recon", marginal_recon), ("actual", post-pre),
                                 ("track_only_minus_carry", track-carry), ("recon_only_minus_carry", recon-carry)):
                self.metrics[f"{name}_{key}_delta"] = change[i].item()
        actual_grad = torch.cat([p.grad.flatten() for p in self.encoder.parameters()])
        self.metrics["clipped_grad_split_max_error"] = (actual_grad-self.expected).abs().max().item()
        self.before_values.clear()
        del self.expected
