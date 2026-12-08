from dataclasses import dataclass
import torch
from torch import Tensor, nn

from .dit_backbone import MultiStreamDiT
from .heads import StateEncoder, KeyframeHead, ActionHead, MotionDecodeHead, ProgressHead


@dataclass
class Streams:
    kf_vis: Tensor
    kf_mot: Tensor
    action: Tensor
    fut_vis: Tensor | None = None


@dataclass
class FlowTimes:
    obs: Tensor
    keyframe: Tensor
    action: Tensor
    world: Tensor


@dataclass
class Prediction:
    velocity: Streams
    prog_logits: Tensor
    robot_motion: Tensor | None
    smpl_motion: Tensor | None


class WAMModel(nn.Module):
    def __init__(self, cfg, load_pretrained=True):
        super().__init__()
        self.cfg = cfg
        d, m = cfg.model.hidden_size, cfg.model
        if m.init == "cosmos_predict2_5":
            from .dit_cosmos import CosmosStreamDiT

            self.dit = CosmosStreamDiT(cfg, load_pretrained)
        else:
            self.dit = MultiStreamDiT(cfg, load_pretrained)
        self.state = StateEncoder(d, m.state_tokens)
        self.keyframe = KeyframeHead(d, cfg.codec.action_dim + 58, m.kf_motion_tokens)
        self.action = ActionHead(d, cfg.codec.action_dim)
        self.motion = MotionDecodeHead(cfg) if m.enable_robot_motion_head or m.enable_smpl_motion_head else None
        self.progress = ProgressHead(d)
        self.prog_query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.views = nn.Embedding(m.max_views, d)
        self.types = nn.Embedding(7, d)
        if m.init == "cosmos_predict2_5":
            # Newly learned stream and camera offsets start at the native patch embedding.
            nn.init.zeros_(self.views.weight)
            nn.init.zeros_(self.types.weight)

    def forward(self, obs, noisy, times, cache=None):
        b, v = obs.view_mask.shape
        d, p = self.cfg.model.hidden_size, self.cfg.codec.patch
        dev = obs.proprio.device
        chunks, coords, masks, tags, clocks = [], [], [], [], []
        sizes = {}

        def add(name, x, group, kind, sigma, pos=None, valid=None):
            n = x.shape[1]
            chunks.append(x + self.types.weight[kind].to(x))
            if pos is None:
                t = torch.arange(n, device=dev)
                pos = torch.stack((t, torch.full_like(t, -1), torch.full_like(t, -1)), -1)
            coords.append(pos)
            masks.append(torch.ones(b, n, device=dev, dtype=torch.bool) if valid is None else valid)
            tags.append(torch.full((n,), group, device=dev))
            clocks.append(sigma.reshape(b, -1).expand(b, n))
            sizes[name] = n

        def visual(name, z, group, kind, time, start):
            _, _, t, _, h, w = z.shape
            h, w = h // p, w // p
            x = self.dit.encode_pixels(z.float(), p, group == 0).view(b, v, t * h * w, d)
            x = x + self.views.weight[:v].to(x)[None, :, None]
            pos = torch.cartesian_prod(
                torch.arange(start, start + t, device=dev), torch.arange(h, device=dev), torch.arange(w, device=dev)
            ).repeat(v, 1)
            add(name, x.flatten(1, 2), group, kind, time, pos, obs.view_mask.repeat_interleave(t * h * w, -1))

        if obs.vis_latent is None:
            raise ValueError("WAMModel requires encoded observation video")
        skip = cache is not None and bool(cache.observation)
        if skip:
            _, _, t, _, h, w = obs.vis_latent.shape
            valid = obs.view_mask.repeat_interleave(t * (h // p) * (w // p), -1)
            state_valid = torch.ones(b, self.cfg.model.state_tokens, device=dev, dtype=torch.bool)
            masks.append(torch.cat((valid, state_valid), 1))
            obs_len = masks[0].shape[1]
            tags.append(torch.zeros(obs_len, device=dev, dtype=torch.long))
        else:
            visual("context", obs.vis_latent, 0, 0, times.obs, 0)
            add("state", self.state(obs.proprio), 0, 1, times.obs * 0)
            obs_len = sum(sizes.values())
        visual("kf_vis", noisy.kf_vis, 1, 2, times.keyframe, 0)
        km = self.keyframe.encode(noisy.kf_mot).reshape(b, -1, d)
        add("kf_mot", km, 1, 3, times.keyframe)
        add("prog", self.prog_query.expand(b, -1, -1), 1, 4, times.obs * 0)
        add("action", self.action.encode(noisy.action), 2, 5, times.action)
        if noisy.fut_vis is not None:
            visual("fut_vis", noisy.fut_vis, 3, 0, times.world, obs.vis_latent.shape[2])
            if self.motion is not None:
                add("motion", self.motion.query.expand(b, -1, -1), 3, 6, times.world)
        hidden = self.dit(
            torch.cat([part.to(chunks[0].dtype) for part in chunks], 1),
            torch.cat(clocks, 1),
            torch.cat(coords),
            torch.cat(tags),
            torch.cat(masks, 1),
            obs.instruction_emb,
            obs.instruction_mask,
            obs_len,
            cache,
        )
        out = dict(zip(sizes, hidden.split(list(sizes.values()), dim=1), strict=True))

        def image(name, like):
            return self.dit.decode_pixels(out[name], like.shape, p)

        velocity = Streams(
            image("kf_vis", noisy.kf_vis),
            self.keyframe.decode(out["kf_mot"].flatten(1)),
            self.action.decode(out["action"]),
            image("fut_vis", noisy.fut_vis) if "fut_vis" in out else None,
        )
        robot, smpl = self.motion(out["motion"]) if "motion" in out else (None, None)
        return Prediction(velocity, self.progress(out["prog"][:, 0]), robot, smpl)


def build_model(cfg):
    return WAMModel(cfg)
