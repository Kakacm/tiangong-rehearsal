"""50 Hz measured state and independent RGB capture clocks. Only labels read past the anchor."""

from dataclasses import fields
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from safetensors import safe_open
from safetensors.torch import load_file

from ...tracking.tasks.state import split, proprio
from ..contracts.tensors import WAMObservationBatch, WAMSupervisionBatch
from .subtask_keyframe import bind_subtask


def _clock(name, ns):
    if ns.ndim != 1 or ns.dtype != torch.int64 or not len(ns) or (ns.diff() <= 0).any():
        raise ValueError(f"Invalid or reversed {name} nanosecond clock")


def _past(clock, times):
    rows = torch.searchsorted(clock, times, right=True) - 1
    if (rows < 0).any():
        raise ValueError("Insufficient causal observation history")
    return rows


def _yaw(rotation):
    a = torch.atan2(rotation[1, 0].float(), rotation[0, 0].float())
    c, s = a.cos(), a.sin()
    z, o = c.new_zeros(()), c.new_ones(())
    return torch.stack((c, -s, z, s, c, z, z, z, o)).view(3, 3)


def _rot6(r):
    return r[..., :, :2].transpose(-1, -2).flatten(-2)


def crop_rgb(rgb, grid, crop):
    # One crop for all frames, views and the keyframe of this window.
    top, left, height, width = crop
    x = rgb[..., top : top + height, left : left + width]
    if x.shape[-2:] == (grid.height, grid.width):
        return x.contiguous()
    shape = x.shape[:-3]
    return (
        F.interpolate(
            x.reshape(-1, 3, height, width).float(),
            size=(grid.height, grid.width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        .round()
        .byte()
        .reshape(*shape, 3, grid.height, grid.width)
    )


def flatten_batch(batch):
    return {
        **{
            "obs." + f.name: getattr(batch.obs, f.name)
            for f in fields(batch.obs)
            if getattr(batch.obs, f.name) is not None
        },
        **{f.name: getattr(batch, f.name) for f in fields(batch) if f.name != "obs"},
    }


def unflatten_batch(data):
    obs = WAMObservationBatch(**{k[4:]: v for k, v in data.items() if k.startswith("obs.")})
    return WAMSupervisionBatch(obs=obs, **{k: v for k, v in data.items() if not k.startswith("obs.")})


def collate_windows(windows):
    parts = [flatten_batch(w) for w in windows]
    length = max(d["obs.instruction_mask"].shape[1] for d in parts)
    views = max(d["obs.view_mask"].shape[1] for d in parts)
    camera_fields = (
        "obs.view_mask",
        "obs.images",
        "obs.vis_latent",
        "has_kf_vis",
        "kf_vis_latent",
        "has_fut_vis",
        "fut_vis_latent",
    )
    for d in parts:
        pad = length - d["obs.instruction_mask"].shape[1]
        d["obs.instruction_mask"] = F.pad(d["obs.instruction_mask"], (0, pad))
        d["obs.instruction_emb"] = F.pad(d["obs.instruction_emb"], (0, 0, 0, pad))
        missing = views - d["obs.view_mask"].shape[1]
        if missing:
            for name in camera_fields:
                if name in d:
                    x = d[name]
                    d[name] = torch.cat((x, x.new_zeros((x.size(0), missing, *x.shape[2:]))), dim=1)
    if any(d.keys() != parts[0].keys() for d in parts):
        raise ValueError("Incompatible observation representations in one batch")
    return unflatten_batch({k: torch.cat([d[k] for d in parts]) for k in parts[0]})


class WAMEpisodeDataset(Dataset):
    def __init__(
        self,
        cfg,
        snapshot,
        stats,
        split_name,
        video=None,
        language=None,
        sonic=None,
        *,
        fk=None,
        cache=None,
        augment=False,
    ):
        self.cfg, self.snapshot, self.stats = cfg, snapshot, stats
        self.video, self.language, self.sonic, self.fk = video, language, sonic, fk
        self.cache, self.augment = cache, augment
        if hasattr(snapshot, "commit"):
            from .lance_store import AnchorIndex

            commit = snapshot.commit
            if stats.sha256 != commit["norm_stats_sha256"] or commit["history"] != [
                cfg.grid.history,
                cfg.grid.dt_vis_ms,
                cfg.grid.dt_ns,
            ]:
                raise ValueError("Lance snapshot normalization or QC history differs from training")
            self.index = AnchorIndex(snapshot.episodes, split_name, commit["anchor_spacing_ns"])
        else:
            self.index = [(r, t) for r in snapshot.episodes if r["split"] == split_name for t in r["anchors_ns"]]
        if not self.index:
            raise ValueError(f"Empty {split_name} split")
        self._loaded = None
        self._raw = None

    def __len__(self):
        return len(self.index)

    def _episode(self, i):
        rec, ns = self.index[i]
        if self._loaded != rec["episode_id"]:
            raw = (
                self.snapshot.read_episode(rec)
                if hasattr(self.snapshot, "read_episode")
                else load_file(str(self.snapshot.episode_path(rec)))
            )
            for name in ("state_ns", "image_ns", "frame_ns"):
                _clock(name, raw[name])
            if (raw["state_ns"].diff() != self.cfg.grid.dt_ns).any():
                raise ValueError("Expected 50 Hz state samples")
            if (
                (
                    "images" in raw
                    and (raw["images"].dtype != torch.uint8 or raw["images"].shape[1] != len(raw["image_ns"]))
                )
                or len(raw["state"]) != len(raw["state_ns"])
                or raw["state"].shape[1:] != (104,)
            ):
                raise ValueError("Invalid RGB or state shape")
            self._capture_clock = {k: raw[k].clone() for k in ("state_ns", "image_ns")}
            self._loaded, self._raw = rec["episode_id"], raw
        return rec, ns, self._raw

    def _rgb(self, rec, raw, rows):
        if "images" in raw:
            return raw["images"][:, rows]
        return self.snapshot.read_images(rec, raw, rows)

    def _crop(self, raw, rec=None):
        if "images" in raw:
            h, w = raw["images"].shape[-2:]
        else:
            h, w = rec["cameras"][0]["height"], rec["cameras"][0]["width"]
        ratio = self.cfg.train.crop_ratio if self.augment else 1.0
        ch, cw = round(h * ratio), round(w * ratio)
        return (
            (int(torch.randint(h - ch + 1, ())), int(torch.randint(w - cw + 1, ())), ch, cw)
            if self.augment
            else (0, 0, h, w)
        )

    def _observation(self, rec, ns, raw, crop):
        g, c = self.cfg.grid, self.cfg.codec
        images = _past(
            self._capture_clock["image_ns"], ns + (torch.arange(g.history) + 1 - g.history) * g.dt_vis_ms * 1_000_000
        )
        states = _past(self._capture_clock["state_ns"], ns + (torch.arange(10) - 9) * g.dt_ns)
        if raw["state_ns"][states[-1]] != ns:
            raise ValueError("Anchor is off the control grid")
        rgb = crop_rgb(self._rgb(rec, raw, images), g, crop)[None]
        pose = proprio(raw["state"][states], raw["prev_action"][states], raw["neutral"], True)
        if self.language is None:
            if not rec.get("instruction_sha256") == hashlib.sha256(rec["task"].encode()).hexdigest():
                raise ValueError("Pre-embedded instruction differs from T1")
            emb, mask = raw["instruction_emb"][None], raw["instruction_mask"][None]
        else:
            emb, mask = self.language.encode(rec["task"])
        obs = WAMObservationBatch(
            torch.tensor([ns]),
            raw["image_ns"][images][None],
            raw["state_ns"][states][None],
            pose[None],
            raw["view_mask"][None],
            emb.cpu(),
            mask.cpu(),
            torch.zeros(1, g.horizon, c.action_dim),
            torch.zeros(1, g.horizon, dtype=torch.bool),
            rgb,
            self.video.encode(rgb).cpu(),
        )
        obs.validate(self.cfg)
        return obs

    def observation(self, i):
        if self.cache is not None:
            return self._cached(i).obs
        rec, ns, raw = self._episode(i)
        return self._observation(rec, ns, raw, self._crop(raw, rec))

    def _actions(self, rows, raw, rec):
        device = next(self.sonic.parameters()).device
        indices = rows[:, None] + 5 * torch.arange(10)
        # A reference ends with a held final posture and zero terminal velocity.
        past_end = indices >= len(raw["state"])
        indices = indices.clamp_max(len(raw["state"]) - 1)
        s = split(raw["state"][indices].to(device))
        qd = s.joint_vel.masked_fill(past_end.to(device)[..., None], 0)
        modality = rec["modality"]
        if modality == "robot" or rec.get("action_source") == "retargeted_robot":
            wire = self.sonic.encode_reference(dict(q=s.joint_pos, qd=qd, root_R=s.rotation), s.rotation[:, 0])
        else:
            encoder = self.sonic.encoders[modality]
            at = indices[:, : encoder.steps]
            if modality in raw:
                # Anchor-indexed windows preserve each sensor's own reference frame.
                features = raw[modality]
                if features.ndim != 3 or features.shape[1] != encoder.steps:
                    raise ValueError(f"{modality} requires per-anchor sensor windows")
                body = features[rows].to(device)
                hand = raw.get(modality + "_hand")
                hand = None if hand is None else hand[rows].to(device)
            else:
                from ...sonic.encoders import sensor_features

                body, hand = sensor_features(
                    modality, {k[7:]: v[at].to(device) for k, v in raw.items() if k.startswith("sensor.")}
                )
            wire = self.sonic.encode_modality(modality, body, hand)
        return self.bridge.convert(wire).cpu()

    @property
    def bridge(self):
        from ..tokenizers.sonic_bridge import SonicBridge

        return SonicBridge(self.sonic.bridge.tokenizer, self.cfg.codec.bridge_mode)

    def _motion(self, rows, anchor, raw):
        s = split(raw["state"][rows])
        base = split(raw["state"][anchor])
        yaw = _yaw(base.rotation)
        if "wrists_world" in raw:
            wrists = raw["wrists_world"][rows]
        else:
            if self.fk is None:
                from ...tracking.tasks.kinematics import Kinematics

                self.fk = Kinematics()
            wrists = self.fk.forward(s.position, s.rotation, s.joint_pos)[0][..., self.fk.wrists, :]
        root_dp = (s.position - base.position) @ yaw
        wrist_dp = (wrists - base.position) @ yaw
        return torch.cat((s.joint_pos, root_dp, _rot6(yaw.T @ s.rotation), wrist_dp.flatten(-2)), -1)

    def _cached(self, i):
        rec, ns = self.index[i]
        shard, prefix, digest, *text_shard = self.cache["windows"][f"{rec['episode_id']}:{ns}"]
        path = Path(self.cache["root"]) / shard
        if path not in self.snapshot.verified:
            from ...tracking.asset import sha

            if sha(path) != digest:
                raise ValueError(f"Latent shard checksum mismatch: {path}")
            self.snapshot.verified.add(path)
        with safe_open(str(path), framework="pt") as f:
            data = {k[len(prefix) :]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
        if text_shard:
            from ...tracking.asset import sha

            text_path = path.parent / (text_shard[0] + ".safetensors")
            if text_path not in self.snapshot.verified:
                if sha(text_path) != text_shard[0]:
                    raise ValueError("Latent-cache instruction checksum mismatch")
                self.snapshot.verified.add(text_path)
            data.update(load_file(str(text_path)))
        batch = unflatten_batch(data)
        batch.validate(self.cfg)
        return batch

    @torch.no_grad()
    def __getitem__(self, i):
        if self.cache is not None:
            return self._cached(i)
        rec, ns, raw = self._episode(i)
        g = self.cfg.grid
        crop = self._crop(raw, rec)
        obs = self._observation(rec, ns, raw, crop)
        anchor = int(_past(raw["state_ns"], torch.tensor(ns)))
        tick = anchor + torch.arange(g.horizon)
        in_range = tick < len(raw["state"])
        tick = tick.clamp_max(len(raw["state"]) - 1)
        binding = bind_subtask(ns, raw["frame_ns"], rec["occurrences"], rec.get("source_first_frame", 0), g.done_ns)
        key_ns = raw["frame_ns"][binding.keyframe]
        kr = _past(raw["state_ns"], key_ns)
        all_rows = torch.cat((tick, kr[None]))
        if raw["state_ns"][all_rows].ne(raw["state_ns"][0] + g.dt_ns * all_rows).any():
            raise ValueError("Invalid supervised control clock")
        actions = self._actions(all_rows, raw, rec)
        physical = self._motion(all_rows, anchor, raw)
        robot = self.stats.normalize("robot_motion", physical[:-1])
        q, dp, root_rot, wrists = physical[-1].split((43, 3, 6, 6))
        key_pose = torch.cat((q, root_rot, dp, wrists))
        present = raw["motion_ok"]
        robot_ok = raw.get("robot_motion_ok", present)
        window_rows = (tick[:, None] + 5 * torch.arange(10)).clamp_max(len(present) - 1)
        valid = in_range & present[window_rows].all(-1)
        key_ok = present[kr] & robot_ok[kr]
        if rec.get("state_source") == "retargeted":
            # Segments can stop before the annotated boundary. Keep visual and motion availability independent.
            invalid = F.pad((~present).long().cumsum(0), (1, 0))
            reference_end = all_rows + 46
            whole_window = (reference_end <= len(present)) & (
                invalid[reference_end.clamp_max(len(present))] == invalid[all_rows]
            )
            valid &= whole_window[:-1]
            key_ok &= whole_window[-1]
        future_ns = ns + torch.arange(1, g.future_frames + 1) * g.dt_future_vis_ms * 1_000_000
        fi = _past(raw["image_ns"], future_ns)
        future = crop_rgb(self._rgb(rec, raw, fi), g, crop)[None]
        full = self.video.encode(torch.cat((obs.images, future), 2)).cpu()
        key = crop_rgb(self._rgb(rec, raw, _past(raw["image_ns"], key_ns).reshape(1)), g, crop)[None]
        smpl_ok = torch.zeros_like(in_range)
        smpl = torch.zeros(g.horizon, 153)
        if "smpl_pose" in raw:
            # [root xyz in world, root R as two columns, 24 local joint rotations].
            src = raw["smpl_pose"][tick]
            from ..losses.motion_fk import rotation6d

            yaw = _yaw(rotation6d(raw["smpl_pose"][anchor, 3:9]))
            pos = (src[:, :3] - raw["smpl_pose"][anchor, :3]) @ yaw
            root6 = (src[:, 3:9].view(-1, 2, 3) @ yaw).flatten(-2)
            smpl = self.stats.normalize("smpl_motion", torch.cat((pos, root6, src[:, 9:]), -1))
            smpl_ok = in_range & raw["smpl_ok"][tick]
        batch = WAMSupervisionBatch(
            obs,
            self.video.encode(key).cpu(),
            obs.view_mask.clone(),
            torch.cat((actions[-1], key_pose))[None],
            key_ok.reshape(1),
            torch.tensor([binding.progress]),
            torch.tensor([binding.done]),
            torch.tensor([binding.has_subtask]),
            actions[:-1][None],
            valid[None],
            full[:, :, 2:],
            obs.view_mask & (future_ns[-1] <= raw["image_ns"][-1]),
            robot[None],
            (in_range & robot_ok[tick])[None],
            smpl[None],
            smpl_ok[None],
        )
        batch.validate(self.cfg)
        return batch


class MixtureCursor:
    """Stateless per-global-draw RNG makes restart independent of worker prefetch."""

    def __init__(self, dataset, weights, seed, rank=0, world_size=1):
        if hasattr(dataset.index, "groups"):
            self.groups = dataset.index.groups
        else:
            self.groups = {}
            for i, (r, _) in enumerate(dataset.index):
                self.groups.setdefault(r["modality"], []).append(i)
        self.names = [k for k, v in weights.items() if v > 0]
        if any(k not in self.groups for k in self.names) or not self.names or any(v < 0 for v in weights.values()):
            raise ValueError("Mixture requests unavailable data")
        self.weights = torch.tensor([weights[k] for k in self.names], dtype=torch.float64)
        self.seed, self.rank, self.world_size, self.draw, self.size = seed, rank, world_size, 0, len(dataset)

    def __iter__(self):
        while True:
            yield self.next()

    def next(self):
        index = self.draw * self.world_size + self.rank
        g = torch.Generator().manual_seed(self.seed + index)
        group = self.groups[self.names[int(torch.multinomial(self.weights, 1, generator=g))]]
        self.draw += 1
        return group[int(torch.randint(len(group), (), generator=g))]

    def state_dict(self):
        return dict(
            draw=self.draw,
            epoch=self.draw * self.world_size // self.size,
            seed=self.seed,
            rank=self.rank,
            world_size=self.world_size,
            size=self.size,
        )

    def load_state_dict(self, state):
        for key in ("seed", "rank", "world_size", "size"):
            if state[key] != getattr(self, key):
                raise ValueError(f"Sampler {key} differs")
        self.draw = state["draw"]
