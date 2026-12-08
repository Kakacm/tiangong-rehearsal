"""torchrun -m tiangong_rehearsal.wam.datasets.cache_latents --config ... --out ..."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import torch
import torch.distributed as dist
from safetensors.torch import save_file

from ...sonic.config import load_sonic_config
from ...sonic.unified_policy import build_policy
from ...tracking.asset import sha
from ..configs.schema import load_wam_config
from ..tokenizers.base import build_video, fingerprint, snapshot
from ..tokenizers.sonic_bridge import SonicBridge
from ..tokenizers.language_vlm import CosmosLanguageEncoder
from .episode_dataset import WAMEpisodeDataset, flatten_batch
from .manifest import open_snapshot, Normalization


def cache_identity(cfg, sonic):
    codec = cfg.codec
    vae_path = snapshot(codec.vae_path) if codec.video == "wan21" else Path(codec.vae_path).expanduser()
    vae_source = vae_path / "vae" if (vae_path / "vae").is_dir() else codec.vae_path
    grid = asdict(cfg.grid)
    if grid["dt_future_vis_ms"] == grid["dt_vis_ms"]:
        del grid["dt_future_vis_ms"]  # Uniform clocks retain the original cache identity.
    return dict(
        version=3,
        dataset=cfg.data.manifest_sha256,
        norm=cfg.data.norm_stats_sha256,
        vae=fingerprint(vae_source) if codec.video in ("wan", "wan21") else f"patch_debug/{codec.latent_channels}",
        language=fingerprint(codec.language_path),
        language_layer=codec.language_layer,
        sonic=sonic.body_sha256,
        servo_bounds=SonicBridge().bounds_sha256,
        unified=sonic.unified_sha256,
        grid=grid,
        bridge=SonicBridge.layout,
        crop_ratio=cfg.train.crop_ratio,
        crop_seed=cfg.train.seed,
    )


def cache_root(directory, identity):
    return Path(directory) / hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def open_cache(directory, identity):
    root = cache_root(directory, identity)
    data = json.loads((root / "index.json").read_text())
    if data["identity"] != identity:
        raise ValueError("Latent cache provenance differs")
    return data | {"root": root}


def write_cache(dataset, directory, identity, shard_size=32, rank=0, world=1):
    root = cache_root(directory, identity)
    root.mkdir(parents=True, exist_ok=True)
    windows, instructions = {}, {}
    for start in range(rank * shard_size, len(dataset), world * shard_size):
        tensors, members = {}, {}
        for i in range(start, min(start + shard_size, len(dataset))):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(dataset.cfg.train.seed + i)
                batch = dataset[i]
            batch = replace(batch, obs=replace(batch.obs, images=None))
            prefix = f"{i}."
            rec, ns = dataset.index[i]
            data = flatten_batch(batch)
            text_shard = None
            if dataset.cfg.model.init == "cosmos_predict2_5":
                # The native Reason1 prompt can exceed 100 MB. Share it across windows and shards.
                text_data = {k: data.pop(k).cpu().contiguous() for k in ("obs.instruction_emb", "obs.instruction_mask")}
                if rec["task"] not in instructions:
                    tmp = root / (uuid4().hex + ".tmp")
                    save_file(text_data, str(tmp))
                    text_sha = sha(tmp)
                    os.replace(tmp, root / (text_sha + ".safetensors"))
                    instructions[rec["task"]] = text_sha
                text_shard = instructions[rec["task"]]
            tensors.update({prefix + k: v.to("cpu", copy=True).contiguous() for k, v in data.items()})
            members[f"{rec['episode_id']}:{ns}"] = (prefix, text_shard)
        tmp = root / (uuid4().hex + ".tmp")
        save_file(tensors, str(tmp))
        digest = sha(tmp)
        name = digest + ".safetensors"
        os.replace(tmp, root / name)
        for k, (prefix, text_sha) in members.items():
            entry = (name, prefix, digest)
            windows[k] = (*entry, text_sha) if text_sha else entry
    return windows


def publish(directory, identity, pieces):
    windows = {}
    for piece in pieces:
        if windows.keys() & piece.keys():
            raise ValueError("Duplicate cached window")
        windows.update(piece)
    root = cache_root(directory, identity)
    tmp = root / (uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(dict(identity=identity, windows=windows), sort_keys=True))
    os.replace(tmp, root / "index.json")


def build_dataset(cfg, split, device, *, video=None, sonic=None, language=None, force_raw=False, augment=False):
    snap = open_snapshot(cfg.data.manifest, cfg.data.manifest_sha256)
    stats = Normalization.read(cfg.data.norm_stats, cfg.data.norm_stats_sha256)
    scfg = load_sonic_config(cfg.sonic_config)
    if cfg.data.cache_dir and not force_raw:
        cache = open_cache(cfg.data.cache_dir, cache_identity(cfg, scfg))
        return WAMEpisodeDataset(cfg, snap, stats, split, cache=cache)
    if sonic is None:
        sonic = build_policy(scfg).eval().to(device)
    if not scfg.unified_checkpoint and any(
        r["modality"] != "robot" and r.get("action_source") != "retargeted_robot" and r["split"] == split
        for r in snap.episodes
    ):
        raise ValueError("Non-robot labels require aligned Unified SONIC weights")
    if video is None:
        video = build_video(cfg.codec, device)
    if language is None:
        language = CosmosLanguageEncoder(
            cfg.codec.language_path, Path(cfg.data.manifest).parent / "language_cache", device, cfg.codec.language_layer
        )
    return WAMEpisodeDataset(cfg, snap, stats, split, video, language, sonic, augment=augment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard-size", type=int, default=32)
    args = parser.parse_args()
    cfg = load_wam_config(args.config, args.set)
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    device = (
        torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if torch.cuda.is_available() else torch.device("cpu")
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("gloo")
    try:
        scfg = load_sonic_config(cfg.sonic_config)
        identity = cache_identity(cfg, scfg)
        snap = open_snapshot(cfg.data.manifest, cfg.data.manifest_sha256)
        pieces = {}
        for split in sorted({r["split"] for r in snap.episodes}):
            dataset = build_dataset(cfg, split, device, force_raw=True, augment=split == "train")
            pieces.update(write_cache(dataset, args.out, identity, args.shard_size, rank, world))
            del dataset
        results = [None] * world if rank == 0 else None
        if world > 1:
            dist.gather_object(pieces, results, dst=0)
        if rank == 0:
            publish(args.out, identity, results if world > 1 else [pieces])
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
