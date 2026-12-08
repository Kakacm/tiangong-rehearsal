"""Measure the two-step policy, including observation validation and the native SONIC wire conversion."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

import torch

from ..configs.schema import load_wam_config
from ..datasets.cache_latents import build_dataset
from ..inference.predictor import WAMPredictor
from ..models.wam_model import WAMModel
from ..tokenizers.sonic_bridge import SonicBridge
from .offline_eval import load_predictor


def measure(predictor, obs, samples):
    """Single request in flight. Synchronize so CPU dispatch alone cannot satisfy the budget."""
    device = obs.proprio.device
    timings = []
    for _ in range(3 + samples):
        torch.cuda.synchronize(device)
        start = perf_counter()
        predictor.predict_policy(obs)
        torch.cuda.synchronize(device)
        timings.append((perf_counter() - start) * 1000)
    warm = timings[3:]
    return dict(
        first_ms=timings[0],
        median_ms=median(warm),
        p95_ms=quantiles(warm, n=20, method="inclusive")[18],
        max_ms=max(warm),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Use a trained EMA. With no checkpoint, benchmark the configured initialization.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--split", default="val")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    if args.samples < 2 or torch.device(args.device).type != "cuda":
        raise ValueError("Timing requires a CUDA device and at least two samples")
    cfg = load_wam_config(args.config, args.set)
    data = build_dataset(cfg, args.split, args.device, force_raw=True)
    obs = data.observation(0).to(args.device)
    if args.checkpoint:
        predictor = load_predictor(cfg, args.checkpoint, args.device, data.stats)
    else:
        model = WAMModel(cfg).to(args.device)
        bridge = SonicBridge(data.sonic.bridge.tokenizer, cfg.codec.bridge_mode)
        predictor = WAMPredictor(model, data.video, bridge, data.stats)
    predictor.prepare_for_serving()
    results = dict(
        device=torch.cuda.get_device_name(args.device),
        weights=str(args.checkpoint or cfg.model.init),
        views=obs.view_mask.shape[1],
        samples=args.samples,
    )
    results["encoded_observation"] = measure(predictor, replace(obs, images=None), args.samples)
    results["raw_rgb"] = measure(predictor, replace(obs, vis_latent=None), args.samples)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
