"""Invoked by the two-GPU resume gate via torchrun."""

from dataclasses import replace
from pathlib import Path
import sys

import torch
import torch.distributed as dist

from tiangong_rehearsal.sonic.config import load_sonic_config
from tiangong_rehearsal.sonic.unified_policy import build_policy
from tiangong_rehearsal.tracking.asset import sha
from tiangong_rehearsal.wam.configs.schema import load_wam_config
from tiangong_rehearsal.wam.datasets.episode_dataset import unflatten_batch
from tiangong_rehearsal.wam.datasets.manifest import Normalization
from tiangong_rehearsal.wam.trainer.distributed import setup
from tiangong_rehearsal.wam.trainer.train_loop import Trainer
from tiangong_rehearsal.wam.trainer.checkpoint import save_checkpoint, resume


class Windows:
    def __init__(self, folder):
        self.windows = [unflatten_batch(d) for d in torch.load(folder / "paired.pt", weights_only=True)]
        self.index = [({"modality": "robot"}, i) for i in range(len(self.windows))]
        self.stats = Normalization.read(folder / "norm.json", sha(folder / "norm.json"))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        return self.windows[i]


def main():
    mode, folder = sys.argv[1], Path(sys.argv[2])
    rt = setup()
    try:
        cfg = load_wam_config("configs/wam/smoke_tiny.yaml")
        cfg.model = replace(cfg.model, hidden_size=64, heads=4, layers=2, ffn_dim=128)
        cfg.train = replace(cfg.train, steps=20, grad_accum=2, batch_size=1, parallel=mode)
        cfg.codec.video, cfg.codec.latent_channels = "patch_debug", 3072
        cfg.data.mixture = {"robot": 1.0}
        cfg.data.norm_stats = str(folder / "norm.json")
        data = Windows(folder)
        sonic = build_policy(load_sonic_config(cfg.sonic_config)).to(rt.device)
        engine = Trainer(cfg, data, sonic, rt)
        for _ in range(10):
            engine.update()
        mid = save_checkpoint(folder / mode, engine)
        for _ in range(10):
            ref = engine.update()

        # Compare the local parameter shards independently on both ranks.
        def parameters(model):
            return [getattr(p, "to_local", lambda: p)().detach().cpu().clone() for p in model.parameters()]

        trained, ema = parameters(engine.model), parameters(engine.ema)
        del engine
        engine = Trainer(cfg, data, sonic, rt)
        resume(mid, engine)
        for _ in range(10):
            actual = engine.update()
        assert max(abs(ref[k] - v) for k, v in actual.items()) < 1e-5
        for model, expected in ((engine.model, trained), (engine.ema, ema)):
            for a, b in zip(parameters(model), expected, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
