"""Run directly or with torchrun. Checkpoints mark completed optimizer updates."""

import argparse
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from ...sonic.config import load_sonic_config
from ...sonic.unified_policy import build_policy
from ..configs.schema import load_wam_config
from ..contracts.deploy_contract import DeployContract
from ..datasets.cache_latents import build_dataset
from ..datasets.episode_dataset import MixtureCursor, collate_windows
from ..evaluation.offline_eval import evaluate_window, aggregate
from ..inference.predictor import WAMPredictor
from ..losses.bundle import WAMLossBundle
from ..losses.flow_matching import training_inputs
from ..models.wam_model import WAMModel
from ..tokenizers.base import build_video
from ..tokenizers.sonic_bridge import SonicBridge
from .checkpoint import save_checkpoint, resume, initialize_stage
from .distributed import setup, wrap, bare, seed_all, gradient_sync
from .scheduler_ema import build_optimizer, build_schedule, update_ema


class Trainer:
    def __init__(self, cfg, dataset, sonic, rt, *, load_pretrained=True):
        self.cfg, self.rt, self.dataset = cfg, rt, dataset
        seed_all(cfg.train.seed)
        model = WAMModel(cfg, load_pretrained=load_pretrained)
        ema = deepcopy(model)
        self.model = wrap(model, rt, cfg.train.parallel)
        self.ema = wrap(ema, rt, cfg.train.parallel)
        self.ema.eval().requires_grad_(False)
        self.optimizer = build_optimizer(self.model, cfg.train)
        self.scheduler = build_schedule(self.optimizer, cfg.train)
        self.sonic = sonic
        self.bridge = SonicBridge(sonic.bridge.tokenizer, cfg.codec.bridge_mode)
        self.loss = WAMLossBundle(cfg, dataset.stats, sonic, self.bridge)
        self.cursor = MixtureCursor(dataset, cfg.data.mixture, cfg.train.seed, rt.rank, rt.world)
        self.loader = DataLoader(
            dataset,
            batch_size=cfg.train.batch_size,
            sampler=self.cursor,
            collate_fn=collate_windows,
            num_workers=0,
            generator=torch.Generator().manual_seed(cfg.train.seed),
        )
        self.iterator = iter(self.loader)
        self.contract = replace(
            DeployContract.from_files(
                sonic.cfg.body_checkpoint,
                sonic.cfg.head_hand_checkpoint,
                cfg.data.norm_stats,
                sonic.cfg.unified_checkpoint,
            ),
            action_horizon=cfg.grid.horizon,
        )
        if self.contract.norm_stats_sha256 != dataset.stats.sha256:
            raise ValueError("Trainer stats differ from dataset")
        self.step = 0
        seed_all(cfg.train.seed + rt.rank)

    def update(self):
        t, rt = self.cfg.train, self.rt
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        metrics = {}
        for i in range(t.grad_accum):
            batch = next(self.iterator).to(rt.device)
            inputs = training_inputs(batch, self.cfg)
            with gradient_sync(self.model, i + 1 == t.grad_accum):
                with torch.autocast(rt.device.type, dtype=torch.bfloat16, enabled=t.bf16):
                    pred = self.model(inputs.obs, inputs.noisy, inputs.times)
                total, terms = self.loss(pred, inputs, batch)
                (total / t.grad_accum).backward()
            for k, v in {"total": total, **terms}.items():
                metrics[k] = metrics.get(k, 0) + v.detach() / t.grad_accum
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), t.max_norm, error_if_nonfinite=True)
        self.optimizer.step()
        self.scheduler.step()
        update_ema(bare(self.ema), bare(self.model), t.ema_decay)
        self.step += 1
        values = torch.stack(list(metrics.values()))
        if rt.world > 1:
            dist.all_reduce(values)
            values /= rt.world
        return dict(zip(metrics, values.tolist(), strict=True))

    @torch.inference_mode()
    def validate(self, validation, video):
        predictor = WAMPredictor(bare(self.ema), video, self.bridge, validation.stats)
        records = []
        for i in range(min(len(validation), self.cfg.train.val_batches)):
            batch = validation[i].to(self.rt.device)
            metrics, keyframe, future = evaluate_window(predictor, batch, self.cfg.train.seed + i)
            records.append(metrics)
        return aggregate(records), keyframe, future


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True, type=Path)
    initial = p.add_mutually_exclusive_group()
    initial.add_argument("--resume", type=Path, help="Continue the same run with its optimizer, RNG and cursor")
    initial.add_argument("--init-from", type=Path, help="Initialize a new stage with the previous stage's EMA")
    p.add_argument("--set", action="append", default=[])
    args = p.parse_args()
    cfg = load_wam_config(args.config, args.set)
    rt = setup()
    run = None
    try:
        sonic = build_policy(load_sonic_config(cfg.sonic_config)).eval().to(rt.device)
        video = build_video(cfg.codec, rt.device)
        data = build_dataset(cfg, "train", rt.device, video=video, sonic=sonic, augment=True)
        val = build_dataset(cfg, "val", rt.device, video=video, sonic=sonic, language=data.language)
        engine = Trainer(cfg, data, sonic, rt, load_pretrained=not (args.resume or args.init_from))
        if args.resume:
            resume(args.resume, engine)
        elif args.init_from:
            initialize_stage(args.init_from, engine)
        if rt.rank == 0 and cfg.train.wandb_project:
            import wandb

            run = wandb.init(project=cfg.train.wandb_project)
        while engine.step < cfg.train.steps:
            metrics = engine.update()
            if engine.step % cfg.train.val_every == 0:
                scores, keyframe, future = engine.validate(val, video)
                metrics.update({"val/" + k: v for k, v in scores.items()})
                if run:
                    metrics.update(
                        keyframe=wandb.Image(keyframe[0, 0, 0].permute(1, 2, 0).cpu().numpy()),
                        future=wandb.Video(
                            future[0, 0].cpu().numpy(), fps=1000 / cfg.grid.dt_future_vis_ms, format="mp4"
                        ),
                    )
            if run:
                run.log(metrics, step=engine.step)
            if engine.step % cfg.train.save_every == 0 or engine.step == cfg.train.steps:
                checkpoint = save_checkpoint(args.out, engine)
                if rt.rank == 0:
                    print(checkpoint, metrics, flush=True)
    finally:
        if run:
            run.finish()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
