"""Align paired sensor windows, then export the EMA policy with the anchor critic and dynamics."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
from uuid import uuid4

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.checkpoint.state_dict import get_model_state_dict, StateDictOptions

from ..tracking.asset import sha
from ..tracking.reference import atomic_json
from ..wam.trainer.checkpoint import save_checkpoint, resume
from ..wam.trainer.distributed import Runtime, bare, gradient_sync, seed_all, setup, wrap
from ..wam.trainer.scheduler_ema import update_ema
from .align_losses import alignment_losses
from .config import load_sonic_config
from .unified_policy import build_policy


class PairedWindows:
    def __init__(self, data, cfg, rt):
        self.data, self.cfg, self.rt = data, cfg, rt
        self.draw = 0
        self.generator = torch.Generator().manual_seed(cfg.seed + rt.rank)
        self.size = len(data["robot"])
        if self.size < 1 or any(len(x) != self.size for x in data.values()):
            raise ValueError("Paired sensor windows must share the same nonempty sample axis")

    def __next__(self):
        idx = torch.randint(self.size, (self.cfg.batch_size,), generator=self.generator)
        self.draw += len(idx)
        return {k: x[idx].to(self.rt.device) for k, x in self.data.items()}

    def state_dict(self):
        return dict(
            draw=self.draw,
            epoch=self.draw * self.rt.world // self.size,
            generator=self.generator.get_state(),
            size=self.size,
        )

    def load_state_dict(self, state):
        if self.size != state["size"]:
            raise ValueError("Paired dataset size differs from checkpoint")
        self.draw = state["draw"]
        self.generator.set_state(state["generator"])


class AlignmentObjective(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, batch):
        terms = [alignment_losses(self.policy, batch, m) for m in self.policy.cfg.modalities if m in batch]
        if not terms:
            raise ValueError("No paired input for an active modality")
        metrics = {
            k: torch.stack([d[k] for _, d in terms if k in d]).mean()
            for k in sorted(set().union(*(d for _, d in terms)))
        }
        return torch.stack([loss for loss, _ in terms]).mean(), metrics


class AlignmentTrainer:
    def __init__(self, policy, batches, rt, steps):
        cfg = policy.cfg
        self.cfg, self.cursor, self.rt = cfg, batches, rt
        self.contract = None
        objective = AlignmentObjective(policy)
        ema = deepcopy(objective)
        self.model = wrap(objective, rt, cfg.parallel, find_unused=True)
        self.ema = wrap(ema, rt, cfg.parallel).eval().requires_grad_(False)
        self.optimizer = torch.optim.AdamW(
            (p for p in self.model.parameters() if p.requires_grad),
            lr=cfg.lr,
            betas=(cfg.beta1, cfg.beta2),
            weight_decay=cfg.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, steps, eta_min=cfg.min_lr)
        self.step = 0

    def update(self):
        cfg = self.cfg
        self.optimizer.zero_grad(set_to_none=True)
        metrics = {}
        for i in range(cfg.grad_accum):
            batch = next(self.cursor)
            with gradient_sync(self.model, i + 1 == cfg.grad_accum):
                with torch.autocast(self.rt.device.type, dtype=torch.bfloat16, enabled=cfg.bf16):
                    loss, terms = self.model(batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite S0 alignment loss")
                (loss / cfg.grad_accum).backward()
            for k, v in terms.items():
                metrics[k] = metrics.get(k, 0) + v.detach().float() / cfg.grad_accum
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_norm, error_if_nonfinite=True)
        self.optimizer.step()
        self.scheduler.step()
        update_ema(bare(self.ema), bare(self.model), cfg.ema_decay)
        self.step += 1
        values = torch.stack(list(metrics.values()))
        if self.rt.world > 1:
            dist.all_reduce(values)
            values /= self.rt.world
        return dict(zip(metrics, values.tolist(), strict=True))


def train_align(policy, batches, steps=None):
    steps = policy.cfg.steps if steps is None else steps
    engine = AlignmentTrainer(policy, batches, Runtime(next(policy.parameters()).device, 0, 1), steps)
    for _ in range(steps):
        yield engine.update()


def export_tracking(engine, out):
    cfg = engine.cfg
    state = get_model_state_dict(bare(engine.ema), options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if engine.rt.rank != 0:
        return
    out = Path(out)
    payload = torch.load(cfg.body_checkpoint, map_location="cpu", weights_only=True)
    aligned = {k.removeprefix("policy."): v for k, v in state.items()}
    payload.update(
        policy={"net." + k: v for k, v in aligned.items()},
        unified=aligned,
        body_sha256=cfg.body_sha256,
        action_layout=bare(engine.ema).policy.bridge.layout,
        pairs_sha256=cfg.pairs_sha256,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    parent = json.loads(Path(cfg.body_checkpoint).with_name("setup.json").read_text())
    setup_file = out.parent / "setup.json"
    if setup_file.exists() and json.loads(setup_file.read_text()) != parent:
        raise ValueError("Output directory already binds a different tracking run")
    atomic_json(setup_file, parent)
    tmp = out.with_suffix("." + uuid4().hex + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--device")
    p.add_argument("--set", action="append", default=[])
    args = p.parse_args()
    cfg = load_sonic_config(args.config, args.set)
    rt = setup()
    if args.device is not None:
        if rt.world > 1:
            raise ValueError("torchrun selects each rank's device with LOCAL_RANK")
        rt = Runtime(torch.device(args.device), 0, 1)
    run = None
    try:
        seed_all(cfg.seed)
        digest = sha(args.pairs)
        if cfg.pairs_sha256 and digest != cfg.pairs_sha256:
            raise ValueError("Paired data fingerprint differs")
        cfg.pairs_sha256 = digest
        pairs = PairedWindows(torch.load(args.pairs, weights_only=True, map_location="cpu"), cfg, rt)
        engine = AlignmentTrainer(build_policy(cfg), pairs, rt, cfg.steps)
        if args.resume:
            resume(args.resume, engine)
        if rt.rank == 0 and cfg.wandb_project:
            import wandb

            run = wandb.init(project=cfg.wandb_project)
        while engine.step < cfg.steps:
            metrics = engine.update()
            if run:
                run.log(metrics, step=engine.step)
            if engine.step % cfg.save_every == 0 or engine.step == cfg.steps:
                save_checkpoint(args.out.parent / "alignment", engine)
        export_tracking(engine, args.out)
    finally:
        if run:
            run.finish()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
