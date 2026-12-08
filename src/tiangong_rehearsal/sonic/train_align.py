"""Train on a tensor dictionary of synchronized, retargeted 10-frame windows."""
import argparse
from pathlib import Path
import os
import torch

from .align_losses import alignment_losses
from .config import load_sonic_config
from .unified_policy import build_policy


def train_align(policy, batches, steps=None):
    cfg = policy.cfg
    steps = cfg.steps if steps is None else steps
    opt = torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad), lr=cfg.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=cfg.min_lr)
    for _ in range(steps):
        batch = next(batches)
        opt.zero_grad(set_to_none=True)
        terms = [alignment_losses(policy, batch, m) for m in cfg.modalities if m in batch]
        if not terms:
            raise ValueError("No paired input for an active modality")
        loss = torch.stack([v for v, _ in terms]).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite S0 alignment loss")
        loss.backward()
        opt.step()
        schedule.step()
        yield {key: torch.stack([d[key].detach() for _, d in terms if key in d]).mean().item()
               for key in set().union(*(d for _, d in terms))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--set", action="append", default=[])
    args = p.parse_args()
    cfg = load_sonic_config(args.config, args.set)
    pairs = torch.load(args.pairs, weights_only=True, map_location="cpu")
    policy = build_policy(cfg).to(args.device)
    def batches():
        while True:
            idx = torch.randint(len(pairs["robot"]), (cfg.batch_size,))
            yield {k: x[idx].to(args.device) for k, x in pairs.items()}
    for metrics in train_align(policy, batches()):
        pass
    # Keep the critic and learned dynamics alongside the warm start for SuperMimic.
    payload = torch.load(cfg.body_checkpoint, map_location="cpu", weights_only=True)
    from .supermimic import SuperMimicPolicy
    from ..tracking.reference import atomic_json
    import json
    payload.update(policy=SuperMimicPolicy(policy).state_dict(), unified=policy.state_dict(), body_sha256=cfg.body_sha256, head_hand_sha256=cfg.head_hand_sha256)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    parent = json.loads(Path(cfg.body_checkpoint).with_name("setup.json").read_text())
    setup = args.out.parent / "setup.json"
    if setup.exists() and json.loads(setup.read_text()) != parent:
        raise ValueError("Output directory already binds a different tracking run")
    atomic_json(setup, parent)
    tmp = args.out.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, args.out)
    print(metrics)


if __name__ == "__main__":
    main()

