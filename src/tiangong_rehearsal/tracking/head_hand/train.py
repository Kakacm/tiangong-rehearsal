"""Fit FSQ and continuous controls on the training split and compare both with reference baselines."""
import argparse
import json
import os
from pathlib import Path

import torch

from ..asset import HEAD, HAND, sha
from ..models import head_hand
from ..models.head_hand import HeadHandTokenizer, joint_bounds
from ..reference import atomic_json
from ..tasks.kinematics import Kinematics
from . import data
from .data import ROOT, Windows


def save_model(model, destination, training, validation):
    from .. import reference
    from ..models import sonic
    sources = {p.name: sha(p) for p in map(Path, [__file__, head_hand.__file__, data.__file__, reference.__file__, sonic.__file__])}
    payload = dict(config=model.config, state=model.state_dict(), drives=HEAD+HAND, code_sha256=sources,
                   index_sha256=training["index_sha256"], train_sha256=training["selection_sha256"],
                   eval_sha256=validation["selection_sha256"])
    temporary = destination.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def palm_tips(fk, q):
    drive = torch.cat((q.new_zeros(*q.shape[:-1], 29), q), -1)
    p, r = fk.forward(q.new_zeros(*q.shape[:-1], 3), fk.identity.expand(*q.shape[:-1], 3, 3), drive)
    world = p[..., fk.tipbody, :] + (r[..., fk.tipbody, :, :] @ fk.tip_offset[..., None]).squeeze(-1)
    palm = [fk.model.body(s+"_hand_base_link").id for s in ("left", "right")]
    return (world.unflatten(-2, (2, 2)) - p[..., palm, :].unsqueeze(-2)) @ r[..., palm, :, :]


@torch.no_grad()
def evaluate(model, validation, fk, method):
    errors, tip_errors, masks, hand_masks = [], [], [], []
    for begin in range(0, len(validation), 512):
        q, v, vis, target, nv = validation[begin:begin+512]
        if method == "hold":
            pred = q[:, 0]
        elif method == "linear":
            pred = (q[:, 0]+.02*v[:, 0]).clamp(model.bounds[:, 0], model.bounds[:, 1])
        else:
            _, pred = model(q, v)
        observed = vis[:, 0] & nv
        masks.append(torch.cat((torch.ones_like(observed), observed.repeat_interleave(6, -1)), -1))
        hand_masks.append(observed)
        errors.append(torch.rad2deg((pred-target).abs()))
        tip_errors.append(1000*(palm_tips(fk, pred)-palm_tips(fk, target)).norm(dim=-1))
    e, m = torch.cat(errors), torch.cat(masks)
    tips, hand = torch.cat(tip_errors), torch.cat(hand_masks)
    def stats(x):
        return dict(mean=float(x.mean()), p95=float(torch.quantile(x, .95)), n=x.numel())
    return dict(joint_deg={name: stats(e[:, i][m[:, i]]) for i, name in enumerate(HEAD+HAND)},
                all_deg=stats(e[m]), palm_mm=stats(tips[hand]),
                per_tip_mm={f"{side}_{finger}": stats(tips[:, i, j][hand[:, i]])
                            for i, side in enumerate(("left", "right")) for j, finger in enumerate(("thumb", "index"))})


def train(args):
    folders = data.prepare(args.cache, args.workers, args.train_per_vendor, args.exclude_setup)
    train, val = (Windows(folders[key], args.device) for key in ("train", "eval"))
    args.out.mkdir(parents=True, exist_ok=True)
    fk = Kinematics(device=args.device)
    metrics = {}
    for method in ("fsq", "continuous"):
        torch.manual_seed(args.seed)
        model = HeadHandTokenizer(joint_bounds(fk), quantized=method=="fsq").to(args.device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr*.1)
        run = None
        if args.wandb_project:
            import wandb
            run = wandb.init(project=args.wandb_project, group="head_hand", name=f"{args.out.name}-{method}",
                             job_type="tokenizer", dir=args.out, config=dict(model.config, steps=args.steps,
                             batch=args.batch, seed=args.seed, index_sha256=train.manifest["index_sha256"],
                             train_sha256=train.manifest["selection_sha256"], eval_sha256=val.manifest["selection_sha256"]))
        with (args.out/f"{method}.jsonl").open("w", buffering=1) as log:
            for step in range(1, args.steps+1):
                ix = torch.randint(len(train), (args.batch,), device=args.device)
                next_loss, window = model.loss(train[ix])
                loss = next_loss + .05*window
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                scheduler.step()
                if step == 1 or step % 100 == 0 or step == args.steps:
                    with torch.no_grad():
                        validation = [model.loss(val[i:i+512]) for i in range(0, len(val), 512)]
                        averaged = torch.stack([torch.stack(pair) for pair in validation]).mean(0)
                    row = dict(step=step, train_next=float(next_loss.detach()), train_window=float(window.detach()),
                               val_next=float(averaged[0]), val_window=float(averaged[1]))
                    log.write(json.dumps(row, allow_nan=False)+"\n")
                    if run:
                        run.log(row, step=step)
        model.eval()
        dest = args.out/("head_hand.pt" if method=="fsq" else "continuous.pt")
        save_model(model, dest, train.manifest, val.manifest)
        metrics[method] = evaluate(model, val, fk, method)
        if run:
            run.summary.update(dict(heldout=metrics[method], checkpoint_sha256=sha(dest)))
            run.finish()
        if method=="fsq":
            metrics.update({name: evaluate(model, val, fk, name) for name in ("hold", "linear")})
        atomic_json(args.out/"metrics.json", dict(metrics=metrics, windows=dict(train=len(train), eval=len(val)),
                    index_sha256=train.manifest["index_sha256"], train_sha256=train.manifest["selection_sha256"],
                    eval_sha256=val.manifest["selection_sha256"]))
        print(method, metrics[method]["all_deg"], metrics[method]["palm_mm"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=ROOT/"cache")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--train-per-vendor", type=int)
    p.add_argument("--exclude-setup", type=Path)
    p.add_argument("--wandb-project", default="tiangong-rehearsal")
    train(p.parse_args())
