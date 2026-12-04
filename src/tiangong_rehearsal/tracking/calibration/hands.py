"""Fit both token encoders and their shared kinematic decoder; never tune on the confirmation split."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from ..asset import sha
from ..distributed import weight_hash
from ..runners.hand_metrics import error_summary, visibility_metrics
from .data import CACHE, ReferenceWindows
from ..reference import atomic_json
from ..models.sonic import PassthroughSonic


@torch.no_grad()
def predictions(policy, bank, group, limit=None):
    indices = bank.frames[group]
    source = bank.source[group]
    if limit:
        rng = np.random.default_rng(4431)
        ix = np.sort(
            np.concatenate(
                [
                    rng.choice(pos, min(len(pos), limit), replace=False)
                    for s in np.unique(source)
                    for pos in [np.flatnonzero(source == s)]
                ]
            )
        )
        indices = indices[torch.as_tensor(ix, device=indices.device)]
        source = source[ix]
    rows = []
    for f in indices.split(1024):
        ref = bank.window(f)
        _, hr, hh = policy.paired(ref, ref["root_R"][:, 0])
        rows.append(
            tuple(
                a.cpu().numpy()
                for a in (
                    policy.kin.next_hands(policy.code(hr)),
                    policy.kin.next_hands(policy.code(hh)),
                    ref["next_hand"],
                    ref["human"][:, -2:].bool(),
                    ref["next_visible"],
                    ref["q"][:, 0, 31:],
                )
            )
        )
    return (*[np.concatenate(t) for t in zip(*rows)], source)


def simple(rows):
    r, h, q, vis, next_vis, _, src = rows
    return {
        name: error_summary(delta, mask, src, False)["rmse_rad"]
        for name, delta, mask in (("robot", r - q, np.ones_like(vis)), ("human", h - q, vis & next_vis))
    }


def stats(rows):
    r, h, q, vis, nvis, now, src = rows
    return dict(
        gate=simple(rows),
        strata=visibility_metrics(r, h, q, vis, nvis, src),
        previous_reference_rmse_rad=error_summary(now - q, vis & nvis, src)["rmse_rad"],
    )


def calibrate(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "weights.pt").exists() or (out / "progress.jsonl").exists():
        raise FileExistsError(f"Use a fresh candidate directory: {out}")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    dev = "cuda:0"
    bank = ReferenceWindows(args.cache, dev)
    policy = PassthroughSonic(False, False, args.weight, args.geometry, args.context_dim).to(dev)
    if args.init_codec:
        previous = apply_codec(policy, args.init_codec, dev)
        if previous["cache_sha256"] != sha(args.cache / "manifest.json"):
            raise ValueError("Different fitting sources")
    if args.init_hands_from:
        donor = torch.load(args.init_hands_from, map_location=dev, weights_only=True)
        if (
            policy.hand_geometry != "retarget"
            or donor.get("hand_geometry") != "retarget"
            or donor["quantized"]
            or donor["hand_weight"] != args.weight
            or donor["cache_sha256"] != sha(args.cache / "manifest.json")
        ):
            raise ValueError(
                "Hand-only initialization requires the same continuous retarget codec and fitting sources"
            )
        # These three subnetworks see only one hand. Their input sizes do not depend on the body context.
        for name in ("robot_hand", "human_hand", "kin.hand"):
            prefix = name + "."
            state = {k.removeprefix(prefix): v for k, v in donor["state"].items() if k.startswith(prefix)}
            policy.get_submodule(name).load_state_dict(state, strict=True)
    init = weight_hash(policy)
    params = [v for n, v in policy.named_parameters() if not n.startswith("control.")]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-5)
    g = torch.Generator(device=dev).manual_seed(args.seed + 57)
    if args.balance_sources:
        order = np.argsort(bank.source[0], kind="stable")
        ids, starts, counts = np.unique(bank.source[0][order], return_index=True, return_counts=True)
        vendors = np.asarray(bank.meta["vendor"])[ids]
        _, inv, num = np.unique(vendors, return_inverse=True, return_counts=True)
        by_source = bank.frames[0][torch.as_tensor(order, device=dev)]
        start_ix = torch.as_tensor(starts, device=dev)
        length = torch.as_tensor(counts, device=dev)
        source_prob = torch.tensor(1.0 / num[inv], device=dev, dtype=torch.float)
    start = time.monotonic()
    best = float("inf")
    with (out / "progress.jsonl").open("w", buffering=1) as log:
        for i in range(1, args.steps + 1):
            if args.balance_sources:
                group = torch.multinomial(source_prob, args.batch, replacement=True, generator=g)
                offset = (torch.rand(args.batch, device=dev, generator=g) * length[group]).long()
                f = by_source[start_ix[group] + offset]
            else:
                f = bank.frames[0][torch.randint(len(bank.frames[0]), (args.batch,), generator=g, device=dev)]
            ref = bank.window(f)
            x, hr, hh = policy.paired(ref, ref["root_R"][:, 0])
            losses = policy.auxiliary(ref, x, hr, hh, policy.code(hr), policy.code(hh))
            loss = sum(policy.aux_weights[k] * v.mean() for k, v in losses.items())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0, error_if_nonfinite=True)
            ratio = 0.08 + 0.92 * (1 + math.cos(math.pi * i / args.steps)) / 2
            opt.param_groups[0]["lr"] = args.lr * ratio
            opt.step()
            if i in (1, args.steps) or i % args.eval_every == 0:
                val = simple(predictions(policy, bank, 1, limit=args.tune_per_source))
                record = dict(
                    step=i, training_loss=float(loss.detach()), tune=val, seconds=time.monotonic() - start
                )
                print(json.dumps(record), file=log, flush=True)
                print(record, flush=True)
                if max(val.values()) < best:
                    best = max(val.values())
                    payload = dict(
                        state={k: v for k, v in policy.state_dict().items() if not k.startswith("control.")},
                        hand_weight=args.weight,
                        hand_geometry=args.geometry,
                        context_dim=policy.context_dim,
                        step=i,
                        policy_initial_hash=init,
                        quantized=False,
                        cache_sha256=sha(args.cache / "manifest.json"),
                    )
                    torch.save(payload, out / "weights.tmp")
                    os.replace(out / "weights.tmp", out / "weights.pt")
    apply_codec(policy, out / "weights.pt", dev)
    report = dict(
        weight=args.weight,
        geometry=args.geometry,
        context_dim=policy.context_dim,
        init_hands_sha256=sha(args.init_hands_from) if args.init_hands_from else None,
        steps=args.steps,
        batch=args.batch,
        lr=args.lr,
        seed=args.seed,
        init_codec_sha256=sha(args.init_codec) if args.init_codec else None,
        balance_sources=args.balance_sources,
        tune_per_source=args.tune_per_source,
        policy_initial_hash=init,
        train_windows=len(bank.frames[0]),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        tune=stats(predictions(policy, bank, 1)),
        wall_s=time.monotonic() - start,
        weights_sha256=sha(out / "weights.pt"),
    )
    atomic_json(out / "result.json", report)


def apply_codec(policy, path, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt.get("context_dim", 16) != policy.context_dim:
        raise ValueError("Codec context_dim does not match the control policy")
    if ckpt.get("hand_geometry", "landmarks") != policy.hand_geometry:
        raise ValueError("Hand encoder geometry mismatch")
    if ckpt["hand_weight"] != policy.aux_weights["hand_next"] or ckpt["quantized"] != policy.quantized:
        raise ValueError("Kinematic codec configuration mismatch")
    missing, extra = policy.load_state_dict(ckpt["state"], strict=False)
    if extra or set(missing) != {k for k in policy.state_dict() if k.startswith("control.")}:
        raise ValueError("Incomplete pretrained encoder/kinematics state")
    return ckpt


def confirm(args):
    if args.out.exists():
        raise FileExistsError(f"Confirmation already recorded at {args.out}")
    candidates = [(json.loads((d / "result.json").read_bytes()), d) for d in args.candidates]
    chosen, d = min(candidates, key=lambda v: max(v[0]["tune"]["gate"].values()))
    dev = "cuda:0"
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    bank = ReferenceWindows(args.cache, dev)
    geometry = chosen.get("geometry", "landmarks")
    p = PassthroughSonic(False, False, chosen["weight"], geometry, chosen.get("context_dim", 16)).to(dev)
    ck = apply_codec(p, d / "weights.pt", dev)
    if ck["cache_sha256"] != sha(args.cache / "manifest.json"):
        raise ValueError("Confirmation split differs")
    result = stats(predictions(p, bank, 2))
    digest = sha(d / "weights.pt")
    if digest != chosen["weights_sha256"]:
        raise ValueError("Changed calibration weights")
    atomic_json(
        args.out,
        dict(
            candidates=[str(v) for _, v in candidates],
            selected=str(d),
            weights_sha256=digest,
            cache_sha256=ck["cache_sha256"],
            hand_weight=chosen["weight"],
            hand_geometry=geometry,
            context_dim=p.context_dim,
            metric="source-balanced RMSE (rad)",
            threshold=0.02,
            passed=all(v is not None and v <= 0.02 for v in result["gate"].values()),
            check=result,
            source_ids=[s for s, g in zip(bank.meta["sources"], bank.meta["groups"]) if g == 2],
        ),
    )
    print(result["gate"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=CACHE)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--weight", type=float, required=True)
    f.add_argument("--seed", type=int, default=43)
    f.add_argument("--steps", type=int, default=6500)
    f.add_argument("--batch", type=int, default=512)
    f.add_argument("--lr", type=float, default=0.0006)
    f.add_argument("--geometry", choices=("landmarks", "retarget"), default="landmarks")
    f.add_argument("--eval-every", type=int, default=500)
    f.add_argument("--tune-per-source", type=int, default=512, help="0 evaluates all tuning transitions")
    f.add_argument(
        "--balance-sources", action="store_true", help="Sample vendors and their source episodes uniformly"
    )
    f.add_argument("--context-dim", type=int, choices=(16, 32), default=16)
    init = f.add_mutually_exclusive_group()
    init.add_argument("--init-codec", type=Path)
    init.add_argument(
        "--init-hands-from", type=Path, help="Development only: reuse the independent per-hand heads"
    )
    c = sub.add_parser("confirm")
    c.add_argument("--candidates", nargs="+", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    calibrate(a) if a.cmd == "fit" else confirm(a)
