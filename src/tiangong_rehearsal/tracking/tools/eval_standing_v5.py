"""Replay a saved evaluate_corpus plan on one GPU, optionally enabling direct standing control."""

import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from .. import evaluate_corpus as corpus
from ..tasks.state import rot
from ..tasks.standing_v5 import DirectStandingV5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--original", action="store_true", help="Use the original checkpoint's control mode in the plan"
    )
    parser.add_argument("--gain", default=1.5, type=float, help="Waist orientation feedback gain for direct control")
    args = parser.parse_args()
    if args.gain < 0 or not np.isfinite(args.gain):
        parser.error("gain must be finite and nonnegative")
    plan = json.loads(args.plan.read_text())
    if plan["shards"] != 1:
        parser.error("expected a single-shard evaluation plan")
    args.output.mkdir(parents=True, exist_ok=True)
    trace = []

    def observe(torso, torso_ref, cam, cam_ref, scored, n):
        errors = [torch.rad2deg(rot.so3_log(b.mT @ a).norm(dim=-1)) for a, b in ((torso, torso_ref), (cam, cam_ref))]
        trace.append(torch.stack((*errors, scored), -1)[:n].detach().cpu().numpy())

    part = args.output / "frames.npz"
    factory = None if args.original else partial(DirectStandingV5, gain=args.gain)
    corpus.worker(args.plan, 0, part, task_factory=factory, on_step=observe)
    data = np.concatenate(trace)
    data = data[data[:, -1].astype(bool)]
    result = dict(gain=0.0 if args.original else args.gain, original=args.original, frames=len(data))
    with np.load(part) as frame_data:
        rows = json.loads(frame_data["summaries"].tobytes())
        result["completed"] = sum(not row["fell"] for row in rows)
        result["spans"] = len(rows)
        fields = [
            "axis_deg",
            "tips_actual_mm",
            "drift_mm",
            "joint_rms_deg",
            "left_hand_mae_deg",
            "right_hand_mae_deg",
            "neck_mae_deg",
        ]
        for key in fields:
            result[key + "_p95"] = float(np.percentile(frame_data["frames"][:, corpus.METRICS.index(key)], 95))
    for i, key in enumerate(("torso", "camera")):
        result[key + "_p95_deg"] = float(np.percentile(data[:, i], 95))
        result[key + "_rms_deg"] = float(np.sqrt(np.mean(np.square(data[:, i]))))
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
