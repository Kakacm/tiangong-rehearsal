"""Mirror training.jsonl, periodic evaluations and the final summary to Weights & Biases.

Disabled unless ``--wandb-project`` is given, and only rank 0 writes. The JSON files in the run directory
remain the record of truth; ``WANDB_MODE=offline`` keeps the mirror local for later ``wandb sync``.
"""

import json
import math
from pathlib import Path

from ..config.load import run_config_dict


def flatten(tree, prefix=""):
    """Finite numeric leaves of nested dicts as ``a/b/c`` keys. Lists such as per-episode rows are skipped."""
    out = {}
    for key, value in tree.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, name + "/"))
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            out[name] = value
    return out


def scores(tree):
    """Evaluation scalars; hand-angle errors only over all frames, not per visibility subset or count."""
    return {k: v for k, v in flatten(tree).items()
            if not k.startswith("hand_angles/") or (k.split("/")[2:3] == ["all"] and k.endswith("_rad"))}


def repeat_mean(trials):
    rows = [scores(trial) for trial in trials]
    keys = set.intersection(*map(set, rows)) if rows else set()
    return {key: sum(row[key] for row in rows) / len(rows) for key in sorted(keys)}


class WandbLog:
    def __init__(self, config, setup, rank):
        self.run = None
        log = getattr(config, "log", config)
        if not log.wandb_project or rank != 0:
            return
        import wandb

        self.run = wandb.init(
            project=log.wandb_project,
            entity=log.wandb_entity,
            group=log.wandb_group,
            name=log.wandb_name or log.out.name,
            job_type=config.algo.method,
            tags=[config.algo.method, *([config.task_preset] if config.task_preset else [])],
            dir=log.out,
            config=dict(
                run_config_dict(config),
                workers=setup["workers"],
                global_envs=setup["global_envs"],
                node=setup["node"],
                gpu=setup["gpu"],
                torch=setup["torch"],
                asset_sha256=setup["asset"],
                index_sha256=setup["index_sha256"],
            ),
        )
        self.run.summary.update({f"baseline/{k}": v for k, v in scores(setup["before"]).items()})

    def train(self, record, phase_seconds):
        if self.run is None:
            return
        data = {f"train/{k}": v for k, v in flatten(record).items() if k != "iteration"}
        data.update({f"time/{k}_s": v for k, v in phase_seconds.items()})
        data["time/steps_per_s"] = record["phys"] / max(record["elapsed_s"], 1e-9)
        self.run.log(data, step=record["iteration"])

    def evaluation(self, iteration, path: Path, prefix="eval"):
        if self.run is None:
            return
        trials = json.loads(path.read_bytes())["after"]
        self.run.log({f"{prefix}/{k}": v for k, v in repeat_mean(trials).items()}, step=iteration)

    def finish(self, summary):
        if self.run is None:
            return
        keys = ("steps_per_s", "train_s", "wall_s", "phase_s", "torch_peak_mib", "device_peak_mib",
                "phys_steps", "policy_updates", "world_updates")
        final = flatten({k: summary[k] for k in keys}) | {f"after/{k}": v for k, v in scores(summary["after"]).items()}
        self.run.summary.update({f"final/{k}": v for k, v in final.items()})
        self.run.finish()
