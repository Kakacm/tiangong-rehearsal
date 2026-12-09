"""Command-line flags shared by SuperMimic and PPO."""

import argparse
import json
from dataclasses import fields
from pathlib import Path

from ..config.load import cli_task, load_run_config, run_config_dict
from ..config.presets import TASKS, run_preset
from ..config.run import GROUPS, RunConfig
from ..config.task import ACTION_MODES

PANEL_REPEATS = 16


def invalid_number(value):
    raise ValueError(f"Invalid JSON number {value}")


def overrides(cfg, assignments):
    data = run_config_dict(cfg)
    for assignment in assignments:
        path, sep, raw = assignment.partition("=")
        if not sep:
            raise ValueError(f"Expected --set key=value, got {assignment}")
        keys = path.split(".")
        current = data
        if keys[0] not in (*GROUPS, "task"):
            raise ValueError(f"Unknown config key {path}")
        for key in keys[:-1]:
            if not isinstance(current, dict) or key not in current:
                raise ValueError(f"Unknown config key {path}")
            current = current[key]
        if not isinstance(current, dict) or keys[-1] not in current:
            raise ValueError(f"Unknown config key {path}")
        current[keys[-1]] = json.loads(raw, parse_constant=invalid_number)
    return load_run_config(data)


def parse_args(argv=None) -> RunConfig:
    parser = argparse.ArgumentParser(
        description="Train the 43-drive Tiangong tracker.", argument_default=argparse.SUPPRESS
    )
    run = parser.add_argument_group("run")
    run.add_argument("--method", choices=("sm", "ppo"), required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--set", action="append", metavar="KEY=JSON", help="Override a resolved config field (repeatable)")
    run.add_argument("--envs", type=int)
    run.add_argument("--iterations", type=int)
    run.add_argument("--seed", type=int)
    run.add_argument(
        "--preset", choices=TASKS, help="Starting configuration; explicit CLI options override it"
    )
    run.add_argument(
        "--warm-start", type=Path, help="Restore SuperMimic weights. Iterations count from the original run."
    )
    run.add_argument("--warm-start-sha256", help="Expected digest of the warm-start checkpoint")
    policy = parser.add_argument_group("SONIC policy and tracking task")
    policy.add_argument(
        "--action-mode",
        choices=ACTION_MODES,
        help="body: the policy commands the 29 DEX joints, the neck and Revo2 follow the reference",
    )
    policy.add_argument("--hand-weight", type=float)
    policy.add_argument(
        "--context-dim", type=int, choices=(16, 32), help="Body/camera coordinates per passthrough token slot"
    )
    policy.add_argument("--pelvis-drift", choices=("exp50", "exp150", "pseudo_huber100"))
    policy.add_argument(
        "--reward-profile",
        choices=("v1", "v2", "v3"),
        help="v2: planar pelvis velocity, planted feet, coarse+fine upper-body terms, 0.5 m drift termination. "
        "v3: v2 with per-leg, per-arm and waist joint terms, per-hand camera fingertips, 5 mm arm-torso clearance",
    )
    policy.add_argument("--hand-geometry", choices=("landmarks", "retarget"))
    policy.add_argument("--fsq", action=argparse.BooleanOptionalAction, help="32-level FSQ token, as in SONIC")
    policy.add_argument("--token-norm", choices=("none", "layernorm", "rmsnorm"), help="Normalize each body token slot before FSQ or tanh")
    policy.add_argument("--token-hinge-weight", type=float, help="Body encoder penalty on raw coordinates beyond ±1.5")
    policy.add_argument("--full-width", action=argparse.BooleanOptionalAction)
    policy.add_argument("--codec", type=Path)
    policy.add_argument("--unified-config", type=Path, help="S0-B alignment YAML with paired_window_dir")
    policy.add_argument(
        "--body-position-weight", type=float, help="Weight shared by stance and arm links in the reset frame"
    )
    policy.add_argument("--fall-penalty", type=float, help="Cost charged once when height or tilt fails")
    reference = parser.add_argument_group("reference motions")
    reference.add_argument("--data-seed", type=int)
    reference.add_argument("--train-per-vendor", type=int)
    reference.add_argument(
        "--all-train", action="store_true", help="Use all training spans with an outgoing transition"
    )
    reference.add_argument(
        "--codec-splits", type=Path, help="Reference-cache manifest with source-disjoint splits"
    )
    reference.add_argument(
        "--development", action="store_true", help="Use reserved training episodes for evaluation"
    )
    reference.add_argument("--dev-group", type=int, choices=(1, 2))
    learner = parser.add_argument_group("SuperMimic learner")
    learner.add_argument("--wm-width", type=int)
    learner.add_argument("--buffer-steps", type=int)
    learner.add_argument("--wm-updates", type=int)
    learner.add_argument("--wm-batch", type=int)
    learner.add_argument("--sm-steps", type=int)
    learner.add_argument("--warmup", type=int)
    learner.add_argument("--policy-batch", type=int)
    learner.add_argument(
        "--lr-decay-start", type=int, help="Cosine-decay the actor rate to 10%% from this iteration; 0 keeps it fixed"
    )
    evaluation = parser.add_argument_group("evaluation and logging")
    evaluation.add_argument("--eval-panel", type=Path, help="Use verified held-out spans from a frozen panel")
    evaluation.add_argument("--eval-per-vendor", type=int)
    evaluation.add_argument("--eval-steps", type=int)
    evaluation.add_argument("--eval-repeats", type=int)
    evaluation.add_argument(
        "--eval-every", type=int, help="Interval between fresh-process fixed-clip evaluations"
    )
    evaluation.add_argument(
        "--long-eval-steps", type=int, help="Steps of the separate long-horizon drift evaluation; 0 disables it"
    )
    evaluation.add_argument("--long-eval-per-vendor", type=int)
    evaluation.add_argument("--long-eval-every", type=int)
    evaluation.add_argument("--save-every", type=int)
    evaluation.add_argument(
        "--reward-terms-every", type=int, help="Interval between per-term physical reward records"
    )
    evaluation.add_argument("--wandb-project", help="Mirror training records and evaluations to this W&B project")
    evaluation.add_argument("--wandb-entity", help="W&B team or user; defaults to the logged-in account")
    evaluation.add_argument("--wandb-group", help="Group related runs, e.g. one SuperMimic/PPO timing pair")
    evaluation.add_argument("--wandb-name", help="Run name; defaults to the output directory name")
    options = vars(parser.parse_args(argv))
    if "eval_panel" in options:
        options.setdefault("eval_repeats", PANEL_REPEATS)
    cfg = run_preset(options.get("preset"))
    try:
        cfg.task = cli_task(cfg.task, options)
        for name, group in GROUPS.items():
            for f in fields(group):
                if f.name in options:
                    setattr(getattr(cfg, name), f.name, options[f.name])
        return overrides(cfg, options["set"]) if "set" in options else cfg
    except (TypeError, ValueError) as error:
        parser.error(str(error))
