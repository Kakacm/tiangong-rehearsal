"""Configuration for both training methods. Field names are also the saved setup.json schema."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..config.load import legacy_task_cfg


@dataclass
class RunConfig:
    method: Literal["sm", "ppo"]
    out: Path
    envs: int = 128
    iterations: int = 200
    seed: int = 43
    action_mode: str = "midpoint"
    preset: str | None = None
    context_dim: int = 16
    pelvis_drift: str = "exp50"
    reward_profile: str = "v1"
    hand_weight: float = 100.0
    hand_geometry: str = "landmarks"
    fsq: bool = False
    full_width: bool = False
    body_position_weight: float = 0.0
    fall_penalty: float = 0.0
    codec: Path | None = None
    codec_splits: Path | None = None
    warm_start: Path | None = None
    warm_start_sha256: str | None = None
    data_seed: int = 1627
    train_per_vendor: int = 8
    all_train: bool = False
    development: bool = False
    dev_group: int = 1
    wm_width: int = 384
    buffer_steps: int = 384
    wm_updates: int = 5
    wm_batch: int = 192
    sm_steps: int = 6
    warmup: int = 20
    policy_batch: int = 96
    lr_decay_start: int = 0
    eval_panel: Path | None = None
    eval_per_vendor: int = 2
    eval_steps: int = 125
    eval_repeats: int = 1
    eval_every: int = 0
    long_eval_steps: int = 0
    long_eval_per_vendor: int = 2
    long_eval_every: int = 2000
    save_every: int = 50
    reward_terms_every: int = 0
    wandb_project: str | None = None
    wandb_entity: str | None = None
    wandb_group: str | None = None
    wandb_name: str | None = None


    @property
    def task(self):
        return legacy_task_cfg(vars(self))


PANEL_REPEATS = 16

PRESETS = {
    "passthrough_v1": dict(
        action_mode="passthrough",
        full_width=True,
        hand_geometry="retarget",
        hand_weight=1000.0,
        body_position_weight=1.0,
        fall_penalty=1.0,
        context_dim=32,
        pelvis_drift="pseudo_huber100",
    ),
    "body_v1": dict(
        action_mode="body",
        fsq=True,
        full_width=True,
        body_position_weight=1.0,
        fall_penalty=1.0,
        pelvis_drift="pseudo_huber100",
    ),
    "body_v2": dict(
        action_mode="body",
        fsq=True,
        full_width=True,
        body_position_weight=1.0,
        fall_penalty=1.0,
        pelvis_drift="exp150",
        reward_profile="v2",
        lr_decay_start=10000,
        long_eval_steps=1500,
    ),
}
PRESETS["body_v3"] = PRESETS["body_v2"] | dict(reward_profile="v3")


def parse_args(argv=None) -> RunConfig:
    parser = argparse.ArgumentParser(
        description="Train the 43-drive Tiangong tracker.", argument_default=argparse.SUPPRESS
    )
    run = parser.add_argument_group("run")
    run.add_argument("--method", choices=("sm", "ppo"), required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--envs", type=int)
    run.add_argument("--iterations", type=int)
    run.add_argument("--seed", type=int)
    run.add_argument(
        "--preset", choices=PRESETS, help="Starting configuration; explicit CLI options override it"
    )
    run.add_argument(
        "--warm-start", type=Path, help="Restore SuperMimic weights. Iterations count from the original run."
    )
    run.add_argument("--warm-start-sha256", help="Expected digest of the warm-start checkpoint")
    policy = parser.add_argument_group("SONIC policy and tracking task")
    policy.add_argument(
        "--action-mode",
        choices=("legacy", "midpoint", "residual", "passthrough", "body"),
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
    policy.add_argument("--full-width", action=argparse.BooleanOptionalAction)
    policy.add_argument("--codec", type=Path)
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
    return RunConfig(**(PRESETS.get(options.get("preset"), {}) | options))
