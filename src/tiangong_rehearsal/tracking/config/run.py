"""Resolved settings for training, evaluation and replay."""

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from .task import TaskCfg


@dataclass
class AlgoCfg:
    method: Literal["sm", "ppo"] = "sm"
    envs: int = 128
    iterations: int = 200
    seed: int = 43
    context_dim: int = 16
    hand_weight: float = 100.0
    hand_geometry: str = "landmarks"
    token_norm: Literal["none", "layernorm", "rmsnorm"] = "none"
    token_hinge_weight: float = 0.0
    fsq: bool = False
    full_width: bool = False
    codec: Path | None = None
    warm_start: Path | None = None
    warm_start_sha256: str | None = None
    unified_config: Path | None = None
    wm_width: int = 384
    buffer_steps: int = 384
    wm_updates: int = 5
    wm_batch: int = 192
    sm_steps: int = 6
    ppo_steps: int = 24
    warmup: int = 20
    policy_batch: int = 96
    lr_decay_start: int = 0


@dataclass
class DataCfg:
    data_seed: int = 1627
    train_per_vendor: int = 8
    all_train: bool = False
    development: bool = False
    dev_group: int = 1
    codec_splits: Path | None = None


@dataclass
class EvalCfg:
    eval_panel: Path | None = None
    eval_per_vendor: int = 2
    eval_steps: int = 125
    eval_repeats: int = 1
    eval_every: int = 0
    long_eval_steps: int = 0
    long_eval_per_vendor: int = 2
    long_eval_every: int = 2000


@dataclass
class LogCfg:
    out: Path = Path(".")
    save_every: int = 50
    reward_terms_every: int = 0
    wandb_project: str | None = None
    wandb_entity: str | None = None
    wandb_group: str | None = None
    wandb_name: str | None = None


@dataclass
class RunConfig:
    task: TaskCfg
    task_preset: str | None = None
    algo: AlgoCfg = field(default_factory=AlgoCfg)
    data: DataCfg = field(default_factory=DataCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    log: LogCfg = field(default_factory=LogCfg)

    @property
    def span_selection(self):
        return SimpleNamespace(**vars(self.data), **vars(self.eval))


GROUPS = {"algo": AlgoCfg, "data": DataCfg, "eval": EvalCfg, "log": LogCfg}
