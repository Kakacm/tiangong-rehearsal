"""Safe, recursively inherited YAML with strict dataclass field and type checking."""
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import get_args, get_origin, get_type_hints

import yaml

from ... import paths


def _merge(base, patch):
    if not isinstance(patch, dict):
        raise ValueError("Expected a configuration mapping")
    for name, value in patch.items():
        if isinstance(base.get(name), dict) and isinstance(value, dict):
            _merge(base[name], value)
        else:
            base[name] = value
    return base


def _read(path, chain=()):
    path = Path(path).resolve()
    if path in chain:
        raise ValueError(f"Cyclic base_config at {path}")
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping at {path}")
    base = data.pop("base_config", None)
    return _merge(_read(path.parent / base, (*chain, path)) if base else {}, data)


def _typed(kind, value, key):
    if is_dataclass(kind):
        if not isinstance(value, dict):
            raise ValueError(f"{key} must be a mapping")
        hints = get_type_hints(kind)
        if unknown := value.keys() - hints.keys():
            raise ValueError(f"Unknown fields at {key}: {sorted(unknown)}")
        return kind(**{k: _typed(hints[k], v, f"{key}.{k}") for k, v in value.items()})
    if get_origin(kind) is tuple:
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{key} must be a sequence")
        return tuple(_typed(get_args(kind)[0], item, key) for item in value)
    if get_origin(kind) is dict:
        if not isinstance(value, dict):
            raise ValueError(f"{key} must be a mapping")
        k, v = get_args(kind)
        return {_typed(k, name, key): _typed(v, val, key) for name, val in value.items()}
    if kind is float and type(value) is int:
        return float(value)
    if type(value) is not kind:
        raise ValueError(f"{key} expects {kind.__name__}, got {value!r}")
    return value


def load_config(kind, path, overrides=()):
    data = _merge(asdict(kind()), _read(path))
    for setting in overrides:
        name, sep, raw = setting.partition("=")
        if not sep:
            raise ValueError(f"Expected --set key=value, got {setting!r}")
        keys = name.split(".")
        node = data
        for key in keys[:-1]:
            if key not in node or not isinstance(node[key], dict):
                raise ValueError(f"Invalid configuration path {name}")
            node = node[key]
        node[keys[-1]] = yaml.safe_load(raw)
    return _typed(kind, data, kind.__name__)


@dataclass
class GridConfig:
    dt_ns: int = 20_000_000
    horizon: int = 50
    dt_vis_ms: int = 125
    future_frames: int = 8
    height: int = 224
    width: int = 320
    history: int = 5
    done_ns: int = 100_000_000

    def __post_init__(self):
        if (self.dt_ns != 20_000_000 or self.horizon not in (50, 80) or self.history != 5
                or self.dt_vis_ms not in (125, 200) or self.future_frames not in (4, 8)
                or min(self.height, self.width) <= 0 or self.height % 32 or self.width % 32):
            raise ValueError("Invalid WAM control or visual grid")


@dataclass
class CodecConfig:
    video: str = "wan"
    vae_path: str = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    language_path: str = "nvidia/Cosmos-Reason2-2B"
    language_layer: int = -1
    language_dim: int = 2048
    latent_channels: int = 48
    patch: int = 2
    bridge_mode: str = "carry_safe_continuous"

    @property
    def action_dim(self):
        return {"carry_safe_continuous": 78, "direct_104d": 104}[self.bridge_mode]


@dataclass
class ModelConfig:
    init: str = "pretrained_1_3b"
    pretrained_text_dim: int = 4096
    pretrained_path: str = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
    hidden_size: int = 1536
    layers: int = 30
    heads: int = 12
    ffn_dim: int = 8960
    max_views: int = 3
    time_dim: int = 256
    state_tokens: int = 2
    kf_motion_tokens: int = 2
    enable_robot_motion_head: bool = True
    enable_smpl_motion_head: bool = True
    activation_checkpointing: bool = True


@dataclass
class LossConfig:
    act: float = 1.
    fut_vis: float = .5
    kf_vis: float = .5
    kf_mot: float = .5
    mot: float = .3
    prog: float = .2
    fk: float = .05
    teacher_action: float = .3
    distribution: str = "logit_normal"
    logit_mean: float = 0.
    logit_std: float = 1.
    shift: float = 1.
    cond_sigma: tuple[float, ...] = (0., .0245, .048, .0925)
    cond_probability: tuple[float, ...] = (.2, .2, .4, .2)


@dataclass
class TrainingConfig:
    steps: int = 40000
    batch_size: int = 8
    grad_accum: int = 2
    lr: float = 5e-5
    min_lr_ratio: float = .1
    warmup_steps: int = 1000
    stable_ratio: float = .75
    decay_ratio: float = .20
    weight_decay: float = .01
    beta1: float = .9
    beta2: float = .95
    eps: float = 1e-8
    ema_decay: float = .9995
    max_norm: float = 1.
    seed: int = 1234
    bf16: bool = True
    parallel: str = "ddp"
    save_every: int = 1000
    val_every: int = 500
    val_batches: int = 8
    wandb_project: str = ""
    crop_ratio: float = .95


@dataclass
class RTCConfig:
    train_prefix: bool = False
    min_ticks: int = 4
    max_ticks: int = 20
    noise_std: float = .1
    latency_ticks: int = 4
    hold_ticks: int = 10
    rpc_timeout_ms: int = 10000
    replan_ticks: int = 20
    done_threshold: float = .85
    progress_threshold: float = .90
    confirmations: int = 2
    ema_decay: float = .5


@dataclass
class DataConfig:
    manifest: str = ""
    manifest_sha256: str = ""
    norm_stats: str = ""
    norm_stats_sha256: str = ""
    cache_dir: str = ""
    mixture: dict[str, float] = field(default_factory=lambda: {"robot": .4, "human_ego": .4, "smpl": .2})


@dataclass
class WAMExperimentConfig:
    grid: GridConfig = field(default_factory=GridConfig)
    codec: CodecConfig = field(default_factory=CodecConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainingConfig = field(default_factory=TrainingConfig)
    rtc: RTCConfig = field(default_factory=RTCConfig)
    data: DataConfig = field(default_factory=DataConfig)
    sonic_config: str = str(paths.CONFIGS / "sonic/unified_v6_align.yaml")

    def __post_init__(self):
        if self.codec.action_dim not in (78, 104) or self.model.hidden_size % self.model.heads:
            raise ValueError("Invalid stream dimensions")
        if self.train.grad_accum < 1 or self.train.steps < 1 or self.codec.patch < 1:
            raise ValueError("Invalid training dimensions")


def load_wam_config(path, overrides=()):
    return load_config(WAMExperimentConfig, path, overrides)

