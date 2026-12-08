from dataclasses import dataclass, field

from .. import paths
from ..wam.configs.schema import load_config


@dataclass
class UnifiedSonicConfig:
    unified_checkpoint: str = ""
    unified_sha256: str = ""
    body_checkpoint: str = "runs/tracking/body_v5_scratch_20261207_183333_e11776/final.pt"
    head_hand_checkpoint: str = str(paths.DATA / "tracking/head_hand/tokenizer_v1/head_hand.pt")
    body_sha256: str = "948ed1823c69ef21e119c524d7a1377b2374736c7201795721529be91ccc8416"
    head_hand_sha256: str = "2cf6019fee17d3c6d23c8de90152a996d9314beac230581d99f001be8bc780be"
    modalities: tuple[str, ...] = ("human_ego", "smpl", "teleop")
    human_widths: tuple[int, ...] = (1024, 1024, 512, 512)
    smpl_widths: tuple[int, ...] = (2048, 1024, 512, 512)
    teleop_widths: tuple[int, ...] = (512, 512)
    hh_widths: tuple[int, ...] = (128, 128)
    human_dim: int = 35
    smpl_dim: int = 159
    teleop_dim: int = 39
    human_hand_dim: int = 128
    smpl_hand_dim: int = 128
    teleop_hand_dim: int = 14
    teleop_steps: int = 10
    smpl_decoder: bool = True
    align: float = 1.
    cycle: float = 1.
    recon: float = .01
    hh: float = 1.
    smpl_recon: float = .01
    lr: float = 3e-4
    min_lr: float = 1e-5
    steps: int = 30000
    batch_size: int = 512
    control_lr: float = 3e-5
    paired_window_dir: str = ""
    encoder_lr: float = 1e-4
    rollout_mixture: dict[str, float] = field(default_factory=lambda: {"robot": .4, "human_ego": .4, "smpl": .2})


def load_sonic_config(path, overrides=()):
    return load_config(UnifiedSonicConfig, path, overrides)

