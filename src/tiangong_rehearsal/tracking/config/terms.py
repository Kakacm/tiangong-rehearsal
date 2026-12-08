from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite

from torch import Tensor


@dataclass
class RewTerm:
    func: Callable[..., Tensor]
    weight: float
    params: dict = field(default_factory=dict)
    positive: bool = True

    def __post_init__(self):
        if not isfinite(self.weight) or self.weight < 0:
            raise ValueError("Reward weights must be finite and nonnegative")


@dataclass
class TerminationCfg:
    height_limit: float = 0.25
    tilt_limit: float = 0.8
    drift_limit: float | None = None
    height_width: float = 0.02
    tilt_width: float = 0.04
    drift_width: float = 0.02


@dataclass
class ObservationCfg:
    critic_reset_offset: bool = False
    reset_offset_clamp: float = 0.5
    head_hand_conditioning: bool = False
    current_head_hand_state: bool = False

    def __post_init__(self):
        if not isfinite(self.reset_offset_clamp) or self.reset_offset_clamp <= 0:
            raise ValueError("reset_offset_clamp must be finite and positive")
