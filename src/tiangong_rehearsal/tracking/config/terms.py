from collections.abc import Callable
from dataclasses import dataclass, field

from torch import Tensor


@dataclass
class RewTerm:
    func: Callable[..., Tensor]
    weight: float
    params: dict = field(default_factory=dict)
    positive: bool = True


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
