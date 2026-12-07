from dataclasses import dataclass, field, fields
from math import isfinite

from .terms import ObservationCfg, RewTerm, TerminationCfg


@dataclass
class ActionCfg:
    mode: str = "legacy"


@dataclass(eq=False)
class TaskCfg:
    action: ActionCfg
    rewards: dict[str, RewTerm]
    terminations: TerminationCfg = field(default_factory=TerminationCfg)
    observations: ObservationCfg = field(default_factory=ObservationCfg)
    fall_penalty: float = 0.0

    def __post_init__(self):
        if not isfinite(self.fall_penalty) or self.fall_penalty < 0:
            raise ValueError("Fall penalty must be finite and nonnegative")
        if "fall_event" in self.rewards:
            raise ValueError("fall_event is reserved for the termination penalty")

    def __eq__(self, other):
        if not isinstance(other, TaskCfg):
            return NotImplemented
        return all(getattr(self, f.name) == getattr(other, f.name) for f in fields(TaskCfg))
