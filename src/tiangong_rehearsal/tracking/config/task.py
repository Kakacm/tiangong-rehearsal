from dataclasses import dataclass, field, fields
from math import isfinite

from .curriculum import CurriculumCfg
from .terms import ObservationCfg, RewTerm, TerminationCfg


ACTION_MODES = ("passthrough", "body")
DEFAULT_ACTION = "passthrough"


@dataclass
class ActionCfg:
    mode: str = DEFAULT_ACTION

    def __post_init__(self):
        if self.mode not in ACTION_MODES:
            raise ValueError(f"Unsupported action mode {self.mode!r}. Choose passthrough or body.")


@dataclass(eq=False)
class TaskCfg:
    action: ActionCfg
    rewards: dict[str, RewTerm]
    terminations: TerminationCfg = field(default_factory=TerminationCfg)
    observations: ObservationCfg = field(default_factory=ObservationCfg)
    fall_penalty: float = 0.0
    curriculum: CurriculumCfg = field(default_factory=CurriculumCfg)

    def __post_init__(self):
        self.curriculum.validate(self.rewards, self.terminations)
        if not isfinite(self.fall_penalty) or self.fall_penalty < 0:
            raise ValueError("Fall penalty must be finite and nonnegative")
        if "fall_event" in self.rewards:
            raise ValueError("fall_event is reserved for the termination penalty")

    def __eq__(self, other):
        if not isinstance(other, TaskCfg):
            return NotImplemented
        return all(getattr(self, f.name) == getattr(other, f.name) for f in fields(TaskCfg))
