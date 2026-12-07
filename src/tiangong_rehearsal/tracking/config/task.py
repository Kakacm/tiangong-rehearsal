from dataclasses import dataclass, field

from .terms import ObservationCfg, RewTerm, TerminationCfg


@dataclass
class ActionCfg:
    mode: str = "legacy"


@dataclass
class TaskCfg:
    action: ActionCfg
    rewards: dict[str, RewTerm]
    terminations: TerminationCfg = field(default_factory=TerminationCfg)
    observations: ObservationCfg = field(default_factory=ObservationCfg)
    fall_penalty: float = 0.0
