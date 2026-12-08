from dataclasses import dataclass, field, fields
from math import isfinite

from .curriculum import CurriculumCfg
from .servo import ServosCfg
from .terms import ObservationCfg, RewTerm, TerminationCfg


ACTION_MODES = ("passthrough", "body")
DEFAULT_ACTION = "passthrough"
BODY_V5_NECK_PREVIEW_STEPS = 2


@dataclass
class ActionCfg:
    mode: str = DEFAULT_ACTION
    head_hand: str = "reference"
    head_hand_checkpoint: str | None = None
    head_hand_checkpoint_sha256: str | None = None
    neck_preview_steps: int = 0

    def __post_init__(self):
        if self.head_hand not in ("reference", "decoder") or self.head_hand == "decoder" and self.mode != "body":
            raise ValueError("A separate head/hand decoder requires a body policy")
        if self.head_hand == "decoder" and not self.head_hand_checkpoint:
            raise ValueError("The decoder requires a head_hand_checkpoint")
        if (
            isinstance(self.neck_preview_steps, bool)
            or not isinstance(self.neck_preview_steps, int)
            or self.neck_preview_steps < 0
        ):
            raise ValueError("neck_preview_steps must be a nonnegative integer")
        if self.neck_preview_steps and (self.mode != "body" or self.head_hand != "reference"):
            raise ValueError("Neck preview requires direct body reference head/hand control")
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
    servo: ServosCfg = field(default_factory=ServosCfg)

    def __post_init__(self):
        self.curriculum.validate(self.rewards, self.terminations)
        if self.observations.current_head_hand_state and (not self.observations.head_hand_conditioning or self.action.head_hand != "reference"):
            raise ValueError("Current-frame servo state requires direct head/hand conditioning")
        if self.observations.head_hand_conditioning and self.action.mode != "body":
            raise ValueError("Head/hand conditioning requires body control")
        if not isfinite(self.fall_penalty) or self.fall_penalty < 0:
            raise ValueError("Fall penalty must be finite and nonnegative")
        if "fall_event" in self.rewards:
            raise ValueError("fall_event is reserved for the termination penalty")

    def __eq__(self, other):
        if not isinstance(other, TaskCfg):
            return NotImplemented
        return all(getattr(self, f.name) == getattr(other, f.name) for f in fields(TaskCfg))
