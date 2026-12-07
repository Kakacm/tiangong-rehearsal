from dataclasses import dataclass, field
from math import cos, isfinite, pi


@dataclass
class Schedule:
    start: float
    end: float
    begin: int = 0
    finish: int = 0
    shape: str = "linear"

    def __post_init__(self):
        if not all(isfinite(x) and x >= 0 for x in (self.start, self.end)):
            raise ValueError("Schedule values must be finite and nonnegative")
        if not isinstance(self.begin, int) or not isinstance(self.finish, int) or not 0 <= self.begin <= self.finish:
            raise ValueError("Expected integer schedule iterations with 0 <= begin <= finish")
        if self.shape not in ("linear", "cosine"):
            raise ValueError(f"Unknown schedule shape {self.shape!r}")

    def __call__(self, iteration):
        if iteration >= self.finish:
            return self.end
        if iteration <= self.begin:
            return self.start
        t = (iteration - self.begin) / (self.finish - self.begin)
        if self.shape == "cosine":
            t = (1 - cos(pi * t)) / 2
        return self.start + t * (self.end - self.start)


@dataclass
class CurriculumCfg:
    drift_limit: Schedule | None = None
    push_scale: Schedule | None = None
    reward_scale: dict[str, Schedule] = field(default_factory=dict)
    relative: bool = False

    def validate(self, rewards, terminations):
        if self.drift_limit and self.drift_limit.end != terminations.drift_limit:
            raise ValueError("The final curriculum drift limit must equal the task termination limit")
        if set(self.reward_scale) - rewards.keys():
            raise ValueError("Unknown reward in curriculum")
        if any(s.end != 1 for s in [self.push_scale, *self.reward_scale.values()] if s):
            raise ValueError("Final push and reward scales must equal 1")

    @classmethod
    def from_dict(cls, data):
        schedules = {k: Schedule(**v) if v is not None else None for k, v in data.items()
                     if k in ("drift_limit", "push_scale")}
        rewards = {k: Schedule(**v) for k, v in data.get("reward_scale", {}).items()}
        return cls(**(data | schedules | dict(reward_scale=rewards)))
