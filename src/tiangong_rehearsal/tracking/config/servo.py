from dataclasses import dataclass, field
from math import isfinite


@dataclass
class ServoCfg:
    stiffness: float
    damping: float
    rate_limit: float | None = None
    delay_substeps: tuple[int, int] = (0, 0)
    command_period: int = 1

    def __post_init__(self):
        self.delay_substeps = tuple(self.delay_substeps)
        if not all(isfinite(x) and x >= 0 for x in (self.stiffness, self.damping)):
            raise ValueError("Servo gains must be finite and nonnegative")
        if self.rate_limit is not None and not (isfinite(self.rate_limit) and self.rate_limit > 0):
            raise ValueError("Servo rate_limit must be positive (rad/s)")
        if not isinstance(self.command_period, int) or self.command_period < 1:
            raise ValueError("Servo command_period must be a positive integer")
        if (len(self.delay_substeps) != 2 or not all(isinstance(x, int) for x in self.delay_substeps)
                or not 0 <= self.delay_substeps[0] <= self.delay_substeps[1]):
            raise ValueError("Expected an inclusive nonnegative integer delay range")


@dataclass
class ServosCfg:
    neck: ServoCfg = field(default_factory=lambda: ServoCfg(20.0, 1.0))
    hand: ServoCfg = field(default_factory=lambda: ServoCfg(8.0, .15))

    @classmethod
    def from_dict(cls, data):
        return cls(**{name: ServoCfg(**settings) for name, settings in data.items()})

    @property
    def max_delay(self):
        return max(4, self.neck.delay_substeps[1], self.hand.delay_substeps[1])
