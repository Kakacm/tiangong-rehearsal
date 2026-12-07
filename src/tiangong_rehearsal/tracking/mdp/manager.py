from math import fsum

from ..tasks.state import DT
from .terminations import terminations


class RewardManager:
    def __init__(self, terms, termination_cfg, fall_penalty):
        self.terms = terms
        self.termination_cfg = termination_cfg
        self.fall_penalty = fall_penalty

    @property
    def reward_max(self):
        return fsum(t.weight for t in self.terms.values() if t.positive)

    def __call__(self, ctx, breakdown=False):
        rates = {name: term.weight * term.func(ctx, **term.params) for name, term in self.terms.items()}
        fall, alive = terminations(ctx, self.termination_cfg)
        reward = sum(rates.values()) * DT
        if self.fall_penalty:
            event = -self.fall_penalty * fall.to(reward.dtype)
            reward = reward + event
        if breakdown:
            contributions = {name: rate * DT for name, rate in rates.items()}
            if self.fall_penalty:
                contributions["fall_event"] = event
            return reward, fall, alive, contributions
        return reward, fall, alive
