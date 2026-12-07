from math import fsum

from ..tasks.state import DT
from .terminations import terminations


class RewardManager:
    def __init__(self, cfg):
        self.cfg = cfg

    @property
    def terms(self):
        return self.cfg.rewards

    @property
    def reward_max(self):
        return fsum(t.weight for t in self.terms.values() if t.positive)

    def __call__(self, ctx, breakdown=False):
        rates = {name: term.weight * term.func(ctx, **term.params) for name, term in self.terms.items()}
        fall, alive = terminations(ctx, self.cfg.terminations)
        reward = sum(rates.values()) * DT
        if self.cfg.fall_penalty:
            event = -self.cfg.fall_penalty * fall.to(reward.dtype)
            reward = reward + event
        if breakdown:
            contributions = {name: rate * DT for name, rate in rates.items()}
            if self.cfg.fall_penalty:
                contributions["fall_event"] = event
            return reward, fall, alive, contributions
        return reward, fall, alive
