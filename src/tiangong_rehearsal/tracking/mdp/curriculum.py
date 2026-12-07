"""Iteration-based changes to the shared physical and imagined task."""

class Curriculum:
    def __init__(self, manager, start_iteration=0):
        self.manager = manager
        self.config = manager.cfg.curriculum
        self.start_iteration = start_iteration
        self.weights = {name: manager.terms[name].weight for name in self.config.reward_scale}
        self.final_drift = manager.cfg.terminations.drift_limit

    def apply(self, iteration):
        cfg, manager = self.config, self.manager
        i = iteration - self.start_iteration if cfg.relative else iteration
        values = {}
        if cfg.drift_limit:
            manager.cfg.terminations.drift_limit = values["drift_limit"] = cfg.drift_limit(i)
        if cfg.push_scale:
            manager.push_scale = values["push_scale"] = cfg.push_scale(i)
        if cfg.reward_scale:
            values["reward_scale"] = {k: s(i) for k, s in cfg.reward_scale.items()}
            for k, scale in values["reward_scale"].items():
                manager.terms[k].weight = self.weights[k] * scale
        return values

    def restore(self):
        self.manager.cfg.terminations.drift_limit = self.final_drift
        self.manager.push_scale = 1.0
        for k, weight in self.weights.items():
            self.manager.terms[k].weight = weight
