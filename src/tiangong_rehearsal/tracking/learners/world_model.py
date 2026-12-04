"""Supervised multi-step fitting and held-out error of the SuperMimic dynamics model."""

import torch

from ..distributed import optimizer_step
from ..models.dynamics import delta
from ...third_party.supermimic import learner_utils


class WorldModelLearner:
    """Fit seven consecutive transitions (eight observed states) without crossing a reset."""

    window_states = 8

    def __init__(self, dynamics, device, lr=2e-4):
        self.dynamics = dynamics
        self.optimizers = learner_utils.build_optimizers([dynamics], lr, device=device)

    def update(self, replay, batch_size, generator):
        model = self.dynamics
        model.requires_grad_(True)
        transitions = self.window_states - 1
        times, lanes = replay.sample(batch_size, transitions, generator)
        batch = replay.fields(times, lanes, ("s", "s1", "applied", "context", "push"))
        predicted = batch["s"][0]
        loss = 0.0
        for step in range(transitions):
            predicted = model.step(
                predicted, batch["applied"][step], batch["context"][step], batch["push"][step]
            )
            error = delta(predicted, batch["s1"][step]) / model.error_scale
            loss = loss + error.square().mean() / transitions
        optimizer_step(learner_utils, self.optimizers, loss, model.parameters(), 1.0)
        return loss.detach()

    @torch.no_grad()
    def diagnose(self, tape, context):
        """Evaluate the same physical tape before and after learning, up to the first fall."""
        states, actions, alive = tape["states"], tape["applied"], tape["alive"]
        result = {}
        for horizon in (1, 8, 32):
            starts, lanes = alive[horizon - 1 :].nonzero(as_tuple=True)
            if not len(lanes):
                raise ValueError("No valid held-out dynamics trajectories")
            subset = torch.linspace(0, len(lanes) - 1, min(384, len(lanes)), device=lanes.device).long()
            starts, lanes = starts[subset], lanes[subset]
            predicted = states[starts, lanes]
            for step in range(horizon):
                predicted = self.dynamics.step(
                    predicted,
                    actions[starts + step, lanes],
                    context[lanes],
                    predicted.new_zeros(len(lanes), 6),
                )
            error = delta(predicted, states[starts + horizon, lanes])
            result[str(horizon)] = {
                "n": len(lanes),
                "scaled_rmse": float((error / self.dynamics.error_scale).square().mean().sqrt()),
                "joint_rmse_rad": float(error[:, 12:55].square().mean().sqrt()),
                "root_xyz_rmse_mm": float(error[:, :3].square().mean().sqrt() * 1000),
            }
        return result
