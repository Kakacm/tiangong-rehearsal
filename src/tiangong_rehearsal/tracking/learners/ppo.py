"""Adapt Newton rollouts to the released SONIC PPO trainer, including its GAE, loss and KL schedule."""

from types import SimpleNamespace

import torch
from accelerate import Accelerator
from torch import nn

from ...third_party.gear_sonic.trl.trainer.ppo_trainer_aux_loss import TRLAuxLossPPOTrainer
from ..distributed import average_gradients, size
from ..models.dynamics import mlp
from ..models.sonic import TokenPolicy
from ..tasks.state import critic_observation, split


class SonicPPO(TRLAuxLossPPOTrainer):
    rollout_steps = 24

    def __init__(self, policy: TokenPolicy, ctx_dim, device, critic_offset=False, reset_offset_clamp=0.5):
        # Upstream consumes these settings in _compute_returns, _compute_loss and the KL scheduler.
        self.policy = policy
        self.critic_offset = critic_offset
        self.reset_offset_clamp = reset_offset_clamp
        self.value = mlp([96 + 43 + 6 + ctx_dim + 2 * critic_offset, 384, 256, 128, 1]).to(device)
        self.log_std = nn.Parameter(
            torch.full((policy.action_dim,), float(torch.tensor(0.05).log()), device=device)
        )
        self.params = [*policy.parameters(), *self.value.parameters(), self.log_std]
        self.accelerator = Accelerator()
        self.args = SimpleNamespace(learning_rate=2e-5, cliprange=0.2, cliprange_value=0.2, vf_coef=1.0)
        self.optimizer = torch.optim.Adam(self.params, lr=self.args.learning_rate)
        self.gamma, self.lam = 0.99, 0.95
        self.entropy_coef = 0.01
        self.desired_kl = 0.01
        self.adaptive_lr_min, self.adaptive_lr_max = 1e-5, 2e-4
        self.sync_advantage_normalization = size() > 1
        self.multi_critic_advantage_weights = None
        self.use_symmetry = False
        self.compute_imgaug_bc_loss = False
        self.compute_aux_loss = True
        self.aux_loss_scale = 1.0
        self.config = {}

    @torch.no_grad()
    def _advantages(self, rows, bank):
        fields = ("hist", "s", "s1", "branch", "a", "mu", "sigma", "done", "f", "context", "r", "origin_xy")
        batch = {key: torch.stack([row[key] for row in rows]) for key in fields}
        origin = batch["origin_xy"] if self.critic_offset else None
        observations = critic_observation(batch["s"], batch["f"], bank, batch["context"], origin, self.reset_offset_clamp)
        values = self.value(observations)
        tail = self.value(
            critic_observation(
                batch["s1"][-1],
                batch["f"][-1] + 1,
                bank,
                batch["context"][-1],
                origin[-1] if origin is not None else None,
                self.reset_offset_clamp,
            )
        )
        returns, advantages = self._compute_returns(
            values, tail, {"rewards": batch["r"].unsqueeze(-1), "dones": batch["done"].unsqueeze(-1)}
        )
        old_policy = torch.distributions.Normal(batch["mu"], batch["sigma"])
        batch.update(
            critic=observations,
            values=values,
            returns=returns,
            advantages=advantages,
            logprobs=old_policy.log_prob(batch["a"]).sum(-1),
        )
        return {key: value.flatten(0, 1) for key, value in batch.items()}

    def _minibatch_loss(self, batch, indices, bank):
        reference = bank.window(batch["f"][indices], supervision=True)
        root_rotation = split(batch["s"][indices]).rotation
        mean, losses = self.policy.actor(
            reference, root_rotation, batch["hist"][indices], batch["branch"][indices], auxiliary=True
        )
        sigma = self.log_std.exp().expand_as(mean)
        distribution = torch.distributions.Normal(mean, sigma)
        forward = {
            "policy_results": {
                "logprobs": distribution.log_prob(batch["a"][indices]).sum(-1),
                "action_std": sigma,
                "action_mean": mean,
                "entropy": distribution.entropy().sum(-1),
                "aux_losses": losses,
                "aux_loss_coef": self.policy.aux_weights,
            },
            "value_results": self.value(batch["critic"][indices]),
        }
        padding = torch.zeros(len(indices), device=indices.device, dtype=torch.bool)
        minibatch = {
            "mb_obs_dict": {},
            "mb_old_mu": batch["mu"][indices],
            "mb_old_sigma": batch["sigma"][indices],
            "mb_values": batch["values"][indices],
            "mb_return": batch["returns"][indices],
            "mb_logprobs": batch["logprobs"][indices],
            "mb_advantage": batch["advantages"][indices],
            "mb_padding_mask": padding,
            "mb_padding_mask_p1": padding,
            "micro_batch_inds": indices,
        }
        return self._compute_loss(forward, minibatch)["loss"]

    def update(self, rows, bank, g):
        batch = self._advantages(rows, bank)
        for _ in range(5):
            order = torch.randperm(len(batch["critic"]), generator=g, device=batch["critic"].device)
            for indices in order.chunk(4):
                loss = self._minibatch_loss(batch, indices, bank)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                average_gradients(self.params)
                nn.utils.clip_grad_norm_(self.params, 0.1, error_if_nonfinite=True)
                self.optimizer.step()
                with torch.no_grad():
                    self.log_std.clamp_(min=-6.907755, max=-0.693147)
        return float(loss.detach())
