"""Critic-bootstrapped SuperMimic policy learning through predicted Tiangong dynamics."""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..distributed import optimizer_step
from ..models.dynamics import mlp
from ..tasks.domain_randomization import draw_push
from ..tasks.state import DT, critic_observation, history_step, split
from ...third_party.supermimic import learner_utils
from .replay_buffer import scheduled_actions

HORIZON = 32
GAMMA = 0.99
GAE_LAMBDA = 0.95

# Store physical reset state, servo queue and reference boundaries along with the observation.
START_FIELDS = (
    "s",
    "f",
    "end",
    "hist",
    "branch",
    "delays",
    "last_cmd",
    "old",
    "timer",
    "context",
    "offset",
    "origin_xy",
)


@dataclass
class ImaginedRollout:
    """Time-major tensors. states has one extra time step, frames index the pre-action reference."""

    states: Tensor
    frames: Tensor
    valid: Tensor
    reward: Tensor
    fall: Tensor
    alive: Tensor
    aux_loss: Tensor
    first_action: Tensor


def _sample_start(replay, batch_size, generator, check_grad, branches):
    times, lanes = replay.sample(batch_size, 1, generator)
    keys = START_FIELDS + tuple(k for k in ("servo_age", "older_commands") if k in replay.arr)
    start = replay.fields(times[0], lanes[0], keys)
    if check_grad and branches > 1:
        for _ in range(24):
            full = start["end"] - start["f"] >= HORIZON
            if all((full & (start["branch"] == i)).any() for i in range(branches)):
                break
            times, lanes = replay.sample(batch_size, 1, generator)
            start = replay.fields(times[0], lanes[0], keys)
    return start


def imagined_push(timer, step, generator, scale):
    return draw_push(len(timer), generator, timer.device, scale) * (timer == step + 1).unsqueeze(-1)


class ActorCriticPolicyLearner:
    def __init__(self, policy, task, dynamics, ctx_dim, lr=2e-4):
        self.encoder_gradient_probe = None
        self.policy = policy
        self.task = task
        self.dynamics = dynamics
        self.lr = lr
        offset_dim = 2 if task.critic_offset else 0
        self.critic = mlp([96 + 43 + 6 + ctx_dim + offset_dim, 256, 192, 1]).to(task.device)
        self.actor_optimizers = (
            [policy.actor_optimizer()] if hasattr(policy, "actor_optimizer") else
            learner_utils.build_optimizers([policy], lr, betas=(0.9, 0.95), device=task.device)
        )
        self.critic_optimizers = learner_utils.build_optimizers([self.critic], lr, device=task.device)

    def scale_actor_lr(self, factor):
        lr = self.lr * factor
        for optimizer in self.actor_optimizers:
            for group in optimizer.param_groups:
                lr = group.get("initial_lr", self.lr) * factor
                if torch.is_tensor(group["lr"]):
                    group["lr"].fill_(lr)
                else:
                    group["lr"] = lr
        return lr

    def imagine(self, start, bank, generator):
        history, last_command = start["hist"], start["last_cmd"]
        older = start.get("older_commands")
        states = [start["s"]]
        actions, auxiliary, frames, valid = [], [], [], []
        for step in range(HORIZON):
            requested_frame = start["f"] + step
            frame = torch.minimum(requested_frame, start["end"] - 1)
            frames.append(frame)
            valid.append(requested_frame < start["end"])
            current = states[-1]
            # The relative root orientation in every encoder must depend on this predicted state.
            window = bank.window(frame, supervision=True)
            action, hand, losses = self.policy.commands(
                window,
                split(current).rotation,
                history,
                start["branch"],
                auxiliary=True,
                per_sample=True,
            )
            command = self.task.drive_command(action, start["offset"], bank, frame + 1, window, hand)
            if "servo_age" in start:
                command = self.task.env.filter.apply(command, last_command, start["servo_age"] + step)
            applied = scheduled_actions(last_command, command, start["delays"], older)
            if older is not None:
                older = torch.cat((last_command.unsqueeze(-2), older[..., :-1, :]), -2)
            push = imagined_push(start["timer"], step, generator, self.task.reward_manager.push_scale)
            successor = self.dynamics.step(current, applied, start["context"], push)
            history = history_step(history, self.task.proprio(successor, action))
            states.append(successor)
            actions.append(action)
            auxiliary.append(sum(losses[key] * weight for key, weight in self.policy.aux_weights.items()))
            last_command = command

        # Batch FK over time; evaluate the same reward function as the physical collector.
        geometry = self.task.imagined_geom(torch.stack(states))
        previous_geom = {key: series[:-1] for key, series in geometry.items()}
        next_geom = {key: series[1:] for key, series in geometry.items()}
        frames = torch.stack(frames)
        valid = torch.stack(valid)
        stacked_actions = torch.stack(actions)
        states = torch.stack(states)
        previous_actions = torch.cat((start["old"][None], stacked_actions[:-1]))
        reward, fall, alive = self.task.reward(
            states[1:],
            next_geom,
            previous_geom,
            bank,
            frames,
            stacked_actions,
            previous_actions,
            origin_xy=start["origin_xy"],
        )
        return ImaginedRollout(states, frames, valid, reward, fall, alive, torch.stack(auxiliary), actions[0])

    def _actor_objective(self, rollout, start, bootstrap):
        alive, valid = rollout.alive, rollout.valid
        # Survival up to the START of each action, including the first fall exactly once.
        survival = (
            torch.cumprod(torch.cat((torch.ones_like(alive[:1]), alive[:-1] * valid[:-1]), 0), 0) * valid
        )
        reward = self.task.imagined_actor_reward(rollout.reward, rollout.fall, alive)
        if self.task.fall_penalty:
            self.imagined_reward_totals = torch.stack(
                ((reward.detach() * survival.detach()).sum(), survival.detach().sum())
            )
        discount = GAMMA ** torch.arange(HORIZON, device=reward.device)
        continues = start["f"] + HORIZON < start["end"]
        returns = (reward * survival * discount[:, None]).sum(0) + GAMMA**HORIZON * survival[-1] * alive[
            -1
        ] * continues * bootstrap
        regularizer = (rollout.aux_loss * valid).sum(0)
        if self.encoder_gradient_probe is not None:
            self.encoder_gradient_probe.before(-returns.mean(), regularizer.mean())
        return (-returns + regularizer).mean(), reward

    def _gradient_check(self, last_reward, rollout):
        objective = (last_reward * rollout.valid[-1]).mean()
        weights = (self.policy.gradient_inputs() if hasattr(self.policy, "gradient_inputs") else
                   {name: getattr(self.policy, name).module[0].weight for name in self.policy.encoders})
        encoders = tuple(weights)
        inputs = (rollout.first_action, *weights.values())
        grads = torch.autograd.grad(objective, inputs, retain_graph=True, allow_unused=False)
        names = ("action_0", *(f"{name}_encoder" for name in encoders))
        norms = {name: float(grad.norm()) for name, grad in zip(names, grads)}
        if not all(0 < norm < float("inf") for norm in norms.values()):
            raise FloatingPointError(f"Missing late physical reward gradients {norms}")
        return norms

    def _fit_critic(self, rollout, current, tail, end, max_return, generator):
        self.critic.requires_grad_(True)
        with torch.no_grad():
            values = self.critic(current).squeeze(-1)
            tail_value = self.critic(tail.detach()).squeeze(-1)
            advantage = torch.zeros_like(tail_value)
            targets = []
            nonterminal = ~rollout.fall & rollout.valid & (rollout.frames + 1 < end)
            for step in reversed(range(HORIZON)):
                next_value = tail_value if step == HORIZON - 1 else values[step + 1]
                advantage = (
                    rollout.reward[step]
                    + GAMMA * nonterminal[step] * next_value
                    - values[step]
                    + GAMMA * GAE_LAMBDA * nonterminal[step] * advantage
                )
                targets.append((advantage + values[step]).clamp(max=max_return))
            targets = torch.stack(targets[::-1])[rollout.valid].detach()
        observations = current[rollout.valid]
        for _ in range(2):
            order = torch.randperm(len(targets), device=observations.device, generator=generator)
            for indices in order.chunk(2):
                error = self.critic(observations[indices]).squeeze(-1) - targets[indices]
                optimizer_step(
                    learner_utils,
                    self.critic_optimizers,
                    error.square().mean(),
                    self.critic.parameters(),
                    1.0,
                    count=len(indices),
                )

    def update(self, replay, bank, batch_size, generator, check_grad=False):
        self.dynamics.requires_grad_(False)
        self.critic.requires_grad_(False)
        start = _sample_start(replay, batch_size, generator, check_grad, len(self.policy.encoders))
        rollout = self.imagine(start, bank, generator)
        context = start["context"].expand(HORIZON, -1, -1)
        origin = start["origin_xy"].expand(HORIZON, -1, -1) if self.task.critic_offset else None
        clamp = self.task.cfg.observations.reset_offset_clamp
        current = critic_observation(rollout.states[:-1].detach(), rollout.frames, bank, context, origin, clamp)
        tail = critic_observation(
            rollout.states[-1], rollout.frames[-1] + 1, bank, context[-1], origin[-1] if origin is not None else None, clamp
        )
        max_return = self.task.reward_max * DT / (1 - GAMMA)
        bootstrap = self.critic(tail).squeeze(-1).clamp(max=max_return)
        loss, actor_reward = self._actor_objective(rollout, start, bootstrap)
        gradients = self._gradient_check(actor_reward[-1], rollout) if check_grad else None
        optimizer_step(learner_utils, self.actor_optimizers, loss, self.policy.parameters(), 1.0, 0.1)
        if self.encoder_gradient_probe is not None:
            self.encoder_gradient_probe.after()
        self._fit_critic(rollout, current, tail, start["end"], max_return, generator)
        return float(rollout.reward[rollout.valid].detach().mean()), gradients
