"""Physical rollouts for both learners. Keep the terminal successor before resetting its lane."""

import torch

from ..env import draw_delays
from ..tasks.state import history_step, proprio, split


class PhysicalCollector:
    def __init__(self, task, bank, domain, seed):
        self.task, self.bank, self.domain = task, bank, domain
        env = task.env
        self.generator = torch.Generator(device=env.device).manual_seed(seed)
        lanes = torch.arange(env.count, device=env.device)
        self.frame = torch.zeros_like(lanes)
        self.clip = self.frame.clone()
        self.reset_bin = self.frame.clone()
        self.human_branch = torch.zeros_like(lanes, dtype=torch.bool)
        self.previous_action = torch.zeros(env.count, task.action_dim, device=env.device)
        self.history = torch.zeros(env.count, 10, 6 + 3 * task.action_dim, device=env.device)
        self.origin_xy = torch.zeros(env.count, 2, device=env.device)
        self.episode_steps = self.frame.clone()
        self.episode_return = torch.zeros(env.count, device=env.device)
        self.reset(lanes)

    def reset(self, ids):
        if not len(ids):
            return
        env = self.task.env
        frame, clip, reset_bin = self.bank.sample(len(ids), self.generator)
        self.frame[ids], self.clip[ids], self.reset_bin[ids] = frame, clip, reset_bin
        self.previous_action[ids] = 0
        self.episode_return[ids] = 0
        self.episode_steps[ids] = 0
        self.human_branch[ids] = torch.randint(
            2, (len(ids),), device=env.device, generator=self.generator
        ).bool()
        env.queue.delay[ids] = draw_delays(env.drives, len(ids), self.generator, env.device)
        self.task.reset_pose(self.bank, frame, ids)
        current = self.task.read()[ids]
        self.origin_xy[ids] = current[:, :2]
        self.history[ids] = proprio(current, self.previous_action[ids], self.task.neutral)[:, None]

    @torch.no_grad()
    def step(self, policy, noise, log_std=None, reward_terms=None):
        env = self.task.env
        frame = self.frame.clone()
        current = self.task.read()
        previous_geom = self.task.geom(*self.task.actual_fk())
        history = self.history.clone()
        branch = self.human_branch.clone()
        mean, hand, _ = policy.commands(self.bank.window(frame), split(current).rotation, history, branch)
        sigma = noise if log_std is None else log_std.exp().expand_as(mean)
        action = mean + torch.randn(mean.shape, device=env.device, generator=self.generator) * sigma

        # Capture the pre-action delay queue and push clock for imagined rollouts.
        delays = env.queue.delay.clone()
        last_command = env.queue.history[0].clone()
        previous_action = self.previous_action.clone()
        timer = self.domain.timer.clone()
        origin = self.origin_xy.clone()
        joint_target = self.bank.arr["q"][frame + 1] if self.task.needs_reference else None
        command = self.task.command(action, self.domain.offset, joint_target, hand)
        applied, _ = env.step(command)
        push = self.domain.push(self.task.reward_manager.push_scale)
        successor = self.task.read()

        scored = self.task.reward(
            successor,
            self.task.geom(*self.task.actual_fk()),
            previous_geom,
            self.bank,
            frame,
            action,
            previous_action,
            breakdown=reward_terms is not None,
            origin_xy=origin,
        )
        reward, fall = scored[:2]
        if reward_terms is not None:
            for key, value in scored[-1].items():
                reward_terms.setdefault(key, []).append(value.mean())
        end = self.bank.ends[self.clip]
        done = fall | (frame + 1 >= end)
        self.history = history_step(history, proprio(successor, action, self.task.neutral))
        self.previous_action = action.clone()
        self.frame = frame + 1
        self.episode_return += reward * (0.99**self.episode_steps)
        self.episode_steps += 1
        reset = done.nonzero().flatten()
        self.bank.feedback(self.reset_bin[reset], self.episode_return[reset])

        transition = {
            "s": current,
            "s1": successor,
            "f": frame,
            "end": end,
            "branch": branch,
            "hist": history,
            "last_cmd": last_command,
            "old": previous_action,
            "a": action,
            "applied": applied.reshape(len(action), -1),
            "delays": delays,
            "timer": timer,
            "push": push,
            "context": self.domain.context,
            "offset": self.domain.offset,
            "r": reward,
            "done": done,
            "fall": fall,
            "mu": mean,
            "origin_xy": origin,
        }
        if log_std is not None:
            transition["sigma"] = sigma.clone()
        self.reset(reset)
        return transition
