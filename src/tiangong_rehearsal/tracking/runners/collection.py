"""Physical rollouts for both learners. Keep the terminal successor before resetting its lane."""

import torch

from ..tasks.state import history_step, split


class PhysicalCollector:
    def __init__(self, task, bank, domain, seed, mixture=None):
        self.task, self.bank, self.domain = task, bank, domain
        env = task.env
        self.generator = torch.Generator(device=env.device).manual_seed(seed)
        lanes = torch.arange(env.count, device=env.device)
        self.frame = torch.zeros_like(lanes)
        self.clip = self.frame.clone()
        self.reset_bin = self.frame.clone()
        self.mixture = mixture
        self.human_branch = torch.zeros_like(lanes, dtype=torch.bool if mixture is None else torch.long)
        self.previous_action = torch.zeros(env.count, task.action_dim, device=env.device)
        self.history = torch.zeros(env.count, 10, task.proprio_dim, device=env.device)
        self.origin_xy = torch.zeros(env.count, 2, device=env.device)
        self.episode_steps = self.frame.clone()
        self.episode_return = torch.zeros(env.count, device=env.device)
        self.reset(lanes)

    def reset(self, ids):
        if not len(ids):
            return
        frame, clip, reset_bin = self.bank.sample(len(ids), self.generator)
        self.frame[ids], self.clip[ids], self.reset_bin[ids] = frame, clip, reset_bin
        self.previous_action[ids] = 0
        self.episode_return[ids] = 0
        self.episode_steps[ids] = 0
        self.human_branch[ids] = torch.randint(
            2, (len(ids),), device=self.task.device, generator=self.generator
        ).bool() if self.mixture is None else torch.multinomial(self.mixture, len(ids), True, generator=self.generator)
        self.domain.reset_delays(ids, self.generator)
        self.task.reset_pose(self.bank, frame, ids)
        current = self.task.read()[ids]
        self.origin_xy[ids] = current[:, :2]
        self.history[ids] = self.task.proprio(current, self.previous_action[ids])[:, None]

    @torch.no_grad()
    def step(self, policy, noise, log_std=None, reward_terms=None):
        env = self.task.env
        frame = self.frame.clone()
        current = self.task.read()
        previous_geom = self.task.geom(*self.task.actual_fk())
        history = self.history.clone()
        branch = self.human_branch.clone()
        window = self.bank.window(frame)
        mean, hand, _ = policy.commands(window, split(current).rotation, history, branch)
        sigma = noise if log_std is None else log_std.exp().expand_as(mean)
        action = mean + torch.randn(mean.shape, device=env.device, generator=self.generator) * sigma

        # Capture the pre-action delay queue and push clock for imagined rollouts.
        delays = env.queue.delay.clone()
        last_command = env.queue.history[0].clone()
        servo_state = {}
        if env.filter.active:
            servo_state["servo_age"] = env.servo_age.clone()
        if env.queue.depth > 5:
            servo_state["older_commands"] = torch.stack(env.queue.history[4:env.queue.depth-1:4], -2)
        previous_action = self.previous_action.clone()
        timer = self.domain.timer.clone()
        origin = self.origin_xy.clone()
        command = self.task.drive_command(action, self.domain.offset, self.bank, frame + 1, window, hand)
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
        self.history = history_step(history, self.task.proprio(successor, action))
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
            **servo_state,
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
