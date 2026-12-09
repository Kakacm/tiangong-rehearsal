"""Closed-loop evaluation on the same clips and actuator delays for every SONIC encoder."""

import torch

from ..env import draw_delays
from ..tasks.state import history_step, split
from .evaluation_metrics import EvaluationMetrics


@torch.no_grad()
def evaluate(task, bank, policy, seed, horizon, record=False, trace=False, quality=False):
    """Return clip metrics, optionally with a world-model tape or with reward and tracking traces."""
    env = task.env
    clip_count = len(bank.starts)
    used = len(policy.encoders) * clip_count
    paired = slice(0, used)
    if used > env.count:
        raise ValueError("Evaluation requires one lane per clip and encoder")
    lanes = torch.arange(env.count, device=env.device)
    clip = lanes % clip_count
    human_branch = (lanes >= clip_count) & (lanes < used)
    if hasattr(policy, "mixture"):
        human_branch = (lanes // clip_count) % len(policy.encoders)
    generator = torch.Generator(device=env.device).manual_seed(seed)
    delays = draw_delays(env.drives, clip_count, generator, env.device, env.servo)
    env.queue.delay.copy_(delays[clip])
    frame = bank.starts[clip].clone()
    if ((bank.ends[clip] - frame) < horizon).any():
        raise ValueError("Fixed trajectory shorter than evaluation")

    task.reset_pose(bank, frame, lanes)
    current = task.read()
    previous_action = torch.zeros(env.count, task.action_dim, device=env.device)
    history = task.proprio(current, previous_action)[:, None].expand(-1, 10, -1).clone()
    alive = torch.ones(env.count, dtype=torch.bool, device=env.device)
    duration = torch.zeros(env.count, device=env.device)
    returns = torch.zeros(env.count, device=env.device)
    initial_xy = current[:, :2].clone()
    metrics = EvaluationMetrics(bank, initial_xy[paired], quality, policy.encoders, task.cfg.terminations)
    if record:
        tape = {"states": [current[paired].clone()], "applied": [], "alive": []}

    for _ in range(horizon):
        previous_geom = task.geom(*task.actual_fk())
        reference = bank.window(frame)
        action, hand, _ = policy.commands(reference, split(current).rotation, history, human_branch)
        next_frame = frame + 1
        effective, contact = env.step(task.drive_command(action, 0.0, bank, next_frame, reference, hand), measure=True)
        current = task.read()
        actual = task.geom(*task.actual_fk())
        scored = task.reward(
            current,
            actual,
            previous_geom,
            bank,
            frame,
            action,
            previous_action,
            breakdown=trace,
            origin_xy=initial_xy,
        )
        reward, fall = scored[:2]
        if trace:
            metrics.record_terms(scored[-1], current, next_frame, alive)
        if record:
            tape["states"].append(current[paired].clone())
            tape["applied"].append(effective[paired].flatten(1).clone())
            tape["alive"].append(alive[paired].clone())
        returns += torch.where(alive, reward, 0.0)
        duration += alive
        metrics.observe(current[paired], {k: v[paired] for k, v in actual.items()}, next_frame[paired],
                        None if hand is None else hand[paired], alive[paired], contact[paired],
                        foot_impulse=env.foot_impulse[paired], floor=env.meta["floor_z"],
                        nominal=env.nominal_support_ns)
        alive &= ~fall
        history = history_step(history, task.proprio(current, action))
        previous_action = action
        frame = next_frame
    result = metrics.summarize(returns, duration, alive, trace)
    if record and not trace:
        return result, {key: torch.stack(steps) for key, steps in tape.items()}
    return result
