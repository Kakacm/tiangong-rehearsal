"""Time-major ring buffer with consecutive samples from a single physical episode."""

import torch


class ReplayBuffer:
    def __init__(self, steps, host=False):
        self.host = host
        self.steps = steps
        self.total = 0
        self.arr = {}

    def add(self, row):
        if not self.arr:
            self.arr = {
                k: x.new_empty((self.steps,) + x.shape, device="cpu" if self.host and k != "done" else x.device)
                for k, x in row.items() if k != "mu"
            }
        for k, arr in self.arr.items():
            arr[self.total % self.steps].copy_(row[k])
        self.total += 1

    def sample(self, n, length, generator):
        """Return time and lane indices. Only the final transition may terminate."""
        done = self.arr["done"]
        if min(self.total, self.steps) < length:
            raise ValueError("Replay window exceeds available steps")
        first = max(0, self.total - self.steps)
        starts = []
        lanes = []
        remaining = n
        offsets = torch.arange(length, device=done.device)
        for _ in range(32):
            candidate = torch.randint(
                first, self.total - length + 1, (remaining * 2,), device=done.device, generator=generator
            )
            lane = torch.randint(done.shape[1], candidate.shape, device=done.device, generator=generator)
            valid = ~done[(candidate[:, None] + offsets[:-1]) % self.steps, lane[:, None]].any(1)
            start, lane = candidate[valid][:remaining], lane[valid][:remaining]
            starts.append(start)
            lanes.append(lane)
            remaining -= len(lane)
            if remaining == 0:
                break
        if remaining:
            raise RuntimeError(f"Insufficient unbroken {length}-transition sequences")
        time = (torch.cat(starts)[None] + offsets[:, None]) % self.steps
        env = torch.cat(lanes)[None].expand_as(time)
        return time, env

    def fields(self, time, env, keys):
        if not self.host:
            return {k: self.arr[k][time, env] for k in keys}
        cpu_time, cpu_env = time.cpu(), env.cpu()
        return {
            k: self.arr[k][time, env] if k == "done" else self.arr[k][cpu_time, cpu_env].to(time.device)
            for k in keys
        }


def scheduled_actions(last, now, delay, older=None):
    i = torch.arange(4, device=now.device)
    if older is not None:
        commands = torch.cat((now.unsqueeze(-2), last.unsqueeze(-2), older), -2)
        index = ((delay.unsqueeze(-2) - i[:, None] + 3)//4).clamp_min(0)
        return commands.gather(-2, index).flatten(-2)
    return torch.where(i[:, None] < delay.unsqueeze(-2), last.unsqueeze(-2), now.unsqueeze(-2)).flatten(-2)
