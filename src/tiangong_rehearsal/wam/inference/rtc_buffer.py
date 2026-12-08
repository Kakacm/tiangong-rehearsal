"""A single robot's committed 50 Hz timeline. All times refer to its monotonic capture clock."""

from dataclasses import dataclass
from enum import Enum
from threading import RLock
import torch


class ExecutionState(str, Enum):
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"


@dataclass(frozen=True)
class Replan:
    anchor_ns: int
    prefix: torch.Tensor
    mask: torch.Tensor
    delay: int


@dataclass
class WirePlan:
    tokens: torch.Tensor
    commands: torch.Tensor
    keyframe_token: torch.Tensor
    keyframe_command: torch.Tensor
    progress: torch.Tensor
    done: torch.Tensor


class RealTimeChunkBuffer:
    def __init__(self, grid, rtc, device):
        self.grid, self.rtc, self.device = grid, rtc, device
        self.lock = RLock()
        self.anchor = self.plan = self.pending = self.last_tick = None
        self.status = ExecutionState.RUNNING
        self.done_ema = self.progress_ema = None
        self.confirmed = 0
        self.hold = self.hold_since = None

    def _offset(self, ns):
        delta = ns - self.anchor
        tick, extra = divmod(delta, self.grid.dt_ns)
        if extra or not 0 <= tick < self.grid.horizon:
            raise ValueError("Control timestamp outside the committed chunk")
        return tick

    def request(self, anchor_ns, delay):
        with self.lock:
            if type(anchor_ns) is not int or not 0 <= delay < self.grid.horizon:
                raise ValueError("Invalid replan time or latency estimate")
            if self.pending is not None or self.anchor is not None and anchor_ns <= self.anchor:
                raise ValueError("Stale or concurrent replan request")
            prefix = torch.zeros(1, self.grid.horizon, 104, device=self.device)
            mask = torch.zeros(1, self.grid.horizon, dtype=torch.bool, device=self.device)
            if self.plan is not None:
                start = self._offset(anchor_ns)
                if start + delay > self.grid.horizon:
                    raise ValueError("Insufficient committed prefix")
                prefix[:, :delay] = (
                    self.plan.tokens[:, start : start + delay] if self.hold is None else self.hold[0][:, None]
                )
                mask[:, :delay] = True
            else:
                delay = 0
            self.pending = Replan(anchor_ns, prefix, mask, delay)
            return self.pending

    def commit(self, request, plan, now_ns):
        with self.lock:
            switch = request.anchor_ns + request.delay * self.grid.dt_ns
            if self.pending is not request or not request.anchor_ns <= now_ns <= switch:
                raise ValueError("Stale response or missed RTC handoff deadline")
            if self.last_tick is not None and self.last_tick >= switch:
                raise ValueError("Replan would rewrite an executed tick")
            shapes = (
                (plan.tokens, (1, self.grid.horizon, 104)),
                (plan.commands, (1, self.grid.horizon, 14)),
                (plan.keyframe_token, (1, 104)),
                (plan.keyframe_command, (1, 14)),
                (plan.progress, (1, 2)),
                (plan.done, (1, 2)),
            )
            for x, shape in shapes:
                if x.dtype != torch.float32 or x.shape != shape or not torch.isfinite(x).all():
                    raise ValueError("Malformed SONIC plan")
            for token in (plan.tokens, plan.keyframe_token):
                scaled = token * 16
                if not torch.equal(scaled, scaled.round()) or (scaled < -16).any() or (scaled > 15).any():
                    raise ValueError("Off-lattice SONIC wire code")
            if ((plan.done < 0) | (plan.done > 1) | (plan.progress < 0) | (plan.progress > 1)).any():
                raise ValueError("Invalid completion probabilities")
            if request.delay:
                start = self._offset(request.anchor_ns)
                # Keep the exact prior digit/context bytes on the committed prefix.
                plan.tokens[:, : request.delay] = request.prefix[:, : request.delay]
                plan.commands[:, : request.delay] = self.plan.commands[:, start : start + request.delay]
            self.anchor, self.plan, self.pending = request.anchor_ns, plan, None
            decay = self.rtc.ema_decay
            prob, progress = plan.done[0, 1].item(), plan.progress[0, 1].item()
            self.done_ema = prob if self.done_ema is None else decay * self.done_ema + (1 - decay) * prob
            self.progress_ema = (
                progress if self.progress_ema is None else decay * self.progress_ema + (1 - decay) * progress
            )
            confirmed = self.done_ema > self.rtc.done_threshold and self.progress_ema > self.rtc.progress_threshold
            self.confirmed = self.confirmed + 1 if confirmed else 0
            if self.hold is None and self.confirmed >= self.rtc.confirmations:
                self.status = ExecutionState.COMPLETED
                self.hold = plan.keyframe_token.clone(), plan.keyframe_command.clone()
                self.hold_since = switch

    def take(self, ns):
        with self.lock:
            if self.last_tick is not None and ns != self.last_tick + self.grid.dt_ns:
                raise ValueError("S0 tick reversed or skipped")
            if self.plan is None:
                raise RuntimeError("No committed S0 plan")
            if self.hold is not None and ns >= self.hold_since:
                self.last_tick = ns
                return self.hold
            i = self._offset(ns)
            self.last_tick = ns
            return self.plan.tokens[:, i], self.plan.commands[:, i]
