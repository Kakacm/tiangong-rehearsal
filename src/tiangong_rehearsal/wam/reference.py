"""Human-1M reference inputs shared by offline encoders and the DEX command scheduler."""
from dataclasses import dataclass, replace
from functools import lru_cache
import json

import numpy as np

from .. import paths


GROUP_FRAMES = 8
DEX_BODY_CONFIG = paths.DEX_BODY / "dex_identified.json"


@lru_cache(maxsize=1)
def control_joints():
    body = json.loads(DEX_BODY_CONFIG.read_text())["joint_order"]
    fingers = ("thumb_metacarpal", "thumb_proximal", "index_proximal", "middle_proximal",
               "ring_proximal", "pinky_proximal")
    hands = [f"{side}_{finger}_joint" for side in ("left", "right") for finger in fingers]
    return tuple(body + ["head_yaw_joint", "head_pitch_joint"] + hands)


def group_ends(horizon):
    if not 40 <= horizon <= 50:
        raise ValueError("expected 40–50 future source frames")
    return np.r_[np.arange(0, horizon, GROUP_FRAMES), horizon]


@dataclass(frozen=True)
class ReferenceWindow:
    segment: tuple
    timestamp_ns: np.ndarray
    robot: dict
    human: dict
    targets: dict
    terminal: bool

    def encode(self, modality, encoder):
        """One reference-only call sees the anchor and all H future frames and returns G ordered groups."""
        features = {"human": self.human, "robot": self.robot}[modality]
        tokens = encoder(features)
        return TokenPlan.from_tokens(self.segment, self.timestamp_ns, tokens, terminal=self.terminal)


def reference_window(segment, anchor, horizon=48):
    """Read one validated retarget segment. The anchor is a segment-local row offset."""
    group_ends(horizon)
    stop = anchor + horizon + 1
    ok = segment["robot_action_ok"]
    if anchor < 0 or stop > len(ok) or not ok[anchor:stop].all():
        raise ValueError("anchor and all future rows must share one admitted run")
    sl = slice(anchor, stop)
    clock = segment["timestamp_ns"]
    times = clock[sl]
    if np.any(np.diff(times) <= 0):
        raise ValueError("reference timestamps must increase")
    joints = segment["joint_names"].tolist()
    pose = segment["qpos"][sl]
    if joints[0] != "floating_base" or len(set(joints)) != len(joints) or pose.shape[1] != len(joints) + 6:
        raise ValueError("expected the v01 free root followed by named hinge joints")
    # The free root occupies seven qpos slots and one joint name.
    columns = [joints.index(name) + 6 for name in control_joints()]
    q_ref = pose[:, columns]
    observed = segment["hands_valid"] & segment["hands_fit_valid"]
    visible = observed[sl]
    points = segment["hands_human_camera"]
    camera = segment["human_camera_world"]
    bad = np.flatnonzero(~ok[:anchor])
    run_start = int(bad[-1] + 1) if len(bad) else 0
    # A window may start inside a gap. Carry only earlier human observations from this run.
    last_seen = np.zeros((2, 21, 3), dtype=points.dtype)
    last_camera = np.tile(np.eye(4, dtype=camera.dtype), (2, 1, 1))
    last_age_s = np.full(2, -1.)
    for side in range(2):
        rows = np.flatnonzero(observed[run_start:anchor+1, side])
        if len(rows):
            row = run_start + rows[-1]
            last_seen[side] = points[row, side]
            last_camera[side] = camera[row]
            last_age_s[side] = (clock[anchor] - clock[row]) * 1e-9
    time_s = (times - times[0]) * 1e-9
    robot = dict(time_s=time_s, root_xyz_wxyz=pose[:, :7], joint_rad=q_ref)
    human = dict(time_s=time_s, points=np.where(visible[:, :, None, None], points[sl], 0.),
                 visible=visible, camera_world=camera[sl], last_points=last_seen,
                 last_camera_world=last_camera, last_age_s=last_age_s)
    seen_before = np.logical_or.accumulate(visible, axis=0) | (last_age_s >= 0)
    seen_after = np.logical_or.accumulate(visible[::-1], axis=0)[::-1]
    bracketed = (seen_before & seen_after)[1:].all(axis=1)
    targets = dict(joint_rad=q_ref[1:], tips_camera=segment["tips_robot_camera"][sl][1:],
                   camera_world=segment["robot_camera_world"][sl][1:], human_visible=visible[1:],
                   paired_alignment_ok=np.logical_and.reduceat(bracketed, group_ends(horizon)[:-1]))
    meta = segment["metadata"]
    key = (meta["shard"], meta["episode_id"], int(segment["frame_index"][run_start]))
    terminal = stop == len(ok) or not ok[stop]
    return ReferenceWindow(key, times, robot, human, targets, bool(terminal))


@dataclass(frozen=True)
class Preview:
    current: object
    following: object
    phase: float
    current_frames: int
    following_frames: int
    lookahead_s: float


@dataclass(frozen=True)
class TokenPlan:
    segment: tuple
    edges_ns: np.ndarray
    lengths: tuple
    tokens: tuple
    terminal: bool

    @classmethod
    def from_tokens(cls, segment, timestamp_ns, tokens, *, terminal=False):
        clock = np.asarray(timestamp_ns)
        if clock.ndim != 1 or clock.dtype.kind != "i" or np.any(np.diff(clock) <= 0):
            raise ValueError("use increasing signed integer capture timestamps in ns")
        ends = group_ends(len(clock) - 1)
        tokens = tuple(tokens)
        if len(tokens) != len(ends)-1 or any(t.shape != tokens[0].shape for t in tokens):
            raise ValueError("expected one token group of the same shape per source-frame block")
        return cls(segment, clock[ends], tuple(np.diff(ends).tolist()), tokens, terminal)

    def at(self, timestamp_ns):
        """Select a pair without detaching tensor tokens from their encoder gradients."""
        if not self.edges_ns[0] <= timestamp_ns < self.edges_ns[-1]:
            raise IndexError("control timestamp outside the plan")
        i = int(self.edges_ns.searchsorted(timestamp_ns, side="right") - 1)
        has_next = i + 1 < len(self.tokens)
        next_length = self.lengths[i+1] if has_next else 0
        if next_length < GROUP_FRAMES and not self.terminal:
            raise LookupError("refresh the running plan before its preview runs short")
        start, end = self.edges_ns[i:i+2]
        phase = float((timestamp_ns-start) / (end-start))
        horizon_end = self.edges_ns[i+2] if has_next else end
        following = self.tokens[i+1] if has_next else self.tokens[i]*0
        return Preview(self.tokens[i], following, phase, self.lengths[i], next_length,
                       float((horizon_end-timestamp_ns)*1e-9))

    def replan(self, proposed):
        """At a group boundary the earlier preview becomes current, even if WAM revised it."""
        i = int(self.edges_ns.searchsorted(proposed.edges_ns[0]))
        if (self.segment != proposed.segment or not 0 < i < len(self.tokens)
                or not np.array_equal(self.edges_ns[i:i+2], proposed.edges_ns[:2])
                or self.lengths[i] != proposed.lengths[0]
                or self.tokens[i].shape != proposed.tokens[0].shape
                or (self.terminal and proposed.edges_ns[-1] > self.edges_ns[-1])):
            raise ValueError("replacement must start at a matching group in the same admitted run")
        return replace(proposed, tokens=(self.tokens[i], *proposed.tokens[1:]))


class LiveHandReference:
    """Causal arm/hand command source used only when no future reference is available."""

    def __init__(self, start_rad, rate_rad_s):
        self.rate = np.array(rate_rad_s, dtype=float, copy=True)
        if self.rate.shape != (2, 13) or not np.isfinite(self.rate).all() or np.any(self.rate <= 0):
            raise ValueError("expected positive rates for 7 arm and 6 hand joints per side")
        self.reset(start_rad)

    def reset(self, start_rad):
        q = np.array(start_rad, dtype=float, copy=True)
        if q.shape != self.rate.shape or not np.isfinite(q).all():
            raise ValueError("expected a finite starting reference for each side")
        self.reference = q

    def step(self, requested_rad, visible, dt_s):
        q = np.asarray(requested_rad, dtype=float)
        mask = np.asarray(visible)
        if (q.shape != self.rate.shape or mask.shape != (2,) or mask.dtype.kind != "b"
                or not np.isfinite(dt_s) or dt_s <= 0 or not np.isfinite(q[mask]).all()):
            raise ValueError("invalid visible reference or control interval")
        limit = self.rate[mask] * dt_s
        self.reference[mask] += np.clip(q[mask] - self.reference[mask], -limit, limit)
        return self.reference.copy()
