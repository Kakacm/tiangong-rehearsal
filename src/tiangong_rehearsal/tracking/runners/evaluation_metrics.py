"""Physical tracking metrics on the per-encoder evaluation lanes, through the first fall."""

from collections import defaultdict

import numpy as np
import torch

from .hand_metrics import visibility_metrics
from ..config.terms import TerminationCfg
from ..mdp.rewards import reference_double_support, sagittal_difference
from ..tasks.rewards import (
    aligned_body_positions,
    fall_margins,
    wrist_angle_sq,
    wrist_camera,
)
from ..tasks.state import DT, rot, split


def _p95(values):
    return float(np.nanpercentile(values, 95)) if np.isfinite(values).any() else None


def clip_balanced_p95(values):
    """Empirical 95th percentile with equal total mass per observable episode (time, episode, ...)."""
    samples = np.moveaxis(values, 1, 0).reshape(values.shape[1], -1)
    valid = np.isfinite(samples)
    counts = valid.sum(1)
    used = int((counts > 0).sum())
    if not used:
        return None, 0
    observations = samples[valid]
    weights = np.broadcast_to(1.0 / np.maximum(counts[:, None], 1), samples.shape)[valid]
    order = np.argsort(observations, kind="stable")
    cumulative = np.cumsum(weights[order])
    index = np.searchsorted(cumulative, 0.95 * cumulative[-1])
    return float(observations[order[index]]), used


def support_summary(impulses, eligible, nominal):
    """A step is supported above 20% body weight. Shares use both floor impulses."""
    total = impulses.sum(-1)
    loaded = eligible & (total >= 0.20 * nominal) & (total > 0)
    left = impulses[..., 0][loaded] / total[loaded]
    return {
        "reference_stance_steps": int(eligible.sum()),
        "loaded_steps": int(loaded.sum()),
        "low_total_load_fraction": float(1 - loaded.sum() / eligible.sum()) if eligible.any() else None,
        "mean_left_share": float(left.mean()) if left.size else None,
        "mean_right_share": float((1 - left).mean()) if left.size else None,
        "weak_foot_below_10pct_fraction": float((np.minimum(left, 1 - left) < 0.10).mean()) if left.size else None,
    }


def sagittal_summary(degrees, eligible):
    samples = degrees[eligible]
    return {
        name: {
            "mean_signed_deg": float(column.mean()) if column.size else None,
            "p95_abs_deg": float(np.percentile(np.abs(column), 95)) if column.size else None,
        }
        for name, column in zip(("hip_pitch", "knee_pitch", "ankle_pitch"), samples.T)
    }


class EvaluationMetrics:
    def __init__(self, bank, initial_xy, quality=False, encoders=("robot", "human"), terminations=None):
        self.terminations = terminations if terminations is not None else TerminationCfg()
        self.bank = bank
        self.initial_xy = initial_xy
        self.clips = len(bank.starts)
        self.lanes = len(encoders) * self.clips
        self.branches = {
            name: slice(i * self.clips, (i + 1) * self.clips) for i, name in enumerate(encoders)
        }
        self.samples = defaultdict(list)
        self.hands = defaultdict(list)
        self.terms = defaultdict(list)
        self.term_names = ()
        self.quality = quality

    def record_terms(self, terms, state, frame, alive):
        self.term_names = tuple(terms)
        root, rotation, *_ = split(state)
        ref = self.bank.arr
        height, tilt = fall_margins(root, rotation, ref["root_p"][frame], ref["root_R"][frame])
        for name, value in dict(
            terms, height_stop=height > self.terminations.height_limit, tilt_stop=tilt > self.terminations.tilt_limit, alive=alive
        ).items():
            self.terms[name].append(value[: self.lanes].clone())

    def observe(self, state, geometry, frame, decoded_hand, alive, contact, *, foot_impulse=None, floor=None, nominal=None):
        ref = self.bank.arr
        joints = split(state).joint_pos
        visible = ref["human"][frame, -2:].bool() & alive[:, None]
        series = self.samples
        if self.quality:
            root = split(state)
            yaw = rot.yaw_mat(root.rotation @ ref["root_R"][frame].mT)
            target = aligned_body_positions(root.position, ref["root_p"][frame], yaw, ref["bp"][frame])
            body_mm = (geometry["bp"] - target).norm(dim=-1) * 1000
            series["body_mm"].append(body_mm.masked_fill(~alive[..., None], float("nan")))
        if foot_impulse is not None:
            self.nominal_support_ns = nominal
            series["foot_impulse"].append(foot_impulse.clone())
            series["reference_stance"].append(reference_double_support(ref, frame, floor))
            leg_error = sagittal_difference(joints) - sagittal_difference(ref["q"][frame])
            series["leg_asymmetry_deg"].append(torch.rad2deg(leg_error))
        series["alive"].append(alive.clone())
        series["impulse"].append(contact.amax(-1))
        series["drift"].append(torch.linalg.vector_norm(state[:, :2] - self.initial_xy, dim=-1) * 1000)
        for key in ("tips", "wrist"):
            if key in geometry:
                error = torch.linalg.vector_norm(geometry[key] - ref[key][frame], dim=-1) * 1000
                series[key].append(error.masked_fill(~visible[..., None], float("nan")))
        optical_axis, target_axis = geometry["cr"][..., 2], ref["cr"][frame][..., 2]
        sine = torch.linalg.vector_norm(torch.linalg.cross(optical_axis, target_axis), dim=-1)
        angle = torch.rad2deg(torch.atan2(sine, (optical_axis * target_axis).sum(-1)))
        series["axis"].append(angle.masked_fill(~alive, float("nan")))
        mse = (joints - ref["q"][frame]).square().mean(-1)
        series["joint_mse"].append(mse.masked_fill(~alive, float("nan")))
        if decoded_hand is not None:
            wrist, rotation = wrist_camera(*(geometry[key] for key in ("bp", "br", "c", "cr")))
            target, target_rotation = wrist_camera(*(ref[key][frame] for key in ("bp", "br", "c", "cr")))
            wrist_error = torch.stack(
                (
                    1000 * (wrist - target).norm(dim=-1),
                    torch.rad2deg(wrist_angle_sq(rotation, target_rotation).sqrt()),
                ),
                -1,
            )
            series["wrist_pose"].append(wrist_error)
            hands = {
                "decoded": decoded_hand,
                "measured": joints[:, 31:],
                "target": ref["q"][frame, 31:],
                "visible": ref["human"][frame - 1, -2:],
                "next_visible": ref["human"][frame, -2:],
                "alive": alive,
            }
            for key, tensor in hands.items():
                self.hands[key].append(tensor[: 2 * self.clips].reshape(2, self.clips, -1).clone())

    def _episode(self, lane, data, returns, duration, finished):
        valid = data["alive"][:, lane]
        force = data["impulse"][:, lane]
        touching = valid & (force > 0)
        tips = data["tips"][:, lane]
        span = self.bank.manifest[lane % self.clips]
        row = {
            "clip": span["source"],
            "vendor": span["vendor"],
            "return_sum": float(returns[lane]),
            "steps": int(duration[lane]),
            "finished": bool(finished[lane]),
            "tip_p95_mm": _p95(tips[valid]),
            "contact_tip_p95_mm": _p95(tips[touching]),
            "free_tip_p95_mm": _p95(tips[valid & ~touching]),
            "contact_steps": int(touching.sum()),
            "contact_peak_ns": float(force[valid].max()),
            "xy_drift_p95_mm": float(np.percentile(data["drift"][valid, lane], 95)),
            "axis_p95_deg": float(np.nanpercentile(data["axis"][:, lane], 95)),
            "joint_rmse_rad": float(np.nanmean(data["joint_mse"][:, lane]) ** 0.5),
        }
        if "foot_impulse" in data:
            row["foot_support"] = support_summary(data["foot_impulse"][:, lane],
                valid & data["reference_stance"][:, lane], self.nominal_support_ns)
            row["leg_asymmetry"] = sagittal_summary(data["leg_asymmetry_deg"][:, lane],
                                                   valid & data["reference_stance"][:, lane])
        if "wrist" in data:
            for key, points in (("camera", tips), ("wrist", data["wrist"][:, lane])):
                row[f"{key}_tip_p95_mm"] = dict(
                    zip(
                        ("L_thumb", "L_index", "R_thumb", "R_index"),
                        map(_p95, points.reshape(len(valid), 4).T),
                    )
                )
        if "wrist_pose" in data:
            position, angle = np.percentile(data["wrist_pose"][valid, lane], 95, axis=0).T
            row.update(wrist_position_p95_mm=position.tolist(), wrist_orientation_p95_deg=angle.tolist())
        return row

    def _hand_summary(self, horizon):
        # Stack to (branch, time × clip, feature) before applying the visibility strata.
        hands = {
            key: torch.stack(steps).transpose(0, 1).reshape(2, -1, steps[0].shape[-1]).cpu().numpy()
            for key, steps in self.hands.items()
        }
        masks = (
            hands["visible"][0].astype(bool),
            hands["next_visible"][0].astype(bool),
            np.tile(np.arange(self.clips), horizon),
            hands["alive"][..., 0].astype(bool),
        )
        return {
            name: visibility_metrics(hands[key][0], hands[key][1], hands["target"][0], *masks)
            for key, name in (("decoded", "decoded_vs_reference"), ("measured", "measured_vs_reference"))
        }

    def summarize(self, returns, duration, finished, trace):
        data = {name: torch.stack(steps).cpu().numpy() for name, steps in self.samples.items()}
        horizon = len(data["alive"])
        result = {}
        for branch, lanes in self.branches.items():
            episodes = [
                self._episode(i, data, returns, duration, finished) for i in range(lanes.start, lanes.stop)
            ]
            result[branch] = {
                "episodes": episodes,
                "mean_return": float(returns[lanes].mean()),
                "duration_ratio": float(duration[lanes].mean() / horizon),
                "mean_survival_s": float(duration[lanes].mean() * DT),
                "completed": int(finished[lanes].sum()),
            }
            if "foot_impulse" in data:
                eligible = data["alive"][:, lanes] & data["reference_stance"][:, lanes]
                result[branch]["foot_support"] = support_summary(
                    data["foot_impulse"][:, lanes], eligible, self.nominal_support_ns)
                result[branch]["leg_asymmetry"] = sagittal_summary(data["leg_asymmetry_deg"][:, lanes], eligible)
            if self.quality:
                active = data["alive"][:, lanes]
                drift = np.where(active, data["drift"][:, lanes], np.nan)
                quality = {}
                counts = {}
                for name, values in (
                    ("tip_mm", data["tips"][:, lanes]),
                    ("axis_deg", data["axis"][:, lanes]),
                    ("body_mm", data["body_mm"][:, lanes]),
                    ("drift_mm", drift),
                ):
                    quality[name], counts[name] = clip_balanced_p95(values)
                quality["duration_ratio"] = result[branch]["duration_ratio"]
                quality["mean_return"] = result[branch]["mean_return"]
                result[branch]["quality"] = quality
                result[branch]["observed_clips"] = counts
        if self.hands:
            result["hand_angles"] = self._hand_summary(horizon)
        if not trace:
            return result
        traces = {name: torch.stack(steps).cpu().numpy() for name, steps in self.terms.items()}
        for branch, lanes in self.branches.items():
            result[branch]["mean_return_by_term"] = {
                key: float(
                    np.where(traces["alive"][:, lanes], traces[key][:, lanes], 0.0)
                    .sum(0, dtype=np.float64)
                    .mean()
                )
                for key in self.term_names
            }
        traces.update(tip_mm=data["tips"][:, : self.lanes], axis_deg=data["axis"][:, : self.lanes])
        if self.hands:
            for key, name in (
                ("decoded", "decoded_hand_rad"),
                ("measured", "measured_hand_rad"),
                ("target", "reference_hand_rad"),
            ):
                traces[name] = torch.stack(self.hands[key]).cpu().numpy()
        return result, traces
