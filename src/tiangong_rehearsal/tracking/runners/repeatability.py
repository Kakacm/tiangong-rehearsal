"""Freeze a balanced evaluation panel and measure variation between complete Newton replays."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t

from ..asset import sha
from ..reference import OUT, atomic_json
from ..tasks.reference_bank import panel_spans, pick_records

# Planning resolutions on the fixed panel, in mm, degrees and fraction of planned duration.
RESOLUTION = {"tip_mm": 2.0, "axis_deg": 0.5, "body_mm": 2.0, "duration_ratio": 0.01}


def freeze_panel(index_file, output, per_vendor, horizon, seed):
    index = json.loads(index_file.read_bytes())
    selected = pick_records(index, "eval", per_vendor, seed, horizon + 1)
    rows = [
        {key: record[key] for key in ("archive", "sha256", "split", "source", "vendor")} | span
        for record, span in selected
    ]
    panel = dict(
        index_sha256=sha(index_file), horizon=horizon, per_vendor=per_vendor, seed=seed, heldout=rows
    )
    panel_spans(panel, index, panel["index_sha256"], horizon)
    if output.exists() and json.loads(output.read_bytes()) != panel:
        raise FileExistsError(f"Use a new filename for a different evaluation panel: {output}")
    atomic_json(output, panel)


def precision_repeats(sd, half_width):
    """Planning estimate from the pilot SD and a two-sided 95% t interval."""
    low, high = 2, max(2, math.ceil((12.707 * sd / half_width) ** 2))
    while low < high:
        n = (low + high) // 2
        if t.ppf(0.975, n - 1) * sd / math.sqrt(n) <= half_width:
            high = n
        else:
            low = n + 1
    return low


def absolute_gate_intervals(statistics):
    """Classify the three absolute gates per branch. PD and continuous reference gates are separate."""
    checks = {}
    for branch, metrics in statistics.items():
        branch_checks = {}
        for name, limit, lower_is_better in (
            ("tip_mm", 20.0, True),
            ("axis_deg", 5.0, True),
            ("duration_ratio", 0.95, False),
        ):
            interval = metrics[name]["ci95"]
            status = "inconclusive"
            if interval is not None:
                low, high = interval
                passes = high <= limit if lower_is_better else low >= limit
                outside = low > limit if lower_is_better else high < limit
                if passes:
                    status = "pass"
                elif outside:
                    status = "outside"
            branch_checks[name] = dict(
                limit=limit, direction="max" if lower_is_better else "min", status=status
            )
        checks[branch] = branch_checks
    return checks


def repeat_statistics(trials):
    """The sampling unit is one full replay of the fixed panel, including every encoder branch."""
    if not trials:
        raise ValueError("At least one complete replay is required")
    result = {}
    for branch, summary in trials[0].items():
        if not isinstance(summary, dict) or "quality" not in summary:
            continue
        rows = [trial[branch]["quality"] for trial in trials]
        metrics = {}
        for key in rows[0]:
            values = [row[key] for row in rows]
            if any(v is None or not math.isfinite(v) for v in values):
                metrics[key] = {"n": len(values), "mean": None, "sd": None, "ci95": None}
                continue
            mean = float(np.mean(values))
            sd = float(np.std(values, ddof=1)) if len(values) > 1 else None
            metric = {"n": len(values), "mean": mean, "sd": sd, "ci95": None}
            if sd is not None:
                half = float(t.ppf(0.975, len(values) - 1) * sd / math.sqrt(len(values)))
                metric["ci95"] = [mean - half, mean + half]
                if key in RESOLUTION:
                    metric["target_half_width"] = RESOLUTION[key]
                    metric["estimated_repeats"] = precision_repeats(sd, RESOLUTION[key])
            metrics[key] = metric
        result[branch] = metrics
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Freeze a source-disjoint evaluation panel")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--index", type=Path, default=OUT / "index.json")
    parser.add_argument("--per-vendor", type=int, default=6)
    parser.add_argument("--horizon", type=int, default=125)
    parser.add_argument("--seed", type=int, default=1628)
    args = parser.parse_args()
    freeze_panel(args.index, args.out, args.per_vendor, args.horizon, args.seed)
