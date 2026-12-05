"""Replay a saved policy and its initial weights on the exact held-out clips in its setup."""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .asset import sha
from .env import TrackingEnv, physics_config
from .reference import OUT, atomic_json
from .runners.repeatability import absolute_gate_intervals, repeat_statistics
from .tasks.reference_bank import panel_spans
from .runners.evaluation import evaluate
from .tasks.domain_randomization import DomainRandomization
from .models.sonic import policy_from_config
from .tasks.reference_bank import ReferenceMotionBank
from .tasks.rewards import reward_options
from .tasks.tiangong import TiangongTrackingTask


def common_support(traces, lanes, encoders=("robot", "human")):
    data = {
        phase: {k: np.stack([t[k] for t in repeats]) for k in repeats[0]} for phase, repeats in traces.items()
    }
    both = data["before"]["alive"] & data["after"]["alive"]
    result = {}
    for i, branch in enumerate(encoders):
        sl = slice(i * lanes, (i + 1) * lanes)
        mask = both[:, :, sl]
        result[branch] = {"mean_common_s": float(mask.sum(1).mean() * 0.02)}
        for phase, fields in data.items():

            def per_episode_p95(values):
                result = []
                for i in range(lanes):
                    samples = values[:, :, i][mask[:, :, i]]
                    result.append(np.nanpercentile(samples, 95) if np.isfinite(samples).any() else np.nan)
                return float(np.nanmedian(result))

            exclude = {
                "height_stop",
                "tilt_stop",
                "alive",
                "tip_mm",
                "axis_deg",
                "decoded_hand_rad",
                "measured_hand_rad",
                "reference_hand_rad",
            }
            terms = {
                k: float((v[:, :, sl] * mask).sum(1).mean()) for k, v in fields.items() if k not in exclude
            }
            alive = fields["alive"][:, :, sl]
            height, tilt = fields["height_stop"][:, :, sl] & alive, fields["tilt_stop"][:, :, sl] & alive
            result[branch][phase] = dict(
                terms=terms,
                return_on_common_frames=sum(terms.values()),
                median_episode_tip_p95_mm=per_episode_p95(fields["tip_mm"][:, :, sl]),
                median_episode_axis_p95_deg=per_episode_p95(fields["axis_deg"][:, :, sl]),
                height_only=int((height & ~tilt).sum()),
                tilt_only=int((tilt & ~height).sum()),
                both_stop=int((height & tilt).sum()),
            )
    return result


def replay(
    directory,
    output,
    horizon,
    repeats,
    trace=False,
    checkpoint_name="final.pt",
    after_only=False,
    envs=None,
    panel=None,
    quality=False,
    expected_sha256=None,
    independent=False,
    long=False,
):
    setup = json.loads((directory / "setup.json").read_bytes())
    if long and (panel or independent or not setup.get("long_heldout")):
        raise ValueError("Long replays use the run's own long-horizon clips, without a panel")
    checkpoint_path = directory / checkpoint_name
    digest = sha(checkpoint_path)
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("Policy checkpoint fingerprint mismatch")
    initial = directory / "initial.pt"
    if initial.exists():
        if sha(initial) != setup["init_sha256"]:
            raise ValueError("Initial checkpoint fingerprint mismatch")
    elif not (after_only and expected_sha256):
        raise ValueError("Missing initial.pt; after-only replay requires the archived checkpoint fingerprint")
    if min(horizon, repeats) < 1:
        raise ValueError("Replay horizon and repeats must be positive")
    quality = quality or panel is not None
    cfg = setup["config"]
    index_path = OUT / "index.json"
    held = setup["long_heldout"] if long else setup["heldout"]
    if panel:
        saved_panel = setup.get("eval_panel_sha256")
        if saved_panel and sha(panel) != saved_panel:
            raise ValueError("Evaluation panel changed since training setup")
        index_digest = sha(index_path)
        if index_digest != setup["index_sha256"]:
            raise ValueError("Policy run and evaluation panel use different reference indices")
        spans = panel_spans(
            json.loads(panel.read_bytes()), json.loads(index_path.read_bytes()), index_digest, horizon
        )
    else:
        spans = [(r, {k: r[k] for k in ("start", "stop", "first_ns", "samples", "windows")}) for r in held]
    metadata = dict(
        horizon=horizon,
        repeats=repeats,
        final_sha256=digest,
        initial_verified=initial.exists(),
        initial_sha256=setup["init_sha256"] if initial.exists() else None,
        index_sha256=setup["index_sha256"],
        panel_sha256=sha(panel) if panel else None,
        sources=[r["source"] for r, _ in spans],
        simulation_envs=envs or cfg["envs"],
        seed=cfg["seed"],
        delay_seed=cfg["data_seed"] + 2,
        independent_processes=independent,
        torch=str(torch.__version__),
    )
    if independent:
        if not after_only or trace or not quality:
            raise ValueError("Independent trials require --after-only --quality without --paired-trace")
        trials = []
        start = time.monotonic()
        with tempfile.TemporaryDirectory() as tmp:
            for number in range(repeats):
                trial_file = Path(tmp) / f"{number}.json"
                args = [
                    sys.executable,
                    "-m",
                    "tiangong_rehearsal.tracking.evaluate43",
                    "--run",
                    str(directory),
                    "--out",
                    str(trial_file),
                    "--checkpoint",
                    checkpoint_name,
                    "--expected-sha256",
                    digest,
                    "--horizon",
                    str(horizon),
                    "--envs",
                    str(metadata["simulation_envs"]),
                    "--repeats",
                    "1",
                    "--quality",
                    "--after-only",
                ]
                if panel:
                    args.extend(["--panel", str(panel)])
                subprocess.run(args, check=True)
                child = json.loads(trial_file.read_bytes())
                if any(
                    child[k] != metadata[k] for k in ("final_sha256", "panel_sha256", "sources", "delay_seed")
                ):
                    raise ValueError("Inputs changed between repeats")
                metadata["gpu"] = child["gpu"]
                trials.append(child["after"][0])
                print(f"Completed independent replay {number + 1}/{repeats}", flush=True)
        statistics = repeat_statistics(trials)
        atomic_json(
            output,
            dict(
                metadata,
                after=trials,
                statistics=statistics,
                absolute_gates=absolute_gate_intervals(statistics),
                wall_s=time.monotonic() - start,
            ),
        )
        return

    from isaaclab.app import launch_simulation

    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = "cuda:0"
    metadata["gpu"] = torch.cuda.get_device_name(device)
    sim = physics_config(device)
    with launch_simulation(sim, {"device": device}):
        env = TrackingEnv(sim, metadata["simulation_envs"], seed=cfg["seed"])
        if env.meta["xml_sha256"] != setup["asset"]:
            raise ValueError("Physical asset fingerprint mismatch")
        task = TiangongTrackingTask(env, cfg.get("action_mode", "legacy"), **reward_options(cfg))
        bank = ReferenceMotionBank(spans, task.fk, device, task.action_mode, task.reward_max)
        DomainRandomization(env, 2 * len(spans), cfg["seed"] + 13)
        policy = policy_from_config(cfg).to(device)
        results, traces = {}, {}
        phases = (
            [("after", checkpoint_name)]
            if after_only
            else [("before", "initial.pt"), ("after", checkpoint_name)]
        )
        for phase, filename in phases:
            checkpoint = torch.load(directory / filename, map_location=device, weights_only=True)
            policy.load_state_dict(checkpoint if phase == "before" else checkpoint["policy"])
            trials = [
                evaluate(task, bank, policy, metadata["delay_seed"], horizon, trace=trace, quality=quality)
                for _ in range(repeats)
            ]
            if trace:
                results[phase], traces[phase] = zip(*trials)
            else:
                results[phase] = trials
        if trace and not after_only:
            results["common_support"] = common_support(traces, len(spans), policy.encoders)
        if sha(checkpoint_path) != digest:
            raise ValueError("Policy checkpoint changed during replay")
        atomic_json(output, dict(metadata, **results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=25)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--checkpoint", default="final.pt")
    parser.add_argument("--after-only", action="store_true")
    parser.add_argument("--envs", type=int)
    parser.add_argument("--paired-trace", action="store_true")
    parser.add_argument("--quality", action="store_true", help="Report clip-balanced timing metrics")
    parser.add_argument(
        "--panel", type=Path, help="Verified fixed eval split, superseding the run's embedded clip list"
    )
    parser.add_argument(
        "--independent-repeats", action="store_true", help="Start a fresh Newton process each repeat"
    )
    parser.add_argument(
        "--expected-sha256", help="Archived policy checkpoint digest; required for detached weights"
    )
    parser.add_argument("--long", action="store_true", help="Replay the run's long-horizon drift clips")
    args = parser.parse_args()
    replay(
        args.run,
        args.out,
        args.horizon,
        args.repeats,
        args.paired_trace,
        args.checkpoint,
        args.after_only,
        args.envs,
        args.panel,
        args.quality,
        args.expected_sha256,
        args.independent_repeats,
        args.long,
    )
