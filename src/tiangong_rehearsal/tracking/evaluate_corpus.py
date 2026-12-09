"""Closed-loop tracking over every evaluable span of the reference index, each from its own first frame.

A span runs until its reference ends or the robot physically falls. Pelvis drift is measured, never
used to stop a run, so runs trained with drift termination stay comparable with earlier ones.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from .asset import sha
from .reference import OUT, atomic_json
from .config.load import load_run_config, run_config_dict
from .head_hand import measurement
from .runners.config import overrides
from .tasks.reference_bank import select_reference_spans

METRICS = (
    "drift_mm",
    "body_world_mm",
    "body_local_mm",
    "joint_rms_deg",
    "axis_deg",
    "wrist_camera_mm",
    "planar_speed_mps",
    "left_tip_camera_mm",
    "right_tip_camera_mm",
    "left_arm_rms_deg",
    "right_arm_rms_deg",
    "left_leg_rms_deg",
    "right_leg_rms_deg",
    "clearance_mm",
    *measurement.METRICS,
)
SIDES = {"left_arm": slice(15, 22), "right_arm": slice(22, 29), "left_leg": slice(0, 6), "right_leg": slice(6, 12)}
ROLES = ("heldout", "long_heldout", "train", "eval_split", "unused")
ELAPSED_S = (5, 10, 30, 60, 120, 300)
NEAR_START_MM = 50
DRIFT_LIMIT_MM = 500
CONTROL_HZ = 50


def evaluation_return(report):
    return float(np.mean([trial["robot"]["mean_return"] for trial in report["after"]]))


def select_checkpoint(run, name=None):
    """The best periodic evaluation whose exact weights are still on disk, unless a file is named."""
    reports = sorted(
        (
            dict(iteration=int(path.stem[5:]), mean_return=evaluation_return(report), sha256=report["final_sha256"])
            for path in run.glob("eval-[0-9]*.json")
            for report in [json.loads(path.read_bytes())]
        ),
        key=lambda row: (-row["mean_return"], row["iteration"]),
    )
    best = reports[0] if reports else None
    if name:
        path = run / name
        digest = sha(path)
        match = next((row for row in reports if row["sha256"] == digest), None)
        return path, dict(selection="explicit", evaluation=match, best_evaluation=best)
    files = {sha(path): path for path in sorted(run.glob("*.pt")) if path.name != "initial.pt"}
    for row in reports:
        if row["sha256"] in files:
            return files[row["sha256"]], dict(selection="best_available", evaluation=row, best_evaluation=best)
    raise ValueError("No saved checkpoint matches a periodic evaluation; pass --checkpoint")


def run_config(setup, codec_splits=None, eval_panel=None):
    """The run's configuration with current defaults for fields added after it was trained."""
    cfg = load_run_config(setup)
    if codec_splits is not None:
        cfg.data.codec_splits = codec_splits
    if eval_panel is not None:
        cfg.eval.eval_panel = eval_panel
    if cfg.eval.eval_panel and sha(cfg.eval.eval_panel) != setup.get("eval_panel_sha256"):
        raise ValueError("Evaluation panel differs from the one used in training")
    return cfg


def source_roles(index, config, digest):
    training, held, long_held = select_reference_spans(index, config.span_selection, digest)
    roles = {}
    for role, spans in (("heldout", held), ("long_heldout", long_held), ("train", training)):
        for record, _ in spans:
            roles.setdefault(record["source"], role)
    return roles


def plan_spans(index, roles, keep, sample, seed):
    """[record, span, role] for every span with at least one control transition, longest first."""
    rows = []
    for i, record in enumerate(index["records"]):
        role = roles.get(record["source"], "eval_split" if record["split"] == "eval" else "unused")
        if role in keep:
            rows.extend([i, j, role] for j, span in enumerate(record["spans"]) if span["windows"] >= 2)
    if sample and sample < len(rows):
        chosen = np.random.default_rng(seed).choice(len(rows), sample, replace=False)
        rows = [rows[i] for i in sorted(chosen)]
    windows = lambda row: index["records"][row[0]]["spans"][row[1]]["windows"]
    return sorted(rows, key=lambda row: (-windows(row), row[0], row[1]))


@torch.no_grad()
def rollout(task, bank, policy, delays, max_steps=None, on_step=None):
    """Return per-step metrics (T, spans, M), the scored-step mask (T, spans), falls and path lengths."""
    from .mdp.context import wrist_camera
    from .mdp.terminations import fall_margins
    from .tasks.state import history_step, split

    env, ref = task.env, bank.arr
    spans = len(bank.starts)
    lanes = torch.arange(env.count, device=env.device)
    clip = lanes % spans
    env.queue.delay.copy_(delays[clip])
    frame = bank.starts[clip].clone()
    last = bank.ends[clip]
    steps = last - frame if max_steps is None else (last - frame).clamp(max=max_steps)
    task.reset_pose(bank, frame, lanes)
    current = task.read()
    previous_action = torch.zeros(env.count, task.action_dim, device=env.device)
    history = task.proprio(current, previous_action)[:, None].expand(-1, 10, -1).clone()
    origin = current[:, :2].clone()
    previous_xy = origin.clone()
    alive = torch.ones(env.count, dtype=torch.bool, device=env.device)
    fell = torch.zeros_like(alive)
    path = torch.zeros(env.count, device=env.device)
    robot_branch = torch.zeros_like(alive)
    body = task.fk.body_indices
    values, masks, chunks = [], [], []
    for t in range(int(steps[:spans].max())):
        reference = bank.window(frame)
        action, hand, _ = policy.commands(reference, split(current).rotation, history, robot_branch)
        next_frame = torch.minimum(frame + 1, last)
        env.step(task.drive_command(action, 0.0, bank, next_frame, reference, hand))
        current = task.read()
        position, rotation, velocity, _, joints, _ = split(current)
        p, R = task.actual_fk()
        bp, br = p[:, body], R[:, body]
        camera, camera_rotation, tips = task.fk.observations(p, R)
        tip_mm = 1000 * (tips - ref["tips"][next_frame]).norm(dim=-1).mean(-1)
        joint_error = joints[:, :29] - ref["q"][next_frame][:, :29]
        side_rms = [torch.rad2deg(joint_error[:, axes].square().mean(-1).sqrt()) for axes in SIDES.values()]
        ref_bp, ref_br = ref["bp"][next_frame], ref["br"][next_frame]
        local = (bp - bp[:, :1]) @ br[:, 0]
        ref_local = (ref_bp - ref_bp[:, :1]) @ ref_br[:, 0]
        axis, ref_axis = camera_rotation[..., 2], ref["cr"][next_frame][..., 2]
        wrist = wrist_camera(bp, br, camera, camera_rotation)[0]
        ref_wrist = wrist_camera(ref_bp, ref_br, ref["c"][next_frame], ref["cr"][next_frame])[0]
        scored = alive & (t < steps)
        if on_step is not None:
            on_step(br[:, 7], ref_br[:, 7], camera_rotation, ref["cr"][next_frame], scored, spans)
        values.append(
            torch.stack(
                (
                    1000 * (position[:, :2] - origin).norm(dim=-1),
                    1000 * (bp - ref_bp).norm(dim=-1).mean(-1),
                    1000 * (local - ref_local).norm(dim=-1).mean(-1),
                    torch.rad2deg((joints[:, :29] - ref["q"][next_frame][:, :29]).square().mean(-1).sqrt()),
                    torch.rad2deg(
                        torch.atan2(torch.linalg.cross(axis, ref_axis).norm(dim=-1), (axis * ref_axis).sum(-1))
                    ),
                    1000 * (wrist - ref_wrist).norm(dim=-1).mean(-1),
                    velocity[:, :2].norm(dim=-1),
                    tip_mm[:, 0],
                    tip_mm[:, 1],
                    *side_rms,
                    1000 * task.proxy.distance(p, R),
                    *measurement.tracking_terms(joints, bp, br, camera, camera_rotation, tips, ref, next_frame),
                    *joints[:, 29:].unbind(-1), *ref["q"][next_frame, 29:].unbind(-1),
                ),
                -1,
            )[:spans]
        )
        masks.append(scored[:spans])
        path += torch.where(scored, (position[:, :2] - previous_xy).norm(dim=-1), 0.0)
        previous_xy = position[:, :2].clone()
        height, tilt = fall_margins(position, rotation, ref["root_p"][next_frame], ref["root_R"][next_frame])
        fall = scored & ((height > task.cfg.terminations.height_limit) | (tilt > task.cfg.terminations.tilt_limit))
        fell |= fall
        alive &= ~fall
        history = history_step(history, task.proprio(current, action))
        previous_action = action
        frame = next_frame
        if len(values) == 1024:
            chunks.append((torch.stack(values).cpu(), torch.stack(masks).cpu()))
            values, masks = [], []
    if values:
        chunks.append((torch.stack(values).cpu(), torch.stack(masks).cpu()))
    return (
        torch.cat([v for v, _ in chunks]).numpy(),
        torch.cat([m for _, m in chunks]).numpy(),
        fell[:spans].cpu().numpy(),
        path[:spans].cpu().numpy(),
        steps[:spans].cpu().numpy(),
    )


def span_rows(manifest, roles, values, scored, fell, path, planned):
    """One summary row and a once-per-second drift trace for each span of a rollout batch."""
    rows, traces = [], []
    drift = METRICS.index("drift_mm")
    for i, span in enumerate(manifest):
        valid = scored[:, i]
        series = values[valid, i]
        final_drift = float(series[-1, drift])
        row = dict(
            source=span["source"],
            vendor=span["vendor"],
            split=span["split"],
            role=roles[i],
            start=span["start"],
            planned_steps=int(planned[i]),
            steps=int(valid.sum()),
            fell=bool(fell[i]),
            final_drift_mm=final_drift,
            path_m=float(path[i]),
            straightness=final_drift / 1000 / float(path[i]) if path[i] > 1e-3 else 0.0,
            near_start_ratio=float((series[:, drift] < NEAR_START_MM).mean()),
            contact_ratio=float((series[:, METRICS.index("clearance_mm")] < 0).mean()),
        )
        for k, name in enumerate(METRICS):
            row[f"{name}_mean"] = float(series[:, k].mean())
            row[f"{name}_p95"] = float(np.percentile(series[:, k], 95))
        row["drift_mm_max"] = float(series[:, drift].max())
        rows.append(row)
        traces.append(series[CONTROL_HZ - 1 :: CONTROL_HZ, drift].astype(np.float32))
    return rows, traces


def worker(plan_path, shard, part, *, task_factory=None, on_step=None):
    from isaaclab.app import launch_simulation

    from .env import TrackingEnv, draw_delays, physics_config
    from ..sonic.supermimic import tracking_policy
    from .tasks.domain_randomization import DomainRandomization

    from .tasks.tiangong import TrackingTask

    plan = json.loads(plan_path.read_bytes())
    setup = json.loads((Path(plan["run"]) / "setup.json").read_bytes())
    cfg = load_run_config(plan["config"])
    index_path = OUT / "index.json"
    if sha(index_path) != setup["index_sha256"]:
        raise ValueError("Local reference index differs from the run's")
    records = json.loads(index_path.read_bytes())["records"]
    rows = plan["spans"][shard :: plan["shards"]]
    torch.manual_seed(cfg.algo.seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = "cuda:0"
    sim = physics_config(device)
    summaries, traces, frames, frame_roles, lag = [], [], [], [], []
    with launch_simulation(sim, {"device": device}):
        env = TrackingEnv(sim, plan["envs"], seed=cfg.algo.seed, servo=cfg.task.servo)
        if env.meta["xml_sha256"] != setup["asset"]:
            raise ValueError("Physical asset fingerprint mismatch")
        task = (task_factory or TrackingTask)(env, cfg.task)
        policy = tracking_policy(cfg).to(device)
        if cfg.algo.unified_config:
            task.paired_window_dir = policy.net.cfg.paired_window_dir
        DomainRandomization(env, env.count, cfg.algo.seed + 13)
        checkpoint = Path(plan["checkpoint"])
        if sha(checkpoint) != plan["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed after selection")
        policy.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["policy"])
        generator = torch.Generator(device=device).manual_seed(cfg.data.data_seed + 2 + shard)
        for begin in range(0, len(rows), plan["envs"]):
            batch = sorted(rows[begin : begin + plan["envs"]])
            selection = [(records[i], records[i]["spans"][j]) for i, j, _ in batch]
            bank = task.reference_bank(selection)
            delays = draw_delays(env.drives, len(selection), generator, device, env.servo)
            values, scored, fell, path, planned = rollout(task, bank, policy, delays, plan["max_steps"], **({"on_step": on_step} if on_step else {}))
            roles = [role for *_, role in batch]
            batch_rows, batch_traces = span_rows(bank.manifest, roles, values, scored, fell, path, planned)
            for lane, row in enumerate(batch_rows):
                signals = values[scored[:, lane], lane, len(METRICS):]
                moments = measurement.lag_moments(*np.split(signals, 2, axis=-1))
                for group, stats in measurement.lag_summary(moments).items():
                    row[group+"_lag_ms"] = stats["ms"] if stats else None
                lag.append(moments)
            summaries += batch_rows
            traces += batch_traces
            frames.append(values[scored][:, :len(METRICS)])
            role_ids = np.array([ROLES.index(role) for role in roles], dtype=np.int8)
            frame_roles.append(np.broadcast_to(role_ids, scored.shape)[scored])
            print(f"shard {shard}: {begin + len(batch)}/{len(rows)} spans", flush=True)
    np.savez(
        part,
        frames=np.concatenate(frames).astype(np.float32), lag=np.stack(lag),
        roles=np.concatenate(frame_roles),
        traces=np.concatenate(traces) if traces else np.zeros(0, np.float32),
        trace_lengths=np.array([len(t) for t in traces], dtype=np.int64),
        summaries=np.frombuffer(json.dumps(summaries).encode(), dtype=np.uint8),
    )


def describe(values):
    return {
        name: dict(
            mean=float(values[:, k].mean()),
            p50=float(np.percentile(values[:, k], 50)),
            p95=float(np.percentile(values[:, k], 95)),
        )
        for k, name in enumerate(METRICS)
    } if len(values) else None


def summarize(rows, frames, frame_roles, traces):
    drift = frames[:, METRICS.index("drift_mm")]
    groups = {"all": slice(None)} | {role: frame_roles == ROLES.index(role) for role in ROLES}
    summary = {}
    for name, mask in groups.items():
        members = [i for i, row in enumerate(rows) if name == "all" or row["role"] == name]
        if not members:
            continue
        elapsed = {}
        for seconds in ELAPSED_S:
            at = [traces[i][seconds - 1] for i in members if len(traces[i]) >= seconds]
            reached = [i for i in members if rows[i]["planned_steps"] >= seconds * CONTROL_HZ]
            elapsed[f"{seconds}s"] = dict(
                spans=len(reached),
                standing=len(at),
                drift_p50_mm=float(np.percentile(at, 50)) if at else None,
                drift_p95_mm=float(np.percentile(at, 95)) if at else None,
            )
        planned = sum(rows[i]["planned_steps"] for i in members)
        summary[name] = dict(
            spans=len(members),
            sources=len({rows[i]["source"] for i in members}),
            hours=planned / CONTROL_HZ / 3600,
            completed_ratio=float(np.mean([not rows[i]["fell"] for i in members])),
            step_ratio=sum(rows[i]["steps"] for i in members) / planned,
            near_start_ratio=float((drift[mask] < NEAR_START_MM).mean()),
            beyond_limit_ratio=float((drift[mask] > DRIFT_LIMIT_MM).mean()),
            contact_ratio=float((frames[mask, METRICS.index("clearance_mm")] < 0).mean()),
            frames=describe(frames[mask]),
            drift_at=elapsed,
        )
    return summary


def plot(summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4))
    for role, data in summary.items():
        points = [(int(k[:-1]), v["drift_p50_mm"], v["drift_p95_mm"]) for k, v in data["drift_at"].items() if v["standing"]]
        if points:
            seconds, p50, p95 = zip(*points)
            line = axis.plot(seconds, p50, marker="o", label=f"{role} P50")[0]
            axis.plot(seconds, p95, marker="x", linestyle="--", color=line.get_color(), label=f"{role} P95")
    axis.set(xscale="log", yscale="log", xlabel="time since span start (s)", ylabel="pelvis XY drift (mm)")
    axis.axhline(DRIFT_LIMIT_MM, color="grey", linewidth=0.8)
    axis.legend(fontsize=7, ncol=2)
    figure.tight_layout()
    figure.savefig(path, dpi=130)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", help="Weights file in the run; default is the best evaluated one on disk")
    parser.add_argument("--roles", nargs="+", choices=ROLES, default=list(ROLES))
    parser.add_argument("--max-seconds", type=float, help="Truncate each span after this much reference time")
    parser.add_argument("--sample", type=int, help="Evaluate a seeded random subset of this many spans")
    parser.add_argument("--envs", type=int, default=512)
    parser.add_argument("--gpus", nargs="+", default=["0"])
    parser.add_argument("--codec-splits", type=Path, help="Local copy of the run's codec split manifest")
    parser.add_argument("--eval-panel", type=Path, help="Local copy of the run's evaluation panel")
    parser.add_argument("--head-hand", help="reference or decoder:<head_hand.pt>")
    parser.add_argument("--set", dest="settings", action="append", default=[], metavar="task.servo.GROUP.KEY=JSON",
                        help="Override neck/hand stiffness, damping, rate_limit, delay_substeps or command_period")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        worker(args.out / "plan.json", args.worker, args.out / f"part-{args.worker}.npz")
        return

    setup = json.loads((args.run / "setup.json").read_bytes())
    index_path = OUT / "index.json"
    digest = sha(index_path)
    if digest != setup["index_sha256"]:
        raise ValueError("Local reference index differs from the run's")
    index = json.loads(index_path.read_bytes())
    config = run_config(setup, args.codec_splits, args.eval_panel)
    if any(not v.startswith("task.servo.") for v in args.settings):
        parser.error("Evaluation --set accepts task.servo fields")
    if args.head_hand:
        mode, _, path = args.head_hand.partition(":")
        if (mode == "reference" and path) or (mode == "decoder" and not path) or mode not in ("reference", "decoder"):
            parser.error("--head-hand expects reference or decoder:<head_hand.pt>")
        args.settings.append("task.action.head_hand="+json.dumps(mode))
        if mode == "decoder" or not config.task.observations.head_hand_conditioning:
            args.settings += ["task.action.head_hand_checkpoint="+json.dumps(str(Path(path).resolve()) if path else None),
                              "task.action.head_hand_checkpoint_sha256="+json.dumps(sha(path) if path else None)]
    config = overrides(config, args.settings)
    checkpoint, selection = select_checkpoint(args.run, args.checkpoint)
    roles = source_roles(index, config, digest)
    spans = plan_spans(index, roles, set(args.roles), args.sample, config.data.data_seed)
    args.out.mkdir(parents=True, exist_ok=True)
    plan = dict(
        run=str(args.run.resolve()),
        checkpoint=str(checkpoint.resolve()),
        checkpoint_sha256=sha(checkpoint),
        envs=args.envs,
        shards=len(args.gpus),
        max_steps=round(args.max_seconds * CONTROL_HZ) if args.max_seconds else None,
        spans=spans, config=run_config_dict(config),
    )
    atomic_json(args.out / "plan.json", plan)
    print(f"{len(spans)} spans with {checkpoint.name} ({selection['selection']}) on GPUs {args.gpus}", flush=True)
    workers = [
        subprocess.Popen(
            [sys.executable, "-m", __spec__.name, "--run", str(args.run), "--out", str(args.out), "--worker", str(k)],
            env=os.environ | {"CUDA_VISIBLE_DEVICES": gpu},
        )
        for k, gpu in enumerate(args.gpus)
    ]
    if any(process.wait() for process in workers):
        raise SystemExit("An evaluation worker failed")

    rows, frames, frame_roles, traces, lag = [], [], [], [], []
    for k in range(len(args.gpus)):
        part = np.load(args.out / f"part-{k}.npz")
        rows += json.loads(part["summaries"].tobytes())
        frames.append(part["frames"])
        lag.extend(part["lag"])
        frame_roles.append(part["roles"])
        traces += np.split(part["traces"], np.cumsum(part["trace_lengths"])[:-1])
    frames, frame_roles = np.concatenate(frames), np.concatenate(frame_roles)
    with (args.out / "spans.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows, frames, frame_roles, traces)
    for role, group in summary.items():
        selected = [m for m, r in zip(lag, rows) if role == "all" or r["role"] == role]
        group["head_hand_lag"] = measurement.lag_summary(np.sum(selected, axis=0))
    atomic_json(
        args.out / "summary.json",
        dict(
            run=plan["run"],
            checkpoint=checkpoint.name,
            checkpoint_sha256=plan["checkpoint_sha256"],
            **selection,
            max_seconds=args.max_seconds, head_hand=plan["config"]["task"]["action"], servo=plan["config"]["task"]["servo"],
            metrics=dict(
                drift_mm="pelvis XY distance from the span's first frame",
                body_world_mm="mean over 14 links of the world-frame position error",
                body_local_mm="mean over 14 links of the error in each body's own pelvis frame",
                joint_rms_deg="RMS over the 29 policy joints",
                axis_deg="head-camera optical axis angle",
                wrist_camera_mm="mean of both wrist position errors in each body's own head-camera frame",
                planar_speed_mps="pelvis horizontal speed",
                left_tip_camera_mm="mean of thumb and index tip errors in each body's own head-camera frame",
                right_tip_camera_mm="as left_tip_camera_mm for the right hand; tips are compared on every frame",
                left_arm_rms_deg="RMS over the 7 left arm joints; likewise right_arm, left_leg and right_leg",
                clearance_mm="arm/hand to torso collision-proxy distance, negative when overlapping",
            ),
            roles=summary,
        ),
    )
    plot(summary, args.out / "drift.png")
    for k in range(len(args.gpus)):
        (args.out / f"part-{k}.npz").unlink()
    for role, data in summary.items():
        frames_summary = data["frames"]
        print(
            f"{role:13s} spans {data['spans']:6d}  {data['hours']:6.2f} h  completed {data['completed_ratio']:.1%}  "
            f"near start {data['near_start_ratio']:.1%}  drift P95 {frames_summary['drift_mm']['p95']:.0f} mm  "
            f"local body P95 {frames_summary['body_local_mm']['p95']:.1f} mm  "
            f"joints P50 {frames_summary['joint_rms_deg']['p50']:.2f} deg"
        )
        print(
            f"{'':13s} tips L/R P95 {frames_summary['left_tip_camera_mm']['p95']:.0f}/"
            f"{frames_summary['right_tip_camera_mm']['p95']:.0f} mm  arms L/R P50 "
            f"{frames_summary['left_arm_rms_deg']['p50']:.1f}/{frames_summary['right_arm_rms_deg']['p50']:.1f} deg  "
            f"legs L/R P50 {frames_summary['left_leg_rms_deg']['p50']:.1f}/"
            f"{frames_summary['right_leg_rms_deg']['p50']:.1f} deg  arm-torso overlap {data['contact_ratio']:.1%}"
        )


if __name__ == "__main__":
    main()
