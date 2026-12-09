"""Interactive IsaacLab online visualizer for closed-loop Tiangong tracking checkpoints."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import warp as wp

from ... import paths

DEFAULT_RUN_NAME = "body_v5_bilateral_1000h_20261209_1119_e8960"
DEFAULT_REMOTE_HOST = "Hi-CVPR-lab2"
DEFAULT_REMOTE_ROOT = "/root/workspace/runs/tiangong-hh"

# 14 body_indices in Kinematics.body_indices plus camera_head_link at index 14.
SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3),        # left leg: pelvis -> hip -> knee -> ankle
    (0, 4), (4, 5), (5, 6),        # right leg: pelvis -> hip -> knee -> ankle
    (0, 7), (7, 14),               # spine + head camera
    (7, 8), (8, 9), (9, 10),       # left arm: waist -> shoulder -> elbow -> wrist
    (7, 11), (11, 12), (12, 13),   # right arm: waist -> shoulder -> elbow -> wrist
)


def _checkpoint_step(path: Path) -> int:
    match = re.search(r"checkpoint-(\d+)\.pt$", path.name)
    return int(match.group(1)) if match else -1


def resolve_checkpoint(run_dir: Path, weights: str = "auto") -> Path:
    if weights and weights != "auto":
        direct = Path(weights).expanduser()
        candidate = direct if direct.is_file() else run_dir / weights
        if not candidate.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {candidate}")
        return candidate
    for name in ("final.pt", "latest.pt"):
        candidate = run_dir / name
        if candidate.is_file():
            return candidate
    numbered = sorted(run_dir.glob("checkpoint-*.pt"), key=_checkpoint_step)
    if numbered:
        return numbered[-1]
    raise FileNotFoundError(f"No checkpoint (.pt) found under {run_dir}")


def sync_from_remote(run_dir: Path, remote_spec: str) -> Path:
    """Pull setup.json and the newest checkpoint from a remote training server."""
    run_dir.mkdir(parents=True, exist_ok=True)
    host, remote_dir = remote_spec.split(":", 1)
    latest_cmd = f"ls -1 {remote_dir}/final.pt {remote_dir}/checkpoint-*.pt 2>/dev/null | sort | tail -n 1"
    latest = subprocess.check_output(["ssh", host, latest_cmd], text=True).strip()
    if not latest:
        raise FileNotFoundError(f"No checkpoint found at {remote_spec}")
    latest_base = Path(latest).name
    print(f"[live] Syncing {latest_base} and metadata from {remote_spec} ...", flush=True)
    subprocess.run(
        [
            "rsync",
            "-avP",
            f"{host}:{remote_dir}/setup.json",
            f"{host}:{remote_dir}/{latest_base}",
            f"{run_dir}/",
        ],
        check=True,
    )
    latest_link = run_dir / "latest.pt"
    if latest_link.is_symlink() or latest_link.exists():
        latest_link.unlink()
    latest_link.symlink_to(latest_base)
    return run_dir / latest_base


def ensure_corpus_env(heldout: list[dict], corpus_override: Path | None = None) -> Path:
    """Resolve and export TIANGONG_TRACKING_CORPUS before importing reference_bank."""
    if corpus_override is not None:
        resolved = corpus_override.expanduser().resolve()
        os.environ["TIANGONG_TRACKING_CORPUS"] = str(resolved)
        return resolved
    existing = os.environ.get("TIANGONG_TRACKING_CORPUS")
    if existing:
        resolved = Path(existing).expanduser().resolve()
        if not heldout or (resolved / heldout[0]["archive"]).is_file():
            return resolved
    candidates = [
        paths.DATA / "m2" / "human1m_1000h_dynamics_v1",
        paths.DATA / "m2" / "human1m_100h",
    ]
    m2_root = paths.DATA / "m2"
    if m2_root.is_dir():
        for child in sorted(m2_root.iterdir()):
            if child.is_dir() and child not in candidates:
                candidates.append(child)
    if heldout:
        sample_archive = heldout[0]["archive"]
        for cand in candidates:
            if (cand / sample_archive).is_file():
                resolved = cand.resolve()
                os.environ["TIANGONG_TRACKING_CORPUS"] = str(resolved)
                return resolved
        raise FileNotFoundError(
            f"Could not find heldout archive '{sample_archive}' under {m2_root}. "
            "Pass --corpus or set TIANGONG_TRACKING_CORPUS."
        )
    resolved = candidates[0].resolve()
    os.environ["TIANGONG_TRACKING_CORPUS"] = str(resolved)
    return resolved


@dataclass
class LiveState:
    paused: bool = False
    step_once: bool = False
    speed: float = 1.0
    show_ref: bool = True
    ref_side_by_side: bool = False
    show_contacts: bool = True
    follow_env0: bool = False
    auto_reset_on_fall: bool = True
    auto_advance_clip: bool = True
    clip_offset: int = 0
    encoder_idx: int = 0
    reset_requested: bool = False
    step_in_clip: int = 0
    episode_horizon: int = 125
    alive_count: int = 0
    tip_mm: float = 0.0
    body_mm: float = 0.0
    pelvis_xy_mm: float = 0.0
    foot_impulse_l: float = 0.0
    foot_impulse_r: float = 0.0
    fps: float = 0.0


def _grid_camera(num_envs: int, spacing: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if num_envs <= 1:
        return (1.6, -2.5, 1.55), (0.0, 0.0, 0.92)
    span = spacing * max(1.0, float(np.ceil(np.sqrt(num_envs))) - 1.0)
    dist = 2.4 + 0.85 * span
    return (dist * 0.52, -dist * 1.18, 1.65 + 0.35 * span), (0.0, 0.0, 0.90)


def _update_reference_overlay(
    viewer,
    bank,
    frame: torch.Tensor,
    world_offsets: torch.Tensor,
    *,
    show_ref: bool,
    side_by_side: bool,
    edge_src: torch.Tensor,
    edge_dst: torch.Tensor,
) -> None:
    if not show_ref:
        viewer.log_lines("ref_skeleton", None, None, None, hidden=True)
        viewer.log_points("ref_joints", None, hidden=True)
        viewer.log_points("ref_tips", None, hidden=True)
        return

    bp = bank.arr["bp"][frame]      # (N, 14, 3)
    head = bank.arr["c"][frame]     # (N, 3)
    cr = bank.arr["cr"][frame]      # (N, 3, 3)
    tips_cam = bank.arr["tips"][frame]  # (N, 2, 2, 3)

    shift = world_offsets.clone()
    if side_by_side:
        shift[:, 0] += 0.85

    nodes = torch.cat((bp, head.unsqueeze(1)), dim=1) + shift.unsqueeze(1)  # (N, 15, 3)
    starts = nodes[:, edge_src, :].reshape(-1, 3).contiguous()
    ends = nodes[:, edge_dst, :].reshape(-1, 3).contiguous()

    tips_world = (tips_cam.flatten(1, 2) @ cr.mT + head.unsqueeze(1)) + shift.unsqueeze(1)
    tips_flat = tips_world.reshape(-1, 3).contiguous()
    joints_flat = nodes.reshape(-1, 3).contiguous()

    joint_radii = wp.full(len(joints_flat), 0.024, dtype=wp.float32, device=viewer.device)
    joint_colors = wp.full(len(joints_flat), wp.vec3(0.15, 0.92, 0.72), dtype=wp.vec3, device=viewer.device)
    tip_radii = wp.full(len(tips_flat), 0.022, dtype=wp.float32, device=viewer.device)
    tip_colors = wp.full(len(tips_flat), wp.vec3(1.0, 0.78, 0.12), dtype=wp.vec3, device=viewer.device)

    viewer.log_lines(
        "ref_skeleton",
        wp.from_torch(starts, dtype=wp.vec3),
        wp.from_torch(ends, dtype=wp.vec3),
        (0.15, 0.88, 0.95),
        width=0.015,
        hidden=False,
    )
    viewer.log_points(
        "ref_joints",
        wp.from_torch(joints_flat, dtype=wp.vec3),
        radii=joint_radii,
        colors=joint_colors,
        hidden=False,
    )
    viewer.log_points(
        "ref_tips",
        wp.from_torch(tips_flat, dtype=wp.vec3),
        radii=tip_radii,
        colors=tip_colors,
        hidden=False,
    )


def run_live(args: argparse.Namespace) -> None:
    run_dir = args.run.expanduser().resolve()
    if args.sync:
        remote = args.remote or f"{DEFAULT_REMOTE_HOST}:{DEFAULT_REMOTE_ROOT}/{run_dir.name}"
        sync_from_remote(run_dir, remote)

    manifest = run_dir / "result.json"
    meta_path = manifest if manifest.is_file() else run_dir / "setup.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Run metadata not found: {meta_path}")
    result = json.loads(meta_path.read_bytes())

    held = result["long_heldout"] if args.long and result.get("long_heldout") else result["heldout"]
    if not held:
        raise ValueError(f"No heldout clips listed in {meta_path}")

    corpus = ensure_corpus_env(held, args.corpus)
    checkpoint = resolve_checkpoint(run_dir, args.weights)

    # Import tracking modules AFTER setting TIANGONG_TRACKING_CORPUS so asset.DATA resolves cleanly.
    from isaaclab.app import launch_simulation
    from isaaclab.sim import SimulationCfg
    from isaaclab.visualizers import VisualizerCfg, WindowCfg
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
    from isaaclab_visualizers.newton import NewtonGLBackendCfg

    from ...sonic.supermimic import tracking_policy
    from ..config.load import load_run_config
    from ..env import TrackingEnv, draw_delays
    from ..tasks.domain_randomization import DomainRandomization
    from ..tasks.state import history_step, split
    from ..tasks.tiangong import TrackingTask

    cfg = load_run_config(result)
    horizon = cfg.eval.long_eval_steps if args.long and result.get("long_heldout") else cfg.eval.eval_steps
    num_envs = max(1, min(args.envs, len(held)))
    spans = [(r, {key: r[key] for key in ("start", "stop", "first_ns", "samples", "windows")}) for r in held]

    torch.manual_seed(cfg.algo.seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = args.device

    eye, lookat = _grid_camera(num_envs, args.spacing)
    viz_cfg = VisualizerCfg(
        backend=NewtonGLBackendCfg(
            world_spacing=(args.spacing, args.spacing, 0.0),
            show_contacts=not args.no_contacts,
            show_collision=True,
            enable_picking=True,
            enable_shadows=True,
        ),
        window=WindowCfg(size=(args.width, args.height), fps=50.0),
        headless=args.headless,
        eye=eye,
        lookat=lookat,
    )
    sim_cfg = SimulationCfg(
        dt=0.005,
        device=device,
        physics=NewtonCfg(
            num_substeps=1,
            solver_cfg=MJWarpSolverCfg(
                njmax=2048,
                nconmax=128,
                cone="pyramidal",
                integrator="implicitfast",
                use_mujoco_contacts=True,
            ),
        ),
        visualizer_cfgs=[viz_cfg],
    )

    clip_labels = [
        f"{i:02d} | {r['vendor']} | {r['source'][:18]} | {r['windows']/50.0:.1f}s"
        for i, r in enumerate(held)
    ]

    print(
        f"[live] run={run_dir.name}  ckpt={checkpoint.resolve().name}  "
        f"corpus={corpus.name}  clips={len(held)} ({'long' if args.long else 'heldout'})  "
        f"envs={num_envs}  horizon={horizon} ({horizon/50.0:.1f}s)",
        flush=True,
    )

    with launch_simulation(sim_cfg, {"device": device}), torch.no_grad():
        policy = tracking_policy(cfg).to(device)
        ck = torch.load(checkpoint, map_location=device, weights_only=True)
        policy.load_state_dict(ck["policy"] if "policy" in ck else ck)
        policy.eval()
        iteration = ck.get("iteration", _checkpoint_step(checkpoint.resolve()))
        encoders = list(policy.encoders)

        env = TrackingEnv(sim_cfg, num_envs, seed=cfg.algo.seed, servo=cfg.task.servo)
        if env.meta["xml_sha256"] != result["asset"]:
            raise ValueError("Evaluation asset fingerprint mismatch")
        task = TrackingTask(env, cfg.task)
        if cfg.algo.unified_config:
            task.paired_window_dir = policy.net.cfg.paired_window_dir
        bank = task.reference_bank(spans)
        DomainRandomization(env, num_envs, cfg.algo.seed + 13)

        viz = env.sim.visualizers[0]
        viewer = viz._viewer
        viewer.renderer.line_width = 2.5

        world_offsets = torch.as_tensor(viewer.world_offsets.numpy()[:num_envs], device=device, dtype=torch.float32)
        edge_src = torch.tensor([a for a, _ in SKELETON_EDGES], device=device, dtype=torch.long)
        edge_dst = torch.tensor([b for _, b in SKELETON_EDGES], device=device, dtype=torch.long)

        encoder_idx = 0
        if args.encoder != "auto":
            if args.encoder in encoders:
                encoder_idx = encoders.index(args.encoder)
            else:
                raise ValueError(f"Unknown encoder '{args.encoder}'. Available: {encoders}")

        state = LiveState(
            speed=args.speed,
            show_ref=not args.no_ref,
            ref_side_by_side=args.side_by_side,
            show_contacts=not args.no_contacts,
            follow_env0=args.follow,
            clip_offset=args.clip % len(held),
            encoder_idx=encoder_idx,
            episode_horizon=horizon,
            alive_count=num_envs,
        )

        lanes = torch.arange(num_envs, device=device)
        delay_gen = torch.Generator(device=device).manual_seed(cfg.data.data_seed + 2)
        all_delays = draw_delays(env.drives, len(held), delay_gen, device, env.servo)

        frame = torch.zeros(num_envs, dtype=torch.long, device=device)
        clip_ids = torch.zeros(num_envs, dtype=torch.long, device=device)
        clip_ends = torch.zeros(num_envs, dtype=torch.long, device=device)
        current = None
        previous_action = None
        history = None
        alive = None
        initial_xy = None
        encoder_branch = None

        def reset_batch() -> None:
            nonlocal frame, clip_ids, clip_ends, current, previous_action, history, alive, initial_xy, encoder_branch
            clip_ids = (lanes + state.clip_offset) % len(held)
            env.queue.delay.copy_(all_delays[clip_ids])
            frame = bank.starts[clip_ids].clone()
            max_len = bank.ends[clip_ids] - frame
            clip_ends = frame + torch.minimum(max_len, torch.full_like(max_len, horizon))
            state.episode_horizon = int(torch.minimum(max_len, torch.full_like(max_len, horizon)).max().item())

            task.reset_pose(bank, frame, lanes)
            current = task.read()
            previous_action = torch.zeros(num_envs, task.action_dim, device=device)
            history = task.proprio(current, previous_action)[:, None].expand(-1, 10, -1).clone()
            alive = torch.ones(num_envs, dtype=torch.bool, device=device)
            initial_xy = current[:, :2].clone()
            state.step_in_clip = 0
            state.alive_count = num_envs
            state.reset_requested = False

            if hasattr(policy, "mixture"):
                encoder_branch = torch.full((num_envs,), state.encoder_idx, dtype=torch.long, device=device)
            else:
                encoder_branch = torch.full((num_envs,), bool(state.encoder_idx > 0), dtype=torch.bool, device=device)

            _update_reference_overlay(
                viewer,
                bank,
                frame,
                world_offsets,
                show_ref=state.show_ref,
                side_by_side=state.ref_side_by_side,
                edge_src=edge_src,
                edge_dst=edge_dst,
            )

        def draw_sidebar(imgui) -> None:
            imgui.separator_text("Tiangong Live Tracking")
            imgui.text_wrapped(f"Run: {run_dir.name}")
            imgui.text(f"Ckpt: {checkpoint.resolve().name} (iter {iteration})")
            imgui.text(f"Envs: {num_envs} | FPS: {state.fps:.1f}")

            if len(encoders) > 1:
                changed, new_enc = imgui.combo("Encoder", state.encoder_idx, encoders)
                if changed:
                    state.encoder_idx = new_enc
                    state.reset_requested = True

            imgui.separator()
            play_label = "Resume (Space)" if state.paused else "Pause (Space)"
            if imgui.button(play_label):
                state.paused = not state.paused
                viewer._paused = state.paused
            imgui.same_line()
            if imgui.button("Step +1"):
                state.paused = True
                viewer._paused = True
                state.step_once = True
            imgui.same_line()
            if imgui.button("Reset"):
                state.reset_requested = True

            imgui.text("Speed:")
            for label, val in (("0.25x", 0.25), ("0.5x", 0.5), ("1.0x", 1.0), ("Max", 0.0)):
                imgui.same_line()
                if imgui.button(f"[{label}]" if abs(state.speed - val) < 1e-6 else label):
                    state.speed = val

            imgui.separator_text("Clips")
            if imgui.button("< Prev"):
                state.clip_offset = (state.clip_offset - num_envs) % len(held)
                state.reset_requested = True
            imgui.same_line()
            if imgui.button("Next >"):
                state.clip_offset = (state.clip_offset + num_envs) % len(held)
                state.reset_requested = True
            imgui.same_line()
            imgui.text(f"{state.clip_offset + 1}/{len(held)}")

            changed, new_clip = imgui.combo("Clip #0", state.clip_offset, clip_labels)
            if changed:
                state.clip_offset = new_clip
                state.reset_requested = True

            _, state.auto_reset_on_fall = imgui.checkbox("Auto-Reset on Fall", state.auto_reset_on_fall)
            _, state.auto_advance_clip = imgui.checkbox("Auto-Advance Next Clip", state.auto_advance_clip)

            imgui.separator_text("Overlays & Camera")
            _, state.show_ref = imgui.checkbox("Reference Skeleton (Cyan)", state.show_ref)
            _, state.ref_side_by_side = imgui.checkbox("Side-by-Side Ref (+0.85m)", state.ref_side_by_side)
            changed_c, state.show_contacts = imgui.checkbox("Contact Forces", state.show_contacts)
            if changed_c:
                viewer.show_contacts = state.show_contacts
            _, state.follow_env0 = imgui.checkbox("Follow Env 0 Pelvis", state.follow_env0)

            imgui.separator_text("Online Metrics (50 Hz)")
            imgui.text(f"Time:    {state.step_in_clip / 50.0:5.2f} / {state.episode_horizon / 50.0:5.2f} s")
            imgui.text(f"Alive:   {state.alive_count} / {num_envs}")
            imgui.text(f"Tip Err: {state.tip_mm:6.1f} mm")
            imgui.text(f"Body:    {state.body_mm:6.1f} mm")
            imgui.text(f"XY Drft: {state.pelvis_xy_mm:6.1f} mm")
            imgui.text(f"Foot L/R:{state.foot_impulse_l:5.2f} / {state.foot_impulse_r:5.2f} N·s")
            imgui.text_disabled("Right-click drag robot to push!")

        if not args.headless:
            viewer.register_ui_callback(draw_sidebar, position="side")

        reset_batch()
        env.sim.render()

        total_steps = 0
        last_tick = time.perf_counter()
        fps_ema = 50.0

        while env.sim.is_running():
            # Sync viewer pause / reset triggers cleanly.
            if viz.consume_reset_request():
                state.reset_requested = True
            if not args.headless and viewer.is_paused() != state.paused and not state.step_once:
                state.paused = viewer.is_paused()

            if state.reset_requested:
                was_paused = viewer.is_paused()
                if was_paused:
                    viewer._paused = False
                reset_batch()
                env.sim.render()
                if was_paused:
                    viewer._paused = True
                continue

            should_advance = (not state.paused) or state.step_once
            if should_advance:
                step_start = time.perf_counter()
                previous_geom = task.geom(*task.actual_fk())
                reference = bank.window(frame)
                action, hand, _ = policy.commands(reference, split(current).rotation, history, encoder_branch)
                next_frame = torch.minimum(frame + 1, bank.ends[clip_ids])
                env.step(task.drive_command(action, 0.0, bank, next_frame, reference, hand), measure=True)
                current = task.read()
                actual = task.geom(*task.actual_fk())
                _, fall = task.reward(
                    current,
                    actual,
                    previous_geom,
                    bank,
                    frame,
                    action,
                    previous_action,
                    breakdown=False,
                    origin_xy=initial_xy,
                )[:2]

                alive &= ~fall
                history = history_step(history, task.proprio(current, action))
                previous_action = action
                frame = next_frame
                state.step_in_clip += 1
                total_steps += 1

                # Live online tracking error metrics (50 Hz), matching EvaluationMetrics masking.
                visible = bank.arr["human"][frame, -2:].bool() & alive[:, None]
                tip_dist = (actual["tips"] - bank.arr["tips"][frame]).norm(dim=-1) * 1000.0
                tip_valid = visible.unsqueeze(-1).expand_as(tip_dist)
                tip_err = float(tip_dist[tip_valid].mean().item()) if tip_valid.any() else float("nan")
                body_err = (actual["bp"] - bank.arr["bp"][frame]).norm(dim=-1).mean().item() * 1000.0
                pelvis_drift = (current[:, :2] - initial_xy).norm(dim=-1).mean().item() * 1000.0
                foot_imp = env.foot_impulse.mean(dim=0)

                state.alive_count = int(alive.sum().item())
                state.tip_mm = tip_err
                state.body_mm = body_err
                state.pelvis_xy_mm = pelvis_drift
                state.foot_impulse_l = float(foot_imp[0].item())
                state.foot_impulse_r = float(foot_imp[1].item())

                if np.isfinite(tip_err):
                    viewer.log_scalar("tracking/tip_error_mm", tip_err)
                viewer.log_scalar("tracking/body_pos_mm", body_err)
                viewer.log_scalar("tracking/pelvis_xy_mm", pelvis_drift)
                viewer.log_scalar("tracking/alive_count", float(state.alive_count))

                _update_reference_overlay(
                    viewer,
                    bank,
                    frame,
                    world_offsets,
                    show_ref=state.show_ref,
                    side_by_side=state.ref_side_by_side,
                    edge_src=edge_src,
                    edge_dst=edge_dst,
                )

                if state.follow_env0:
                    pelvis0 = (current[0, :3] + world_offsets[0]).detach().cpu().numpy()
                    viewer.camera.set_pivot(wp.vec3(float(pelvis0[0]), float(pelvis0[1]), 0.90))

                if state.step_once:
                    viewer._paused = False
                    env.sim.render()
                    viewer._paused = True
                    state.step_once = False
                else:
                    env.sim.render()

                all_done = bool((frame >= clip_ends).all().item()) or (state.step_in_clip >= state.episode_horizon)
                all_fell = state.auto_reset_on_fall and state.alive_count == 0
                if all_done or all_fell:
                    if all_done and state.auto_advance_clip and not args.headless:
                        state.clip_offset = (state.clip_offset + num_envs) % len(held)
                    state.reset_requested = True

                now = time.perf_counter()
                dt_wall = max(now - last_tick, 1e-6)
                last_tick = now
                fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt_wall)
                state.fps = fps_ema

                if args.steps and total_steps >= args.steps:
                    if args.screenshot:
                        from PIL import Image
                        rgb = viz.render_rgb_array()
                        out_path = Path(args.screenshot).expanduser().resolve()
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(rgb).save(out_path)
                        print(f"[live] Saved screenshot -> {out_path} ({rgb.shape[1]}x{rgb.shape[0]})", flush=True)
                    print(
                        f"[live] Completed {total_steps} steps | alive={state.alive_count}/{num_envs} | "
                        f"tip={state.tip_mm:.1f}mm | body={state.body_mm:.1f}mm | xy_drift={state.pelvis_xy_mm:.1f}mm",
                        flush=True,
                    )
                    break

                if not args.headless and state.speed > 0.0:
                    target_dt = 0.02 / state.speed
                    remain = target_dt - (time.perf_counter() - step_start)
                    if remain > 0.0:
                        time.sleep(remain)
            else:
                _update_reference_overlay(
                    viewer,
                    bank,
                    frame,
                    world_offsets,
                    show_ref=state.show_ref,
                    side_by_side=state.ref_side_by_side,
                    edge_src=edge_src,
                    edge_dst=edge_dst,
                )
                env.sim.render()
                time.sleep(1.0 / 60.0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_run = paths.REPO / "runs" / "tracking" / DEFAULT_RUN_NAME
    p = argparse.ArgumentParser(description="One-click IsaacLab NewtonGL online visualizer for Tiangong tracking.")
    p.add_argument("--run", type=Path, default=default_run, help="Tracking run directory containing setup.json and checkpoints.")
    p.add_argument("--weights", default="auto", help="Checkpoint file name or path (default: auto -> final/latest/highest).")
    p.add_argument("--corpus", type=Path, default=None, help="Optional override for TIANGONG_TRACKING_CORPUS.")
    p.add_argument("--sync", action="store_true", help="Rsync latest checkpoint from remote server before opening viewer.")
    p.add_argument("--remote", default=None, help="Remote rsync source host:/path (defaults to Hi-CVPR-lab2:/root/workspace/runs/tiangong-hh/<run>).")
    p.add_argument("--envs", type=int, default=4, help="Number of parallel robots rendered in the live IsaacLab grid.")
    p.add_argument("--long", action="store_true", help="Play long_heldout clips instead of standard heldout clips.")
    p.add_argument("--clip", type=int, default=0, help="Starting clip index.")
    p.add_argument("--encoder", default="auto", help="Policy encoder branch name (default: auto).")
    p.add_argument("--spacing", type=float, default=2.2, help="Grid spacing between parallel robots in meters.")
    p.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (1.0=real-time 50Hz, 0=uncapped).")
    p.add_argument("--no-ref", action="store_true", help="Hide the cyan reference skeleton overlay on startup.")
    p.add_argument("--side-by-side", action="store_true", help="Offset the reference skeleton +0.85m beside each robot.")
    p.add_argument("--no-contacts", action="store_true", help="Hide contact force arrows on startup.")
    p.add_argument("--follow", action="store_true", help="Follow env 0 pelvis with the camera.")
    p.add_argument("--width", type=int, default=1440, help="Window width.")
    p.add_argument("--height", type=int, default=860, help="Window height.")
    p.add_argument("--device", default="cuda:0", help="Torch/Newton CUDA device.")
    p.add_argument("--headless", action="store_true", help="Run offscreen via EGL (no X11 window).")
    p.add_argument("--steps", type=int, default=0, help="Stop automatically after N control steps (0=run until window closed).")
    p.add_argument("--screenshot", type=Path, default=None, help="Save a rendered frame upon completing --steps.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    run_live(parse_args(argv))


if __name__ == "__main__":
    main()
