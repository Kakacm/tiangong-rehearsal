import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from .. import paths
from .inputs import DEFAULT_WORKCELL_CENTER, aligned_qpos, human1m, load_points, place_workspace, rigid_matrix, translate_recording
from .kinematics import DEFAULT_MODEL, DEFAULT_STANCE
from .head import (DEFAULT_ROBOT_HEAD, calibrated_head_pose, camera_alignment, camera_path, compare_head,
                   hand_view_errors, head_settings, optical_errors, recorded_camera)
from .pipeline import WAIST_AXES, Rig, arm_prior, evaluate, run, save, stats
from .training import DEFAULT_TORSO_LIMIT_MM, build_training_set


def model_options(parser):
    parser.add_argument("--model", type=Path, default=os.environ.get("TIANGONG_MJCF", DEFAULT_MODEL))
    parser.add_argument("--stance", default=str(DEFAULT_STANCE), help="Named joint JSON, or 'mjcf' to use qpos0")


def head_options(parser):
    parser.add_argument("--robot-head", type=Path, default=DEFAULT_ROBOT_HEAD, help="Robot head configuration JSON")
    parser.add_argument("--neck-urdf", type=Path, help="Override the configuration's reference URDF")
    parser.add_argument("--head-pitch-range-deg", type=float, nargs=2, metavar=("UP_NEG", "DOWN_POS"),
                        help="Override the configured neck pitch interval in degrees")


def gate_options(parser, inherit=False):
    parser.add_argument("--train-p95-mm", type=float, default=None if inherit else 5.,
                        help="Per-hand, per-fingertip P95 limit")
    parser.add_argument("--train-max-mm", type=float, default=None if inherit else 20.,
                        help="Worst observed fingertip error limit")
    parser.add_argument("--train-self-max-mm", "--train-torso-max-mm", dest="train_torso_max_mm",
                        type=float, default=None if inherit else DEFAULT_TORSO_LIMIT_MM,
                        help="Maximum arm-to-robot penetration over the entire episode, including the torso (default 5 mm)")


def main():
    parser = argparse.ArgumentParser(description="Tiangong fixed-stance arm and hand retargeting")
    commands = parser.add_subparsers(dest="command", required=True)
    v01 = commands.add_parser("v01", help="Retarget fixed-stance Human-1M segments with camera-anchored hands")
    model_options(v01)
    head_options(v01)
    v01.add_argument("--shard", type=Path, required=True)
    v01.add_argument("--episode", type=int, required=True)
    v01.add_argument("--out", type=Path, required=True)
    v01.add_argument("--dex-root", type=Path)
    v01.add_argument("--arm-acceleration-rad-s2", type=float,
                     help="Enable the bounded-motion profile with rated finger slew and this arm acceleration")
    v01.add_argument("--whole-episode", action="store_true", help="Keep the whole episode only when every frame passes S1")
    v01.add_argument("--diagnostic-only", action="store_true", help="Replay S1 candidates after a motion rejection; all robot training masks are zero")
    solve = commands.add_parser("run", help="Solve and compare wrist- and index-anchored IK")
    model_options(solve)
    source = solve.add_mutually_exclusive_group(required=True)
    source.add_argument("--shard", type=Path, help="One complete Human-1M shard")
    source.add_argument("--points", type=Path, help="Synchronized hand landmarks in robot-world metres")
    solve.add_argument("--episode", type=int, help="Shard-local Human-1M episode index")
    solve.add_argument("--head-extrinsic", type=Path, help="JSON 4x4 transform from source camera to robot head optical frame")
    solve.add_argument("--registration", choices=("workcell", "gravity", "optical"),
                       help="Place the recorded world once (default), center on the head, or use fixed optical axes")
    solve.add_argument("--workcell-center", nargs=3, type=float, metavar=("X", "Y", "Z"),
                       help="Robot-world location of the typical pinch midpoint in metres (default 0.38 0 1.06)")
    solve.add_argument("--min-confidence", type=float, default=0.0)
    solve.add_argument("--workspace-offset", nargs=3, metavar=("X", "Y", "Z"), type=float,
                       help="Translate this task once in robot-world metres, for both hands and all frames")
    solve.add_argument("--prior", type=Path, help="Time-aligned whole_body_ik trajectory; only named arm joints are used")
    solve.add_argument("--prior-model", type=Path, help="Exact source MJCF of --prior")
    solve.add_argument("--dex-root", type=Path, help="Also run the original whole_body_ik EVT2 geometric arm solver")
    solve.add_argument("--arm-slew-rad-s", type=float, default=12.0, help="Offline per-joint continuity bound")
    solve.add_argument("--waist-range-deg", type=float, nargs="+", metavar="DEG", default=(45., 15.),
                       help="YAW PITCH (legacy), YAW ROLL PITCH, or YAW ROLL PITCH_MIN PITCH_MAX")
    solve.add_argument("--waist-speed-deg-s", type=float, nargs="+", metavar="DEG_S", default=(30., 15.),
                       help="YAW PITCH or YAW ROLL PITCH. With two speeds, roll uses the pitch speed")
    gate_options(solve)
    solve.add_argument("--out", type=Path, required=True)
    groot2 = commands.add_parser("groot2", parents=[solve], add_help=False,
                                 help="Fit Revo2 hand shape first, then place the solved index with the arm")
    head_options(groot2)
    groot2.add_argument("--fixed-workcell", action="store_true",
                        help="Track the optical pose and hands without estimating a shared workcell translation")
    groot2.add_argument("--placement-view-p95-deg", type=float, default=10.,
                        help="Desired fingertip-ray P95 for estimating the shared translation (180 prioritizes optical centers)")
    groot2.add_argument("--root-lift-m", default="auto", metavar="auto|METRES",
                        help="Constant upward platform and root displacement. Auto fits the locked recording, 0 gives the standing baseline")
    training = commands.add_parser("training-set", help="Build a filtered manifest of complete retargeted episodes")
    training.add_argument("--runs", nargs="+", type=Path, required=True)
    training.add_argument("--out", type=Path, required=True)
    training.add_argument("--holdout-fraction", type=float, help="v01 evaluation fraction by connected collector/scene group")
    gate_options(training, inherit=True)
    training.add_argument("--view-p95-deg", type=float, help="Maximum P95 source-to-robot fingertip ray angle")
    training.add_argument("--camera-center-p95-mm", type=float, help="Maximum P95 optical center distance")
    training.add_argument("--camera-axis-p95-deg", type=float, help="Maximum P95 optical forward-axis angle")
    head = commands.add_parser("head", help="Retarget the head camera direction on an existing workcell run")
    head.add_argument("--run", type=Path, required=True)
    head_options(head)
    head.add_argument("--out", type=Path, required=True)
    head.add_argument("--coordinate-waist", action="store_true",
                      help="Assist the neck with the permitted waist joints and re-solve both hands")
    head.add_argument("--video", action="store_true", help="Render the source camera and three robot trajectories")
    score = commands.add_parser("score", help="Independently replay an external qpos trajectory on the same targets")
    model_options(score)
    score.add_argument("--targets", type=Path, required=True)
    score.add_argument("--trajectory", type=Path, required=True)
    score.add_argument("--camera", action="store_true",
                       help="Re-read the recorded optical pose and score the replayed camera center, rotation and fingertip rays")
    score.add_argument("--out", type=Path)
    dex = commands.add_parser("dex-audit", help="Audit an existing DEX_RETARGET window on its own semantic frames")
    dex.add_argument("--root", type=Path, default=paths.DEX_RETARGET)
    dex.add_argument("--window", type=Path, required=True)
    dex.add_argument("--config", type=Path, required=True)
    dex.add_argument("--out", type=Path, required=True)
    preview = commands.add_parser("preview", help="Render the two trajectories and observed targets side by side")
    preview.add_argument("--run", type=Path, required=True)
    preview.add_argument("--out", type=Path, required=True)
    preview.add_argument("--backend", choices=("dex", "dls", "fingertips", "waist", "posture", "groot2"))
    preview.add_argument("--baseline-run", type=Path, help="Earlier run of the same episode for a posture comparison")
    preview.add_argument("--viewpoint", action="store_true",
                         help="Compare the observed and robot egocentric fingertip rays with the source video")
    preview.add_argument("--camera-render", action="store_true",
                         help="Render the same robot through the recorded and actual optical poses using one virtual lens")
    args = parser.parse_args()

    if args.command == "v01":
        from .v01 import run_v01
        report = run_v01(args)
        print(f"{report['retained_frames']}/{report['source']['source_frames']} retained frames, "
              f"{report['usable_frames']} usable, {report['stage_seconds']['total']:.1f} s")
        return
    if args.command in ("head", "groot2"):
        urdf, neck_limits, neck_origins = head_settings(args.robot_head, args.neck_urdf, args.head_pitch_range_deg)
    if args.command == "head":
        result = compare_head(args.run, urdf, args.out, args.video, args.coordinate_waist,
                              neck_limits_rad=neck_limits, neck_limit_origins=neck_origins)
        print(json.dumps(result["methods"], indent=2))
        return
    if args.command == "training-set":
        manifest = build_training_set(args.runs, args.out, args.train_p95_mm, args.train_max_mm,
                                      args.train_torso_max_mm, view_p95_deg=args.view_p95_deg,
                                      center_p95_mm=args.camera_center_p95_mm, axis_p95_deg=args.camera_axis_p95_deg,
                                      holdout_fraction=args.holdout_fraction)
        unit = "segments" if manifest.get("format") else "complete episodes"
        print(f"{len(manifest['episodes'])} {unit} admitted, {len(manifest['rejected'])} excluded")
        return
    if args.command == "dex-audit":
        from .dex import audit
        result = audit(args.root, args.window, args.config)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save(args.out, **result)
        print(json.dumps(result["roles"], indent=2))
        return
    if args.command == "preview":
        if (args.run/"segments.json").is_file():
            if args.backend or args.viewpoint or args.camera_render or args.baseline_run:
                parser.error("a v01 preview already includes source landmarks and robot FK")
            from .v01_preview import render_v01
            render_v01(args.run, args.out)
            return
        from .preview import render
        if args.baseline_run is not None and args.backend not in (None, "groot2", "posture"):
            parser.error("--baseline-run requires a groot2 or posture comparison")
        if args.viewpoint or args.camera_render:
            from .viewpoint import render_viewpoint
            if args.backend not in (None, "groot2"):
                parser.error("--viewpoint uses the groot2 head and hand trajectory")
            if args.camera_render and args.baseline_run:
                parser.error("--camera-render compares the recorded and robot viewpoints in the same run")
            render_viewpoint(args.run, args.out, args.baseline_run, simulated=args.camera_render)
        else:
            render(args.run, args.out, args.backend, args.baseline_run)
        return
    rig = Rig(args.model, args.stance)
    if args.command == "score":
        targets = load_points(args.targets)
        qpos = aligned_qpos(args.trajectory, targets, rig.model)
        with np.load(args.trajectory, allow_pickle=False) as z:
            if "model_xml_sha256" in z and str(z["model_xml_sha256"].item()) != rig.model_hash:
                parser.error("trajectory model hash differs from --model")
            if "waist_enabled" in z:
                enabled = z["waist_enabled"]
                if len(enabled) == 3:
                    rig = rig.with_waist_axes(WAIST_AXES)
            else:
                enabled = np.any(np.abs(qpos[:, rig.waist_q]-rig.stance[rig.waist_q]) > 1e-9, axis=0)
            head_enabled = bool(z["head_enabled"].item()) if "head_enabled" in z else False
        metrics = evaluate(rig, targets, qpos, enabled, head_enabled)
        from .temporal import temporal_diagnostics
        metrics["temporal"], _ = temporal_diagnostics(rig, targets, qpos)
        if args.camera:
            source_camera, observed, position_valid = recorded_camera(targets)
            desired_camera = calibrated_head_pose(source_camera, targets.metadata["head_from_camera"])
            robot_camera = camera_path(rig, qpos)
            metrics["optical_axis_error_deg"] = stats(optical_errors(robot_camera, desired_camera[:, :3, 2], observed))
            metrics["camera_alignment"] = camera_alignment(robot_camera, source_camera, observed, position_valid)
            metrics["camera_alignment"]["hand_ray_error_deg"] = hand_view_errors(rig, targets, qpos, robot_camera, source_camera)
            metrics["head_target_alignment"] = camera_alignment(robot_camera, desired_camera, observed,
                                                                 np.isfinite(desired_camera[:, :3, 3]).all(axis=1))
        result = dict(source_id=targets.source_id, model=str(rig.path), stance=rig.stance_name,
                      trajectory=str(args.trajectory), metrics=metrics,
                      index_targets_inside_torso=metrics["index_targets_inside_torso"])
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            save(args.out, **result)
        print(json.dumps(result, indent=2))
        return
    if (args.prior is None) != (args.prior_model is None):
        parser.error("--prior and --prior-model must be supplied together")
    if args.shard:
        if args.episode is None:
            parser.error("--shard needs --episode")
        extrinsic = rigid_matrix(json.loads(args.head_extrinsic.read_text())) if args.head_extrinsic else np.eye(4)
        if args.workcell_center is not None and args.registration not in (None, "workcell"):
            parser.error("--workcell-center requires workcell registration")
        targets = human1m(args.shard, args.episode, rig.world_from_head, extrinsic, args.min_confidence,
                          args.registration or "workcell", args.workcell_center or DEFAULT_WORKCELL_CENTER)
        if args.workcell_center is not None:
            targets.metadata["explicit_workcell"] = True
    else:
        if (args.episode is not None or args.head_extrinsic or args.min_confidence != 0
                or args.registration not in (None, "gravity") or args.workcell_center):
            parser.error("episode, camera calibration and confidence options apply to --shard")
        targets = load_points(args.points)
    if args.workspace_offset is not None:
        if args.command == "groot2" and targets.metadata.get("registration") == "recording_world_to_workcell":
            targets = translate_recording(targets, args.workspace_offset)
            targets.metadata["explicit_recording_offset_m"] = args.workspace_offset
        else:
            targets = place_workspace(targets, args.workspace_offset)
    prior = arm_prior(args.prior, args.prior_model, targets, rig) if args.prior else None
    if args.prior:
        targets.metadata = {**targets.metadata, "arm_prior": str(args.prior.resolve()),
                            "arm_prior_model": str(args.prior_model.resolve())}
    start = time.perf_counter()
    if args.command == "groot2":
        from .groot2 import run_groot2
        local_dex = paths.DEX_RETARGET
        dex_root = args.dex_root or (local_dex if local_dex.is_dir() else None)
        report = run_groot2(rig, targets, args.out, neck_urdf=urdf, neck_limits_rad=neck_limits,
                            neck_limit_origins=neck_origins, dex_root=dex_root, prior=prior,
                            arm_slew=args.arm_slew_rad_s, waist_range=args.waist_range_deg,
                            waist_speed=args.waist_speed_deg_s, p95_limit=args.train_p95_mm,
                            max_limit=args.train_max_mm, collision_limit=args.train_torso_max_mm,
                            placement_view_deg=args.placement_view_p95_deg, root_lift_m=args.root_lift_m,
                            fixed_workcell=args.fixed_workcell or args.workcell_center is not None or args.workspace_offset is not None)
        print(f"{report['frames']} frames, {report['valid_hand_frames']} observed hand-frames, "
              f"training eligible={report['training_gate']['eligible']}, {time.perf_counter()-start:.1f} s")
        return
    report = run(rig, targets, args.out, prior, args.dex_root, args.arm_slew_rad_s,
                 args.waist_range_deg, args.waist_speed_deg_s, args.train_p95_mm, args.train_max_mm,
                 args.train_torso_max_mm)
    print(f"{report['frames']} frames, {report['valid_hand_frames']} observed hand-frames, "
          f"{time.perf_counter()-start:.1f} s for all methods and FK replay")
    for method, result in report["methods"].items():
        print(method, "index mm", result["pooled"]["index_mm"],
              "fixed-coordinate drift", result["frozen_qpos_max_abs"])


if __name__ == "__main__":
    main()
