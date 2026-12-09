"""Human-1M → Tiangong v0.1, with fixed-stance segments and camera-relative supervision."""
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from .. import paths
from .balance import balance_qpos
from .camera_chain import (CameraChain, LEAN_WEIGHT, POSITION_WEIGHT, ROLL_WEIGHT, YAW_WEIGHT, SMOOTH_TIME_S,
                           WAIST_RANGE, WAIST_ACCEL_DEG_S2)
from .groot2 import fit_hands
from .continuous_arms import solve as solve_continuous_arms
from .head import DEFAULT_NECK_URDF, HEAD_PITCH_POSITIVE, NECK, articulated_model, head_settings
from .joint_rates import FINGER_URDF, finger_speeds, rated_speeds
from .motion_limits import PROFILE, bounded_motion
from .inputs import Targets, hands_in_world
from .pipeline import Rig, WAIST_AXES, save
from .segments import MOTION_LIMITS, gravity_check, motion_check, read_episode, stance_segments
from .training import V01_REASONS, file_digest, v01_gate
from .v01_metrics import distribution, replay
from .video_clock import episode_clock


FORMAT = "human1m_tiangong_v01"
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def file_hash(path):
    with Path(path).open("rb") as f:
        return file_digest(f)


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@contextmanager
def output_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/".v01.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def interval(rec, a, b):
    times = (rec.timestamp_ns-rec.timestamp_ns[0])*1e-9
    end = times[b] if b < len(times) else times[-1]+1./rec.meta["fps"]
    return dict(start_frame=int(rec.frame_index[a]), end_frame_exclusive=int(rec.frame_index[b-1])+1,
                start_s=float(times[a]), end_s_exclusive=float(end), frames=int(b-a))


def rejected_intervals(rec, reason):
    edges = np.r_[0, np.flatnonzero(reason[1:] != reason[:-1])+1, len(reason)]
    return [dict(**interval(rec, a, b), reason=str(reason[a])) for a,b in zip(edges[:-1], edges[1:]) if reason[a]]


def configuration(base, args, dex, threads):
    root = Path(__file__).resolve().parent
    urdf, bounds, origins = head_settings(args.robot_head, args.neck_urdf, args.head_pitch_range_deg)
    waist, arm = rated_speeds()
    cfg = dict(neck_urdf=str(urdf), neck_urdf_sha256=file_hash(urdf), robot_head_sha256=file_hash(args.robot_head),
               neck_limit_override_deg={k: np.degrees(v).tolist() for k,v in bounds.items()},
               source_model_sha256=base.model_hash, stance_sha256=hashlib.sha256(base.stance.tobytes()).hexdigest(),
               waist_range_deg=WAIST_RANGE, waist_speed_deg_s=np.degrees(waist).tolist(), arm_speed_rad_s=arm.tolist(),
               velocity_source=str(DEFAULT_NECK_URDF), velocity_source_sha256=file_hash(DEFAULT_NECK_URDF),
               waist_accel_deg_s2=WAIST_ACCEL_DEG_S2, waist_accel_source="r3.1 numerical envelope; hardware rated acceleration unavailable",
               camera_residual_scales=dict(orientation=1., position=POSITION_WEIGHT, lean=LEAN_WEIGHT, roll=ROLL_WEIGHT, yaw=YAW_WEIGHT),
               camera_smoothing_s=SMOOTH_TIME_S, motion_limits=MOTION_LIMITS, motion_scope="stance_segment",
               tip_p95_mm=5., frame_tip_mm=20., orientation_deg=5., drift_mm=50., collision_mm=5.,
               arm_backend="EVT2 SEW" if dex else "numerical", whole_episode=args.whole_episode)
    if dex:
        cfg["sew_code_hashes"] = {p: file_hash(dex/"general_motion_retargeting"/p)
                                  for p in ("evt2_sew_ik.py", "stereo_sew.py")}
    version = "v0.1-r3.3"
    acceleration = getattr(args, "arm_acceleration_rad_s2", None)
    if acceleration is not None:
        if not np.isfinite(acceleration) or acceleration <= 0.:
            raise ValueError("arm acceleration must be positive and finite")
        version = "v0.1-r4"
        cfg.update(motion_profile=PROFILE, arm_acceleration_rad_s2=acceleration, control_hz=50,
                   finger_speed_rad_s=finger_speeds().tolist(), finger_velocity_source_sha256=file_hash(FINGER_URDF),
                   tip_acceptance="more_than_half_observed_within_10mm", tip_outlier_mm=20.)
        del cfg["tip_p95_mm"], cfg["frame_tip_mm"]
    return cfg, dict(config_sha256=json_hash(cfg), code_version=json_hash({p.name:file_hash(p) for p in sorted(root.glob("*.py"))}),
                     spec_version=version, thread_settings=threads), urdf, bounds, origins


def solve_segment(rec, a, b, chain, dex, folder, common, *, video_clock=None):
    start = perf_counter()
    sl = slice(a,b)
    clock, frames = rec.timestamp_ns[sl], rec.frame_index[sl]
    times = (clock-clock[0])*1e-9
    k, valid = rec.hands[sl], rec.valid[sl]
    g, human, body, camera = chain.track(rec.rotation[sl], rec.position[sl], times, k, valid)
    goals = hands_in_world(k, camera[:, :3, :3], camera[:, :3, 3])
    targets = Targets(goals, valid.copy(), clock, frames, rec.meta["episode_id"], {})
    s2 = perf_counter()
    # Hand shape depends only on relative finger geometry. Fit on the original optical
    # coordinates to avoid injecting camera IK roundoff into the hand optimizer.
    hand_targets = Targets(k, targets.valid, clock, frames, rec.meta["episode_id"], {})
    hand, optical_rotations, _, _, _ = fit_hands(chain.rig, hand_targets)
    rotations = camera[:,None,:3,:3] @ optical_rotations
    hand[:, chain.q] = body[:, chain.q]
    hand_end = perf_counter()
    sew = np.full((b-a,2), "unobserved", dtype="U40")
    q, jump, before_retry = solve_continuous_arms(chain.rig,targets,hand,rotations,dex,times,
                                                   chain.chest,chain.arm_rates,sew)
    fixed = np.setdiff1d(np.arange(chain.rig.model.nq), np.concatenate([l.arm_q for l in chain.rig.limbs]))
    np.testing.assert_array_equal(q[:, fixed], hand[:, fixed])
    temporal_metrics, temporal_info = {}, {}
    profile = common.get("motion_profile")
    if profile == PROFILE:
        q, temporal_metrics, control_peak = bounded_motion(
            chain.rig, q, clock, chain.arm_rates, common["finger_speed_rad_s"], common["arm_acceleration_rad_s2"])
        temporal_metrics["joint_jump_before_dynamics"] = jump
        temporal_info["control_arm_acceleration_peak_rad_s2"] = control_peak
    arms_end = perf_counter()
    q, _, balance_info = balance_qpos(chain.rig.model, q)
    robot, tips, metrics = replay(chain, q, human, k, valid, targets.valid, goals, sew, times)
    if profile == PROFILE:
        jump = (metrics["arm_speed_ratio"] > .5+1.e-7).any(axis=(1,2))
    metrics.update(joint_jump=jump,jump_before_retry=before_retry, **temporal_metrics)
    np.testing.assert_allclose(camera, robot, rtol=0., atol=1e-12)
    human_ok, robot_ok, reasons, gate = v01_gate(valid, targets.valid, np.isfinite(human).all(axis=(1,2)), metrics,
                                                 motion_profile=profile)
    gate["usable_fraction_of_raw"] = gate["usable_frames"]/len(rec.frame_index)
    diagnostic = common["diagnostic_only"]
    diagnostic_fields = {"diagnostic_frame_ok": robot_ok.copy()} if diagnostic else {}
    if diagnostic:
        robot_ok = np.zeros_like(robot_ok)
    summary = {key: distribution(v) for key,v in metrics.items() if v.dtype.kind == "f"}
    arc = folder/f"frames_{frames[0]:06d}_{frames[-1]+1:06d}.npz"
    span = interval(rec, a, b)
    video_meta,video_arrays = video_clock.segment(frames) if video_clock is not None else (
        dict(video_clock="requires_local_source", source_first_frame=int(rec.frame_index[0])),{})
    meta = dict(**rec.meta, **common, **span, **video_meta, input_segment_sha256=targets.fingerprint(),
                G_convention="registered_world_from_recording", end_frame_convention="exclusive",
                segment_p95_ok=gate["segment_p95_ok"], reason_bits=V01_REASONS,
                neck_joint_order=list(NECK), head_pitch_positive=HEAD_PITCH_POSITIVE)
    rig = chain.rig
    save(arc, qpos=q, joint_names=rig.joint_names, action_qpos_rad=q[:,rig.action_q], action_joint_names=rig.action_names,
         head_qpos_rad=q[:,chain.q[-2:]], head_joint_names=NECK, G=g, robot_camera_world=robot, human_camera_world=human,
         hands_human_camera=k, hands_valid=valid, hands_fit_valid=targets.valid, tips_robot_camera=tips,
         human_action_ok=human_ok, robot_action_ok=robot_ok, reasons=reasons, timestamp_ns=clock, frame_index=frames,
         model_xml_sha256=rig.model_hash, targets_sha256=targets.fingerprint(), metrics=list(metrics),
         metadata_json=json.dumps(meta, ensure_ascii=False, allow_nan=False), **video_arrays, **diagnostic_fields,
         **{"metric_"+k:v for k,v in metrics.items()})
    finished = perf_counter()
    return dict(**span, **video_meta, **temporal_info, archive=arc.relative_to(folder.parent).as_posix(), archive_sha256=file_hash(arc),
                targets_sha256=targets.fingerprint(), **{"diagnostic_gate" if diagnostic else "training_gate": gate},
                metrics=summary,
                sew_status=dict(Counter(sew.ravel().tolist())), min_com_margin_mm=float(metrics["com_margin_mm"].min()),
                stage_seconds=dict(camera_and_targets=s2-start, hands=hand_end-s2, arms=arms_end-hand_end,
                                   replay_and_save=finished-arms_end))


def run_v01(args, *, recording=None, video_clock=None):
    start = perf_counter()
    rec = recording if recording is not None else read_episode(args.shard, args.episode)
    if recording is not None and (rec.meta["shard"] != str(Path(args.shard).resolve())
                                  or rec.meta["episode_index"] != args.episode):
        raise ValueError("transported recording differs from the requested source episode")
    folder = args.out.resolve()
    with output_lock(folder):
        existing = folder/"segments.json"
        if existing.is_file():
            previous = json.loads(existing.read_text())
            if ((previous["source"]["shard"], previous["source"]["episode_index"]) != (rec.meta["shard"], args.episode)
                    or previous.get("diagnostic_only",False) != args.diagnostic_only):
                raise ValueError("choose a separate output directory for each source and diagnostic mode")
        gravity = gravity_check(rec)
        motion = motion_check(rec, 0, len(rec.frame_index))
        s0 = perf_counter()
        spans, reasons = stance_segments(rec, args.whole_episode)
        candidates = [dict(**interval(rec,a,b), motion=motion_check(rec,a,b)) for a,b in spans]
        stance_rejected = rejected_intervals(rec, reasons)
        failures = [] if gravity is not None and gravity >= .2 else ["gravity"]
        kept = []
        for (a,b), candidate in zip(spans,candidates):
            if candidate["motion"]["failed"] and not args.diagnostic_only:
                reasons[a:b] = "segment_motion"
            else:
                kept.append((a,b))
        spans = kept
        if failures:
            spans = []
            reasons[:] = "s0_rejected"
        s1 = perf_counter()
        base = Rig(args.model, args.stance, waist_axes=WAIST_AXES)
        dex = args.dex_root
        if dex is None:
            local = paths.DEX_RETARGET
            dex = local if (local/"general_motion_retargeting/evt2_sew_ik.py").is_file() else None
        threads = {k:os.environ.get(k) for k in THREAD_VARS}
        cfg, common, urdf, bounds, origins = configuration(base, args, dex, threads)
        common.update(format=FORMAT, input_sha256=rec.fingerprint(), diagnostic_only=args.diagnostic_only,
                      worker_count=int(os.environ.get("RETARGET_WORKERS", 1)))
        if cfg.get("motion_profile"):
            common.update({k:cfg[k] for k in ("motion_profile", "finger_speed_rad_s", "arm_acceleration_rad_s2")})
        run_id = json_hash(common)[:20]
        data_dir = folder/run_id
        data_dir.mkdir(exist_ok=True)
        segments = []
        model_info = {}
        if spans:
            clock = video_clock
            if clock is None and Path(rec.meta["head_video"]["path"]).is_file():
                clock = episode_clock(rec.meta,rec.frame_index[0])
            rig, neck_speed = articulated_model(base, urdf, data_dir/"robot_head.xml", root_lift_m=0., neck_limits_rad=bounds)
            chain = CameraChain(rig, neck_speed)
            model_info = dict(model=(data_dir/"robot_head.xml").relative_to(folder).as_posix(), model_sha256=rig.model_hash,
                              stance=rig.stance_name, chain_speed_deg_s=np.degrees(chain.speeds).tolist(),
                              chain_smoothing_accel_bound_deg_s2=np.degrees(chain.accelerations).tolist(),
                              velocity_source=cfg["velocity_source"], velocity_source_sha256=cfg["velocity_source_sha256"],
                              waist_accel_source=cfg["waist_accel_source"], arm_speed_rad_s=cfg["arm_speed_rad_s"],
                              neck_limits_origin=origins, chain_limits_deg=np.degrees(chain.bounds).tolist())
            setup = perf_counter()
            for a,b in spans:
                segments.append(solve_segment(rec, a, b, chain, dex, data_dir, {**common, **model_info},video_clock=clock))
        else:
            setup = perf_counter()
        evaluated = sum(s["frames"] for s in segments)
        retained = 0 if args.diagnostic_only else evaluated
        usable = sum(s["training_gate"]["usable_frames"] for s in segments if "training_gate" in s)
        report = dict(**common, **model_info, source=rec.meta, configuration=cfg, gravity_median=gravity, motion=motion,
                      s0_failures=failures, stance_candidates=candidates, stance_rejected=stance_rejected,
                      evaluated_frames=evaluated, segments=segments, rejected=rejected_intervals(rec, reasons),
                      reason_bits=V01_REASONS, retained_frames=retained, usable_frames=usable,
                      usable_fraction_of_retained=usable/retained if retained else None,
                      usable_fraction_of_raw=usable/len(rec.frame_index), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      stage_seconds=dict(read_and_s0=s0-start, stance=s1-s0, setup=setup-s1, total=perf_counter()-start))
        save(existing, **report)
    return report
