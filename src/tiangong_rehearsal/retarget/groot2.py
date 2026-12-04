"""Index-anchored, hand-first retargeting for the Tiangong 3 and coupled Revo2 hands."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .fingertips import refine_fingertips
from .head import (HEAD_PITCH_POSITIVE, NECK, articulated_model, calibrated_head_pose, camera_alignment, camera_path,
                   desired_neck, hand_view_errors, neck_metadata, optical_errors, recorded_camera)
from .head_hands import CameraTask, fingertip_rays, fit_head_waist, index_reach_lower_bound, workcell_translation
from .head_waist import bounded_neck_fit, two_way_track
from .inputs import translate_recording, translated_metadata
from .kinematics import SIDES, fk, unit
from .pipeline import measure, save, stats
from .posture import ArmHandIK
from .self_collision import resolve_self_contacts
from .training import tracking_gate, validate_limits
from .temporal import reproject_smooth_arms, smooth_arms, smooth_hand_path, temporal_diagnostics
from .tip_projection import project_fingertips
from .support import FLOOR, optimal_lift, sole_heights


PINCH_SPAN_WEIGHT = 8.


class IndexArmIK(ArmHandIK):
    # Distances in metres. Index and thumb weights apply to absolute position.
    index_weight = 9.
    thumb_weight = 8.5
    palm_weight = 0.105 / np.sqrt(2.)
    wrist_weight = 0.45
    # Prefer the neighbouring IK solution when redundant joints permit similar fingertip fits.
    posture_weight = 0.045

    def __init__(self, rig, side):
        super().__init__(rig, side, inferred_elbow_weight=0.14, lock_hand=True)

    def set_frame(self, pose, points):
        super().set_frame(pose, points)
        thumb, index = self.data.site_xpos[self.limb.tips[:2]]
        base = self.data.xmat[self.limb.base].reshape(3, 3)
        self.rotation = pinch_rotation(self.rotation, base.T @ (thumb-index), points[4]-points[8])


def pinch_rotation(rotation, local_vector, world_vector):
    """Rotate the fitted pinch toward the observed one while retaining a palm orientation prior."""
    a, b = rotation @ local_vector, world_vector
    cross = np.cross(a, b)
    length = np.linalg.norm(cross)
    if length < 1e-12:
        return rotation
    # Exact one-axis minimum of squared pinch-vector error plus a chordal palm prior.
    # A 40 mm lever sets the palm prior; a short, nearly closed pinch has little
    # orientation leverage. Limit the correction of the requested palm pose.
    theta = min(np.arctan2(length, a @ b + 0.040**2), np.deg2rad(20.))
    return Rotation.from_rotvec(theta*cross/length).as_matrix() @ rotation


def clear_finger_pads(rig, side, data, desired, previous, pinch=None, directions=None):
    """Allow pads to touch. Fit conflicting shapes against their actual MJCF collision meshes."""
    limb = rig.limbs[side]
    def set_shape(x):
        limb.set_motors(data, x)
        fk(rig.model, data)

    def contacts(x):
        set_shape(x)
        mj.mj_collision(rig.model, data)
        rows = rig.clearance.hand_contact_rows(data, side)
        return -data.contact.dist[rows].min(initial=0.), set(map(tuple, data.contact.geom[rows]))

    tolerance = 0.0004
    depth, active = contacts(desired)
    if depth <= tolerance:
        return desired
    base = data.xmat[limb.base].reshape(3, 3).copy()
    def shape_error(x):
        if pinch is None:
            return 0.05*(x-desired)
        return limb.hand_residual(data, base, pinch, directions, previous, PINCH_SPAN_WEIGHT)

    def objective(x):
        set_shape(x)
        distances = [mj.mj_geomDistance(rig.model, data, a, b, 0.002, None) for a, b in pairs]
        return np.r_[shape_error(x), 100.*np.minimum(distances, 0.)]

    candidate = desired
    for _ in range(3):
        pairs = sorted(active)
        result = least_squares(objective, candidate, method="dogbox", bounds=limb.motor_limits,
                               max_nfev=30, ftol=1e-6, xtol=1e-6, gtol=1e-8)
        candidate = result.x
        depth, found = contacts(candidate)
        if depth <= tolerance:
            return candidate
        if found.issubset(active):
            break
        active.update(found)
    # A local solution may be on the wrong side of intersecting pads. Approach it
    # from verified open / previous shapes, replaying each trial with all contacts.
    best = None
    best_cost = np.inf
    for start in (previous, rig.stance[limb.motor_q]):
        if contacts(start)[0] > tolerance:
            continue
        safe, colliding = start, candidate
        for _ in range(14):
            trial = (safe+colliding)*0.5
            if contacts(trial)[0] <= tolerance:
                safe = trial
            else:
                colliding = trial
        set_shape(safe)
        score = np.linalg.norm(shape_error(safe))
        if score < best_cost:
            best_cost, best = score, safe
    chosen = candidate if best is None else best
    set_shape(chosen)
    return chosen


def fit_hands(rig, targets):
    """Fit each hand in its own palm frame. Fill only unobserved motor commands across gaps."""
    data = rig.data()
    n = len(targets.points)
    poses = np.tile(rig.stance, (n, 1))
    rotations = np.full((n, 2, 3, 3), np.nan)
    wrist_goals = np.full((n, 2, 3), np.nan)
    bone_errors = np.full((n, 2, 2, 5), np.nan)
    span_errors = np.full((n, 2), np.nan)
    times = (targets.timestamp_ns-targets.timestamp_ns[0])*1e-9
    for s, limb in enumerate(rig.limbs):
        wrist = rig.model.body(f"wrist_pitch_{limb.side[0]}_link").id
        for t in np.flatnonzero(targets.valid[:, s]):
            points = targets.points[t, s]
            try:
                palm, pinch, directions = limb.hand_target(points)
            except ValueError:
                targets.valid[t, s] = False
                continue
            previous = data.qpos[limb.motor_q].copy()
            motors = limb.fit_hand(data, pinch, directions, pinch_span_weight=PINCH_SPAN_WEIGHT)
            motors = clear_finger_pads(rig, s, data, motors, previous, pinch, directions)
            poses[t, limb.motor_q] = motors
        knots = np.flatnonzero(targets.valid[:, s])
        if len(knots):
            if knots[0] > 0:
                knots = np.r_[0, knots]
            for q in limb.motor_q:
                poses[:, q] = np.interp(times, times[knots], poses[knots, q])
            smooth_hand_path(rig, s, targets, poses, times)
            for q in limb.motor_q:
                poses[:, q] = np.interp(times, times[knots], poses[knots, q])
            for t in np.flatnonzero(~targets.valid[:, s]):
                previous = poses[max(t-1, 0), limb.motor_q]
                poses[t, limb.motor_q] = clear_finger_pads(rig, s, data, poses[t, limb.motor_q], previous)
        for q, j, ratio in limb.followers:
            poses[:, q] = ratio*poses[:, limb.motor_q[j]]
        for t in np.flatnonzero(targets.valid[:, s]):
            points = targets.points[t, s]
            palm, pinch, directions = limb.hand_target(points)
            limb.set_motors(data, poses[t, limb.motor_q])
            fk(rig.model, data)
            base = data.xmat[limb.base].reshape(3, 3)
            tips = data.site_xpos[limb.tips]
            local = base.T @ (tips[0]-tips[1])
            rotation = pinch_rotation(palm, local, points[4]-points[8])
            rotations[t, s] = rotation
            wrist_goals[t, s] = points[8] + rotation @ base.T @ (data.xpos[wrist]-tips[1])
            span_errors[t, s] = 1000.*abs(np.linalg.norm(local)-np.linalg.norm(pinch))
            bones = np.vstack((data.xpos[limb.dist]-data.xpos[limb.prox], tips-data.xpos[limb.dist]))
            dots = np.sum((unit(bones) @ base)*directions, axis=1)
            bone_errors[t, s] = np.rad2deg(np.arccos(np.clip(dots, -1., 1.))).reshape(2, 5)
    return poses, rotations, wrist_goals, span_errors, bone_errors


def plan_waist(rig, poses, wrist_goals, observed, times, limits, speeds, preferred):
    """Place both shoulders for the fitted hand targets on one shared, rate-limited torso."""
    data = rig.data()
    shoulder_ids = [rig.model.body(f"shoulder_roll_{s[0]}_link").id for s in SIDES]
    wrist_ids = [rig.model.body(f"wrist_pitch_{s[0]}_link").id for s in SIDES]
    reach = []
    for s, limb in enumerate(rig.limbs):
        elbow = data.xpos[limb.elbow]
        reach.append(np.linalg.norm(elbow-data.xpos[shoulder_ids[s]]) +
                     np.linalg.norm(elbow-data.xpos[wrist_ids[s]]))
    axes = [np.linspace(lo, hi, max(1, int(np.ceil((hi-lo)/np.deg2rad(3.)))+1)) for lo, hi in limits]
    angles = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(axes))
    shoulders = np.empty((len(angles), 2, 3))
    for i, q in enumerate(angles):
        data.qpos[rig.waist_q] = q
        mj.mj_kinematics(rig.model, data)
        shoulders[i] = data.xpos[shoulder_ids]
    # Keep a little elbow bend at the reach boundary. The grid proposes posture only.
    # Both final fingertip errors are always evaluated against the original coordinates.
    desired = preferred.copy()
    goal_index = np.zeros(len(times), dtype=int)
    visible_frames = np.flatnonzero(observed.any(axis=1))
    reach = np.asarray(reach)
    weights = [0.055 if axis == "yaw" else 0.075 for axis in rig.waist_axes]
    for t in visible_frames:
        sides = observed[t]
        distance = np.linalg.norm(wrist_goals[t, sides] - shoulders[:, sides], axis=-1)
        excess = np.maximum(0., distance-0.94*reach[sides])
        cost = np.sum(excess**2, axis=1) + np.sum(((angles-preferred[t])*weights)**2, axis=1)
        goal_index[t] = np.argmin(cost)
        desired[t] = angles[goal_index[t]]
    track = two_way_track(desired, np.ones(len(times), bool), times, limits, speeds)
    # Smoothing a brief reach peak can leave a fingertip centimetres short. Reserve
    # the required turn in both directions on the episode clock, hardest reaches first.
    low = np.broadcast_to(limits[:, 0], track.shape).copy()
    high = np.broadcast_to(limits[:, 1], track.shape).copy()
    # Ordinary elbow bend is a preference. Reserve a turn only for a wrist outside
    # the full extension envelope of the smoothed trajectory.
    priority = np.zeros(len(times))
    for t in visible_frames:
        near = np.argmin(np.sum((angles-track[t])**2, axis=1))
        sides = observed[t]
        distance = np.linalg.norm(shoulders[[near, goal_index[t]]][:, sides]-wrist_goals[t, sides], axis=-1)
        current, reachable = np.maximum(0., distance-reach[sides]).max(axis=1)
        priority[t] = current-reachable
    anchors = np.flatnonzero(priority > 0.003)
    for t in anchors[np.argsort(-priority[anchors], kind="stable")]:
        goal = np.clip(desired[t], low[t], high[t])
        span = np.abs(times-times[t])[:, None]*speeds
        low = np.maximum(low, goal-span)
        high = np.minimum(high, goal+span)
    poses[:, rig.waist_q] = np.clip(track, low, high)


def geometric_seed(rig, targets, poses, rotations, dex_root, prior, frame_status=None):
    """Convert the fitted index site into a TCP goal and choose a geometric arm branch."""
    dex = None
    if dex_root is not None:
        from .dex import DexArms
        dex = DexArms(dex_root, rig)
    seed = poses.copy()
    state, reference = rig.data(), rig.data()
    status = Counter()
    for s, limb in enumerate(rig.limbs):
        last = None
        for t in np.flatnonzero(targets.valid[:, s]):
            point = targets.points[t, s, 8]
            rotation = rotations[t, s]
            reference.qpos[:] = poses[t]
            if prior is not None:
                reference.qpos[limb.arm_q] = prior[t, limb.arm_q]
            elif last is not None:
                reference.qpos[limb.arm_q] = seed[last, limb.arm_q]
            fk(rig.model, reference)
            elbow = None if targets.elbows is None else targets.elbows[t, s]
            if elbow is not None and not np.isfinite(elbow).all():
                elbow = None
            state.qpos[:] = reference.qpos
            if dex is None:
                limb.solve_arm(state, point, rotation, "index", elbow_prior=elbow)
                code = "numerical"
            else:
                code = dex.solve(rig, state, s, point, rotation, "index", None, elbow, reference)
                status[code] += 1
            if frame_status is not None:
                frame_status[t, s] = code
            seed[t, limb.arm_q] = state.qpos[limb.arm_q]
            last = t
    return seed, dict(status)


def solve_arms(rig, targets, hand, rotations, dex_root, prior, arm_slew, times, camera_task, *, fixed_camera=False,
               frame_status=None):
    if fixed_camera and camera_task is not None:
        raise ValueError("fixed-camera arm IK requires an already solved camera pose")
    geometric, statuses = geometric_seed(rig, targets, hand, rotations, dex_root, prior, frame_status)
    reference = hand.copy()
    for s, limb in enumerate(rig.limbs):
        observed = targets.valid[:, s]
        reference[np.ix_(observed, limb.arm_q)] = geometric[np.ix_(observed, limb.arm_q)]
    solvers = [IndexArmIK(rig, s) for s in range(2)]
    refine_tips = camera_task is not None or fixed_camera
    if refine_tips:
        for solver in solvers:
            solver.index_weight = solver.thumb_weight = 12.
            if fixed_camera:
                solver.palm_weight = .035 / np.sqrt(2.)
    trajectory = refine_fingertips(rig, targets, reference, prior, arm_slew, solvers=solvers,
                                   elbow_reference=targets.elbows)
    trajectory = resolve_self_contacts(rig, targets, trajectory, arm_slew, lock_hand=True)
    trajectory = smooth_arms(rig, targets, trajectory, times, arm_slew, camera_task)
    if refine_tips:
        trajectory = reproject_smooth_arms(rig, targets, trajectory, times, arm_slew)
    trajectory = resolve_self_contacts(rig, targets, trajectory, arm_slew, lock_hand=True)
    if refine_tips:
        trajectory = project_fingertips(rig, targets, trajectory, times, arm_slew)
    return trajectory, statuses


def run_groot2(base, targets, out, *, neck_urdf, dex_root=None, prior=None, arm_slew=12.,
               waist_range=(45., 15.), waist_speed=(30., 15.), p95_limit=5., max_limit=20., collision_limit=5.,
               fixed_workcell=False, placement_view_deg=10., root_lift_m="auto", neck_limits_rad=None,
               neck_limit_origins=None):
    """Retarget a complete synchronized recording with one geometry objective across tasks."""
    automatic_lift = root_lift_m == "auto"
    if not automatic_lift:
        root_lift_m = float(root_lift_m)
        if not np.isfinite(root_lift_m) or root_lift_m < 0.:
            raise ValueError("root lift must be auto or a nonnegative height in metres")
    validate_limits(p95_limit, max_limit, collision_limit)
    if not np.isfinite(placement_view_deg) or not 0. <= placement_view_deg <= 180.:
        raise ValueError("the placement view angle must be in [0, 180] degrees")
    base, waist_limits, speed = base.waist_configuration(waist_range, waist_speed)
    if not np.isfinite(arm_slew) or arm_slew <= 0:
        raise ValueError("arm speed must be positive and finite")
    targets = replace(targets, valid=targets.valid.copy())
    input_count = int(targets.valid.sum())
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rig, head_speed = articulated_model(base, Path(neck_urdf), out/"robot_head.xml", root_lift_m=0.,
                                        neck_limits_rad=neck_limits_rad)
    head_speed = np.minimum(head_speed, np.deg2rad([90., 60.]))
    neck_ids = [rig.model.joint(name).id for name in NECK]
    neck_q = rig.model.jnt_qposadr[neck_ids]
    head_limits = rig.model.jnt_range[neck_ids]
    center = rig.stance[rig.waist_q]
    waist_enabled = np.any(waist_limits != center[:, None], axis=1)
    times = (targets.timestamp_ns-targets.timestamp_ns[0])*1e-9
    hand, rotations, wrists, spans, bones = fit_hands(rig, targets)
    preferred = np.tile(center, (len(times), 1))
    camera = targets.metadata.get("registration") == "recording_world_to_workcell"
    proposal = np.zeros(3)
    automatic = False
    if camera:
        legacy = targets.metadata.get("workspace_total_hand_offset_m", targets.metadata.get("workspace_offset_m"))
        if legacy is not None and "synchronized_hand_offset_m" not in targets.metadata:
            targets.metadata = translated_metadata(targets.metadata, np.asarray(legacy))
            targets.metadata["synchronized_hand_offset_m"] = legacy
        fixed_workcell = fixed_workcell or legacy is not None or bool(targets.metadata.get("explicit_workcell"))
        source_camera, seen, seen_position = recorded_camera(targets)
        mount = targets.metadata["head_from_camera"]
        desired_camera = calibrated_head_pose(source_camera, mount)
        rays = fingertip_rays(targets.points, desired_camera, targets.valid)
        goals = desired_camera[:, :3, 2]
        ideal = desired_neck(rig, hand, goals, seen)
        # Share yaw; use waist pitch when the neck alone cannot look down far enough.
        requested = ideal - np.clip(ideal, head_limits[:, 0]*[.5, 1.], head_limits[:, 1]*[.5, 1.])
        preferred[:, [0, -1]] += requested
        preferred = two_way_track(preferred, seen, times, waist_limits, speed)
    plan_waist(rig, hand, wrists, targets.valid, times, waist_limits, speed, preferred)
    if camera:
        ideal, _, _ = bounded_neck_fit(rig, hand, goals, seen, head_limits)
        hand[:, neck_q] = two_way_track(ideal, seen, times, head_limits, head_speed)
        # Estimate the unknowable recording-to-robot translation once per virtual workcell.
        # Move the entire recording; its two hands relative to its lens are observational data.
        valid_centers = np.isfinite(desired_camera[:, :3, 3]).all(axis=1)
        automatic = not fixed_workcell and valid_centers.any() and "head_hand_registration" not in targets.metadata
        if automatic:
            proposal = workcell_translation(rig, hand, camera_path(rig, hand), desired_camera, targets.points,
                                            rays, wrists, targets.valid, placement_view_deg)
    if prior is not None:
        from .head import copy_body_path
        prior = copy_body_path(base, rig, prior)
    original_digest = targets.fingerprint()

    root = rig.model.joint("floating_base").qposadr.item()

    def solve_at(fraction, active):
        placed, body = targets, hand.copy()
        body[:,root+2] = active.stance[root+2]
        camera_task = None
        fields = dict(camera_valid=np.zeros(len(times), dtype=bool))
        if camera:
            delta = fraction*proposal
            source = source_camera.copy()
            goal = desired_camera.copy()
            moved_wrists = wrists+delta
            if automatic:
                placed = translate_recording(targets, delta)
                source[:, :3, 3] += delta
                goal[:, :3, 3] += delta
            if automatic or active.stance[root+2] != rig.stance[root+2]:
                plan_waist(active, body, moved_wrists, placed.valid, times, waist_limits, speed, preferred)
                ideal, _, _ = bounded_neck_fit(active, body, goals, seen, head_limits)
                body[:, neck_q] = two_way_track(ideal, seen, times, head_limits, head_speed)
            if "head_hand_registration" not in placed.metadata:
                placed = replace(placed, metadata={**placed.metadata, "head_hand_registration": "shared_translation" if automatic else "fixed_workcell",
                                 "head_hand_translation_m": delta.tolist(), "pre_head_hand_targets_sha256": original_digest})
            camera_task = CameraTask(goal, np.vstack((waist_limits, head_limits)), np.r_[speed, head_speed], rays)
            fit_head_waist(active, body, camera_task, moved_wrists, placed, times)
            # Reserve waist turns ahead of brief reaches, then fit the neck on the reserved torso.
            camera_waist = body[:, active.waist_q].copy()
            plan_waist(active, body, moved_wrists, placed.valid, times, waist_limits, speed, camera_waist)
            fit_head_waist(active, body, camera_task, moved_wrists, placed, times, neck_only=True)
            fields.update(camera_valid=seen, human_forward_world=goals, source_camera_world=source,
                          head_target_world=goal, camera_position_valid=seen_position)
        elif active.stance[root+2] != rig.stance[root+2]:
            plan_waist(active, body, wrists, placed.valid, times, waist_limits, speed, preferred)
        path, statuses = solve_arms(active, placed, body, rotations, dex_root, prior, arm_slew, times, camera_task)
        metrics, trace = measure(active, placed, path, waist_enabled, head_enabled=True)
        contact = metrics["arm_torso_contacts"]
        gate = tracking_gate(metrics["by_hand"], p95_limit, max_limit,
                             contact["max_penetration_mm"] if contact["available"] else None, collision_limit,
                             self_depth_mm=metrics["arm_self_contacts"]["max_penetration_mm"],
                             hand_depth_mm=metrics["hand_internal_contacts"]["max_penetration_mm"])
        return gate, placed, path, statuses, metrics, trace, fields

    trials = []
    selected = None
    best_excess = np.inf
    selected_fraction = 1.
    # Retain the largest proposed shift that passes the existing hand and collision gates.
    for fraction in ((1., 0.75, 0.5, 0.25, 0.) if automatic and np.any(proposal) else (1.,)):
        bound = 1000.*index_reach_lower_bound(rig, targets.points, targets.valid, fraction*proposal) if automatic else 0.
        if selected is not None and bound > max_limit:
            trials.append(dict(fraction=fraction, index_reach_lower_bound_mm=bound, skipped="outside arm reach"))
            continue
        candidate = solve_at(fraction, rig)
        gate = candidate[0]
        excess = max((reason.get("value_mm", np.inf) / max(reason.get("limit_mm", 0.), 1e-12)
                      if reason.get("value_mm") is not None else np.inf for reason in gate["reasons"]), default=0.)
        trials.append(dict(fraction=fraction, index_reach_lower_bound_mm=bound, eligible=gate["eligible"]))
        if selected is None or excess < best_excess:
            selected, best_excess, selected_fraction = candidate, excess, fraction
        if gate["eligible"]:
            break
    # The zero-lift pass fixes the recording transform. Subsequent candidates move only the
    # standing robot and its support. The human camera, both hands and all elbows stay in place.
    def support_trial(candidate, active, height):
        gate, placed, path, _, measured, _, fields = candidate
        worst_tip = max((stat["p95"] for side in measured["by_hand"].values()
                         for name,stat in side.items() if name in ("thumb_mm","index_mm") and stat["count"]), default=None)
        trial = dict(lift_m=height, fingertip_p95_mm=worst_tip, hand_eligible=gate["eligible"])
        if camera:
            lens = camera_path(active, path)
            cal = fields["head_target_world"]
            centers = np.linalg.norm(lens[valid_centers,:3,3]-cal[valid_centers,:3,3],axis=1)
            trial["center_mean_mm"] = float(1000.*centers.mean()) if len(centers) else None
            trial["hand_ray_p95_deg"] = hand_view_errors(active, placed, path, lens, fields["source_camera_world"])["p95"]
        return trial

    height = 0.
    zero = support_trial(selected,rig,0.)
    height_trials = [zero]
    if not automatic_lift:
        proposed_height = root_lift_m
    elif camera:
        proposed_height = optimal_lift(camera_path(rig,selected[2]), selected[-1]["head_target_world"])
    else:
        proposed_height = 0.
    if proposed_height > 0.:
        # Keep calibrated workcells usable for exact, user-specified platform heights, too.
        with TemporaryDirectory(dir=out) as temp:
            for ratio in ((1.,0.5,0.25) if automatic_lift else (1.,)):
                h = proposed_height*ratio
                raised, _ = articulated_model(base, Path(neck_urdf), Path(temp)/"candidate.xml", root_lift_m=h,
                                              neck_limits_rad=neck_limits_rad)
                candidate = solve_at(selected_fraction, raised)
                trial = support_trial(candidate, raised, h)
                height_trials.append(trial)
                preserves_view = (not camera or zero["hand_ray_p95_deg"] is None
                                  or zero["hand_ray_p95_deg"] > placement_view_deg
                                  or (trial["hand_ray_p95_deg"] is not None and trial["hand_ray_p95_deg"] <= placement_view_deg))
                if not automatic_lift or ((not zero["hand_eligible"] or trial["hand_eligible"]) and preserves_view
                                          and trial["center_mean_mm"] < zero["center_mean_mm"]):
                    selected, height = candidate, h
                    break
        if height > 0.:
            rig, _ = articulated_model(base, Path(neck_urdf), out/"robot_head.xml", root_lift_m=height,
                                       neck_limits_rad=neck_limits_rad)
    gate, targets, trajectory, statuses, metrics, trace, camera_fields = selected
    motor_cols = np.stack([limb.motor_q for limb in rig.limbs])
    if not np.array_equal(trajectory[:, motor_cols], hand[:, motor_cols]):
        raise RuntimeError("arm or collision solve changed a first-stage hand command")
    for cols, limits, speeds in [(rig.waist_q, waist_limits, speed), (neck_q, head_limits, head_speed)]:
        motion = trajectory[:, cols]
        if (np.any(motion < limits[:, 0]-1e-9) or np.any(motion > limits[:, 1]+1e-9)
                or np.any(np.abs(np.diff(motion, axis=0)) > np.diff(times)[:, None]*speeds+1e-8)):
            raise RuntimeError("waist or neck exceeds joint or speed limits")
    if (not np.isfinite(trajectory).all() or metrics["frozen_qpos_max_abs"] != 0.
            or metrics["max_joint_limit_violation_rad"] > 1e-8 or metrics["max_mimic_error_rad"] > 1e-8
            or (metrics["arm_max_joint_speed_rad_s"]["max"] or 0) > arm_slew+1e-8):
        raise RuntimeError("replayed trajectory violates fixed stance, mimic, joint or arm slew limits")
    if camera:
        source_camera, desired_camera = camera_fields["source_camera_world"], camera_fields["head_target_world"]
        robot_camera = camera_path(rig, trajectory)
        metrics["optical_axis_error_deg"] = stats(optical_errors(robot_camera, goals, seen))
        metrics["camera_alignment"] = camera_alignment(robot_camera, source_camera, seen, seen_position)
        metrics["camera_alignment"]["hand_ray_error_deg"] = hand_view_errors(rig, targets, trajectory, robot_camera, source_camera)
        metrics["head_target_alignment"] = camera_alignment(robot_camera, desired_camera, seen, valid_centers)
        camera_fields["robot_camera_world"] = robot_camera
    metrics["temporal"], sigma = temporal_diagnostics(rig, targets, trajectory)
    metrics.update(hand_stage_pinch_span_mm=stats(spans), hand_stage_motor_drift_rad=0.,
                   hand_stage_bone_direction_deg={side: stats(bones[:, s, :, 1:]) for s, side in enumerate(SIDES)},
                   geometric_solver_status=statuses)
    floor_z = float(rig.model.geom(FLOOR).pos[2])
    soles = sole_heights(rig)
    support = dict(mode="auto" if automatic_lift else "specified", lift_m=height, root_z_m=float(rig.stance[root+2]),
                   floor_z_m=floor_z, sole_gap_mm=(1000.*(soles-floor_z)).tolist(), trials=height_trials)
    digest = targets.fingerprint()
    save(out/"targets.npz", **targets.archive())
    save(out/"groot2.npz", qpos=trajectory, source_id=targets.source_id, timestamp_ns=targets.timestamp_ns,
         frame_index=targets.frame_index, valid=targets.valid, joint_names=rig.joint_names, default_qpos=rig.stance,
         targets_sha256=digest, model_xml_sha256=rig.model_hash, waist_enabled=waist_enabled, head_enabled=True,
         root_lift_m=height, support_plane_z_m=floor_z, standing_root_xyz_wxyz=rig.stance[root:root+7],
         head_joint_names=NECK, head_pitch_positive=HEAD_PITCH_POSITIVE,
         head_qpos_rad=trajectory[:, neck_q], action_joint_names=rig.action_names,
         action_qpos_rad=trajectory[:, rig.action_q], hand_stage_motor_rad=hand[:, motor_cols],
         hand_stage_pinch_span_mm=spans, hand_stage_bone_direction_deg=bones, arm_jacobian_sigma_min=sigma, **camera_fields,
         **{f"fk_{key}": value for key, value in trace.items()})
    report = dict(primary_method="groot2", source_id=targets.source_id, frames=len(times), duration_s=float(times[-1]),
                  valid_hand_frames=int(targets.valid.sum()), degenerate_hand_frames=input_count-int(targets.valid.sum()),
                  targets_sha256=digest, input=targets.metadata, model=str(rig.path), model_xml_sha256=rig.model_hash,
                  source_model=str(base.path), neck_urdf=str(Path(neck_urdf).resolve()), stance=rig.stance_name,
                  waist_axes=list(rig.waist_axes), waist_range_deg=list(waist_range),
                  waist_limits_deg=np.rad2deg(waist_limits).tolist(), waist_speed_deg_s=np.rad2deg(speed).tolist(),
                  arm_slew_rad_s=arm_slew, head_speed_deg_s=np.rad2deg(head_speed).tolist(),
                  dex_root=str(Path(dex_root).resolve()) if dex_root else None,
                  arm_backend="EVT2 SEW seed + bounded arm IK" if dex_root else "bounded numerical arm IK",
                  root_support=support, placement_view_p95_deg=placement_view_deg, placement_trials=trials,
                  methods={"groot2": metrics}, training_gate=gate, **neck_metadata(head_limits, neck_limits_rad, neck_limit_origins))
    save(out/"report.json", **report)
    return report
