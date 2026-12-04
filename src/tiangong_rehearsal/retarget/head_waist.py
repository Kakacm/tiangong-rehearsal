"""Use available waist motion to follow the recorded optical axis while tracking the hands."""
import mujoco as mj
import numpy as np

from .head import (CAMERA, NECK, bounded_track, camera_path, desired_neck, optical_errors,
                   relative_pitch_offset)
from .pipeline import measure, stats
from .posture import refine_posture
from .self_collision import resolve_self_contacts
from .training import tracking_gate


def bounded_neck_fit(rig, body, goals, observed, limits):
    """Grid yaw and solve pitch analytically. The angle gap is at most half a yaw grid step."""
    model, data = rig.model, rig.data()
    joints = [model.joint(name).id for name in NECK]
    cols = model.jnt_qposadr[joints]
    camera = model.body(CAMERA).id
    n = max(1, int(np.ceil(np.ptp(limits[0])/np.deg2rad(0.04))))
    yaw, step = np.linspace(*limits[0], n+1, retstep=True)
    cy, sy = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    mid = limits[1].mean()
    angles = np.full((len(body), 2), np.nan)
    errors = np.full(len(body), np.nan)
    for t in np.flatnonzero(observed):
        data.qpos[:] = body[t]
        data.qpos[cols] = 0.
        mj.mj_kinematics(model, data)
        up, pitch_axis = data.xaxis[joints]
        ray = data.xmat[camera].reshape(3, 3)[:, 2]
        # Undo each candidate yaw on the goal. Its dot product with the pitched
        # neutral ray is C + A cos(pitch) + B sin(pitch).
        g = goals[t]
        local = cy*g - sy*np.cross(up, g) + (1.-cy)*(up @ g)*up
        parallel = (pitch_axis @ ray)*pitch_axis
        a, b = local @ (ray-parallel), local @ np.cross(pitch_axis, ray)
        phase = np.arctan2(b, a)-mid
        pitch = np.clip(mid+np.arctan2(np.sin(phase), np.cos(phase)), *limits[1])
        dots = local @ parallel + a*np.cos(pitch) + b*np.sin(pitch)
        k = np.argmax(dots)
        angles[t] = yaw[k], pitch[k]
        errors[t] = np.rad2deg(np.arccos(np.clip(dots[k], -1., 1.)))
    return angles, errors, np.rad2deg(step)*0.5


def downward_error_bound(rig, goals, observed, neck_limits, waist_limits):
    """Relax yaw, speed and hand constraints to bound the best possible downward elevation."""
    data = rig.data()
    joints = [rig.model.joint(name).id for name in NECK]
    data.qpos[rig.model.jnt_qposadr[joints]] = 0.
    mj.mj_kinematics(rig.model, data)
    up = data.xaxis[rig.waist_joints[0]]
    neck_up, pitch_axis = data.xaxis[joints]
    ray = data.body(CAMERA).xmat.reshape(3, 3)[:, 2]
    # Neck yaw preserves elevation about neck_up. The smallest reachable dot
    # with neck_up follows from the same one-dimensional pitch sinusoid.
    parallel = (pitch_axis @ ray)*pitch_axis
    a, b = -neck_up @ (ray-parallel), -neck_up @ np.cross(pitch_axis, ray)
    lo, hi = neck_limits[1]
    phase = lo + (np.arctan2(b, a)-lo) % (2*np.pi)
    pitch = np.array([lo, hi, np.clip(phase, lo, hi)])
    neck_down = np.arcsin(np.clip(np.max(-neck_up @ parallel + a*np.cos(pitch) + b*np.sin(pitch)), -1., 1.))
    # A conservative tilt bound sums the excursions of non-yaw waist joints.
    tilt = np.arccos(np.clip(up @ neck_up, -1., 1.))
    excursion = np.max(np.abs(waist_limits[1:]-rig.stance[rig.waist_q[1:], None]), axis=1).sum()
    cap = min(np.pi/2, neck_down + tilt + excursion)
    down = np.arcsin(np.clip(-goals[observed] @ up, -1., 1.))
    return dict(max_downward_elevation_deg=float(np.rad2deg(cap)), observed_downward_elevation_deg=stats(np.rad2deg(down)),
                error_lower_bound_deg=stats(np.rad2deg(np.maximum(down-cap, 0.))))


def two_way_track(ideal, valid, times, limits, speeds):
    forward = bounded_track(ideal, valid, times, limits, speeds)
    backward = bounded_track(ideal[::-1], valid[::-1], -times[::-1], limits, speeds)[::-1]
    return (forward+backward)*0.5


def preserve_hand_yaw(proposed, original, neutral, times, speed):
    """Keep turns used by the hand IK and reach them on time from either side."""
    anchors = np.flatnonzero(np.abs(original-neutral) > 1e-7)
    if not len(anchors):
        return proposed
    next_anchor = np.searchsorted(times[anchors], times)
    left = anchors[np.maximum(next_anchor-1, 0)]
    right = anchors[np.minimum(next_anchor, len(anchors)-1)]
    left_span = speed*np.abs(times-times[left])
    right_span = speed*np.abs(times-times[right])
    lo = np.maximum(original[left]-left_span, original[right]-right_span)
    hi = np.minimum(original[left]+left_span, original[right]+right_span)
    return np.clip(proposed, lo, hi)


def preserve_hidden_wrists(rig, targets, original, candidate, times, speed):
    """Use the earlier robot wrist path as a prior only where a human hand is invisible."""
    data, reference = rig.data(), rig.data()
    result = candidate.copy()
    n = len(result)
    for side, limb in enumerate(rig.limbs):
        boundaries = np.flatnonzero(np.diff(np.r_[False, ~targets.valid[:, side], False]))
        for first, end in boundaries.reshape(-1, 2):
            # A leading gap is solved back from the first observation. Inside
            # a gap, each step must also be able to reach the following one.
            order = range(first, end)
            previous = first-1 if first else None
            following = end if end < n else None
            if previous is None and following is not None:
                order = reversed(order)
                previous, following = following, None
            for t in order:
                lo, hi = limb.arm_limits.copy()
                for anchor in (previous, following):
                    if anchor is not None:
                        span = speed*abs(times[t]-times[anchor])
                        q = result[anchor, limb.arm_q]
                        lo, hi = np.maximum(lo, q-span), np.minimum(hi, q+span)
                seed = result[previous if previous is not None else t, limb.arm_q]
                reference.qpos[:] = original[t]
                mj.mj_kinematics(rig.model, reference)
                data.qpos[:] = result[t]
                data.qpos[limb.arm_q] = np.clip(seed, lo, hi)
                limb.solve_arm(data, reference.xpos[limb.base], reference.xmat[limb.base].reshape(3, 3),
                               "wrist", elbow_prior=reference.xpos[limb.elbow], bounds=(lo, hi))
                result[t, limb.arm_q] = data.qpos[limb.arm_q]
                previous = t
    return resolve_self_contacts(rig, targets, result, speed)


def hand_quality(rig, targets, pose, enabled, thresholds):
    metrics, errors = measure(rig, targets, pose, enabled, head_enabled=True)
    torso = metrics["arm_torso_contacts"]
    gate = tracking_gate(metrics["by_hand"], thresholds.get("p95_limit_mm", 5.), thresholds.get("max_limit_mm", 20.),
                         torso["max_penetration_mm"] if torso["available"] else None,
                         thresholds.get("torso_limit_mm"), self_depth_mm=metrics["arm_self_contacts"]["max_penetration_mm"])
    return metrics, errors, gate


def coordinated_poses(rig, targets, body, original_absolute, ideal, goals, valid, times,
                      neck_limits, neck_speeds, enabled, run):
    center = rig.stance[rig.waist_q]
    _, waist_limits, waist_speeds = rig.waist_configuration(run["waist_range_deg"], run["waist_speed_deg_s"])
    waist_limits[~enabled] = center[~enabled, None]
    original = body[:, rig.waist_q]
    neck = [rig.model.joint(name).qposadr.item() for name in NECK]
    _, fixed_errors, grid_tol = bounded_neck_fit(rig, body, goals, valid, neck_limits)
    ceiling = downward_error_bound(rig, goals, valid, neck_limits, waist_limits)
    reference_error = np.nanmean(optical_errors(camera_path(rig, original_absolute), goals, valid))
    thresholds = run.get("training_gate", {})
    # When the torso moves, give measured wrists precedence over an inferred
    # elbow-down posture. Measured elbows retain the full ArmHandIK weight.
    inferred_elbow_weight = 0.15
    attempts = []
    pose, chosen = original_absolute, "original_body"
    raw, fitted = ideal, original_absolute[:, neck]
    last_waists = [original]
    # First share turns with the neck. If a whole-episode hand check fails,
    # progressively give yaw back to the original hand trajectory.
    for label, yaw_share, pitch_share in (("shared_yaw_pitch", 0.5, 1.), ("neck_yaw_overflow", 1., 1.),
                                          ("pitch_only", None, 1.), ("half_pitch", None, 0.5)):
        requested = original.copy()
        requested[:, -1] += pitch_share*(ideal[:, 1] - np.clip(ideal[:, 1], *neck_limits[1]))
        if yaw_share is not None:
            requested[:, 0] += ideal[:, 0] - np.clip(ideal[:, 0], *(yaw_share*neck_limits[0]))
        waist = two_way_track(requested, valid, times, waist_limits, waist_speeds)
        if yaw_share is None:
            waist[:, 0] = original[:, 0]
        else:
            waist[:, 0] = preserve_hand_yaw(waist[:, 0], original[:, 0], center[0], times, waist_speeds[0])
        if any(np.allclose(waist, previous, atol=1e-9, rtol=0.) for previous in last_waists):
            continue
        last_waists.append(waist)
        moved = body.copy()
        moved[:, rig.waist_q] = waist
        best, _, _ = bounded_neck_fit(rig, moved, goals, valid, neck_limits)
        track = two_way_track(best, valid, times, neck_limits, neck_speeds)
        moved[:, neck] = track
        error = float(np.nanmean(optical_errors(camera_path(rig, moved), goals, valid)))
        attempt = dict(plan=label, mean_optical_axis_error_deg=error)
        attempts.append(attempt)
        if error >= reference_error:
            continue
        candidate = refine_posture(rig, targets, moved, moved, body, run["arm_slew_rad_s"],
                                   inferred_elbow_weight=inferred_elbow_weight)
        if not targets.valid.all():
            candidate = preserve_hidden_wrists(rig, targets, body, candidate, times, run["arm_slew_rad_s"])
        metrics, frame_errors, gate = hand_quality(rig, targets, candidate, enabled, thresholds)
        attempt["training_gate"] = gate
        if gate["eligible"]:
            pose, chosen, fitted = candidate, label, track
            raw = desired_neck(rig, pose, goals, valid)
            break
    else:
        metrics, frame_errors, gate = hand_quality(rig, targets, pose, enabled, thresholds)

    # Preserve more nodding by blending the feasible absolute and relative pitch
    # trajectories. Both are subject to the same speed/position bounds.
    offset = relative_pitch_offset(raw, valid, neck_limits)
    relative = two_way_track(raw+[0., offset], valid, times, neck_limits, neck_speeds)
    balanced = pose.copy()
    balanced[:, neck[1]] = 0.5*(fitted[:, 1]+relative[:, 1])
    balanced_metrics, _, balanced_gate = hand_quality(rig, targets, balanced, enabled, thresholds)
    cols = np.r_[rig.waist_q, neck]
    limits = np.vstack((waist_limits, neck_limits))
    max_step = np.diff(times)[:, None]*np.r_[waist_speeds, neck_speeds]
    for path, checks in ((pose, metrics), (balanced, balanced_metrics)):
        angles = path[:, cols]
        if (not np.isfinite(path).all() or checks["frozen_qpos_max_abs"] > 1e-9
                or checks["max_joint_limit_violation_rad"] > 1e-7 or checks["max_mimic_error_rad"] > 1e-7
                or (checks["arm_max_joint_speed_rad_s"]["max"] or 0.) > run["arm_slew_rad_s"]+1e-7
                or np.any(angles < limits[:, 0]-1e-9) or np.any(angles > limits[:, 1]+1e-9)
                or np.any(np.abs(np.diff(angles, axis=0)) > max_step+1e-9)):
            raise ValueError("head/waist replay violates joint, stance, coupling or slew limits")
    info = dict(selected_plan=chosen, attempts=attempts, baseline_per_frame_optimum_deg=stats(fixed_errors),
                baseline_optimum_tolerance_deg=float(grid_tol), downward_bound=ceiling,
                waist_limits_deg=np.rad2deg(waist_limits).tolist(), waist_speed_limits_deg_s=run["waist_speed_deg_s"],
                inferred_elbow_weight=inferred_elbow_weight, arm_slew_limit_rad_s=run["arm_slew_rad_s"],
                balanced_relative_pitch_weight=0.5, balanced_relative_pitch_offset_deg=float(np.rad2deg(offset)),
                tracking=metrics, training_gate=gate, balanced_training_gate=balanced_gate,
                balanced_arm_self_contacts=balanced_metrics["arm_self_contacts"])
    return dict(coordinated=pose, balanced=balanced), info, frame_errors
