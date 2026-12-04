"""Shared head-camera and bimanual task geometry in one registered workcell."""
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares, minimize

from .head import CAMERA, NECK, optical_rays
from .head_waist import two_way_track
from .kinematics import SIDES


CAMERA_LEVERS_M = np.array([0.15, 0.15, 0.42])
RAY_WEIGHT = 1.2


@dataclass
class CameraTask:
    pose: np.ndarray       # robot world from the desired robot head optical frame, [T,4,4]
    limits: np.ndarray     # waist yaw/pitch, neck yaw/pitch, [4,2]
    speeds: np.ndarray     # rad/s in the same order
    rays: np.ndarray       # observed thumb/index directions in the target optical frame [T,2,2,3]


def fingertip_rays(points, poses, valid):
    rays = optical_rays(points[:, :, [4, 8]], poses)
    rays[~valid] = np.nan
    return rays


def shoulder_geometry(rig):
    data = rig.data()
    shoulder = [rig.model.body(f"shoulder_roll_{s[0]}_link").id for s in SIDES]
    reach = []
    for s, limb in enumerate(rig.limbs):
        elbow = data.xpos[limb.elbow]
        wrist = data.body(f"wrist_pitch_{limb.side[0]}_link").xpos
        reach.append(np.linalg.norm(elbow-data.xpos[shoulder[s]]) + np.linalg.norm(wrist-elbow))
    return shoulder, np.asarray(reach)


def index_reach_lower_bound(rig, points, observed, offset):
    """Conservative distance outside the entire index-chain envelope about the fixed waist pivot."""
    model, data = rig.model, rig.data()
    waist = rig.waist_joints[0]
    root = model.jnt_bodyid[waist]
    worst = 0.
    for side, limb in enumerate(rig.limbs):
        site = limb.tips[1]
        b = model.site_bodyid[site]
        radius = np.linalg.norm(model.site_pos[site])+np.linalg.norm(model.jnt_pos[waist])
        while b != root:
            if b == 0:
                return 0.
            joints = np.flatnonzero(model.jnt_bodyid == b)
            if np.any(model.jnt_type[joints] != mj.mjtJoint.mjJNT_HINGE):
                return 0.
            radius += np.linalg.norm(model.body_pos[b])+2.*np.linalg.norm(model.jnt_pos[joints],axis=1).sum()
            b = model.body_parentid[b]
        relative = points[observed[:,side],side,8]+offset-data.xanchor[waist]
        worst = max(worst, np.linalg.norm(relative,axis=1).max(initial=0.)-radius)
    return float(worst)


def workcell_translation(rig, body, robot, source, points, rays, wrists, observed, view_limit_deg=10.):
    """Prefer the closest lens placement that preserves the requested egocentric view and wrist reach."""
    valid = np.isfinite(source[:, :3, 3]).all(axis=1)
    if not valid.any():
        return np.zeros(3)
    center = (robot[valid, :3, 3]-source[valid, :3, 3]).mean(axis=0)
    seen = np.isfinite(rays).all(axis=-1)
    if not seen.any():
        return center
    directions = np.einsum("tij,thkj->thki", robot[:, :3, :3], rays)[seen]
    perpendicular = np.eye(3)-directions[:, :, None]*directions[:, None, :]
    offsets = (robot[:, None, None, :3, 3]-points[:, :, [4, 8]])[seen]
    ray_metric = perpendicular.mean(axis=0)
    ray_linear = np.einsum("nij,nj->i", perpendicular, offsets)/len(offsets)
    # Keep a posture from which each wrist can be reached. A wrist already at extension
    # may move inward or tangentially, with only 1 mm further radial error allowed.
    shoulders, reach = shoulder_geometry(rig)
    data = rig.data()
    relative = wrists.copy()
    for t, pose in enumerate(body):
        data.qpos[:] = pose
        mj.mj_kinematics(rig.model, data)
        relative[t] -= data.xpos[shoulders]
    rel = relative[observed]
    radii = np.maximum(np.broadcast_to(0.97*reach, observed.shape)[observed], np.linalg.norm(rel, axis=1)) + 0.001
    def slack(offset):
        return radii**2-np.sum((rel+offset)**2, axis=1)
    constraint = dict(type="ineq", fun=slack, jac=lambda x: -2.*(rel+x))
    def candidate(weight):
        metric, linear = np.eye(3)+weight*ray_metric, center+weight*ray_linear
        offset = np.linalg.solve(metric, linear)
        if (slack(offset) < 0.).any():
            fit = minimize(lambda x: 0.5*x @ metric @ x-linear @ x, np.zeros(3), jac=lambda x: metric @ x-linear,
                           constraints=[constraint], method="SLSQP", options=dict(ftol=1e-10, maxiter=30))
            offset = fit.x if fit.success and slack(fit.x).min() >= -1e-8 else np.zeros(3)
        # atan2 keeps the sign of forward depth when a hand is behind the lens.
        delta = offset-offsets
        along = np.einsum("ni,ni->n", directions, delta)
        lateral = delta-along[:,None]*directions
        angle = np.rad2deg(np.arctan2(np.linalg.norm(lateral,axis=1), along))
        center_mm = 1000.*np.linalg.norm(robot[valid,:3,3]-source[valid,:3,3]-offset,axis=1).mean()
        return offset, float(np.percentile(angle,95)), center_mm

    pure = candidate(0.)
    if pure[1] <= view_limit_deg:
        return pure[0]
    candidates = [pure, *[candidate(w) for w in (0.125,0.25,0.5,0.75,1.,1.5,2.,3.,4.,6.,8.)]]
    # If fixed stance prevents the requested view, trade a small angular residual for optical center accuracy.
    ceiling = max(view_limit_deg, min(c[1] for c in candidates)+2.)
    return min((c for c in candidates if c[1] <= ceiling), key=lambda c: c[2])[0]


def view_residual(position, rotation, target):
    # Errors in metres, with optical forward weighted above roll about the viewing axis.
    active_p = np.isfinite(target[:3, 3]).all()
    active_r = np.isfinite(target[:3, :3]).all()
    pos = position-target[:3, 3] if active_p else np.zeros(3)
    axes = (rotation-target[:3, :3]) * CAMERA_LEVERS_M if active_r else np.zeros((3,3))
    return np.r_[pos, axes.T.ravel()]


def fit_head_waist(rig, body, task, wrist_goals, targets, times, *, neck_only=False):
    """Initialize torso and neck against camera pose and the reach envelope of both solved hands."""
    model, data = rig.model, rig.data()
    joints = np.r_[rig.waist_joints, [model.joint(name).id for name in NECK]]
    cols = model.jnt_qposadr[joints]
    shoulder, reach = shoulder_geometry(rig)
    camera = model.body(CAMERA).id
    free = np.diff(task.limits, axis=1).ravel() > 1e-10
    if neck_only:
        free[:len(rig.waist_q)] = False
    if not free.any():
        return
    lower, upper = task.limits[free].T
    current = body[:, cols]
    desired = current.copy()
    posture_weights = np.r_[[0.10 if a == "yaw" else 0.12 for a in rig.waist_axes], 0.01, 0.01]
    for t in range(len(times)):
        data.qpos[:] = body[t]
        sides = targets.valid[t]
        visible = np.isfinite(task.rays[t]).all(axis=-1)
        rays = task.rays[t][visible]
        tips = targets.points[t][:, [4, 8]][visible]
        def residual(angles):
            data.qpos[cols[free]] = angles
            mj.mj_kinematics(model, data)
            rotation = data.xmat[camera].reshape(3,3)
            view = view_residual(data.xpos[camera], rotation, task.pose[t])
            directions = rays @ rotation.T
            displacement = tips-data.xpos[camera]
            lateral = displacement-np.sum(displacement*directions, axis=1)[:, None]*directions
            span = np.linalg.norm(wrist_goals[t, sides]-data.xpos[shoulder][sides], axis=-1)
            excess = np.maximum(0., span-0.97*reach[sides])
            return np.r_[view, lateral.ravel()*RAY_WEIGHT/np.sqrt(max(len(tips),1)), 8.*excess,
                         (data.qpos[cols]-current[t])*posture_weights]
        fit = least_squares(residual, np.clip(current[t, free], lower, upper), bounds=(lower, upper),
                            max_nfev=15, ftol=1e-6, gtol=1e-8)
        desired[t, free] = fit.x
    body[:, cols[free]] = two_way_track(desired[:,free], np.ones(len(times), bool), times,
                                        task.limits[free], task.speeds[free])
