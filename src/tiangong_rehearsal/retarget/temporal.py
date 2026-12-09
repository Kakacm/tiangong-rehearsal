"""Offline temporal regularization and replay diagnostics for the two-stage retargeter."""
import warnings

import mujoco as mj
import numpy as np
from scipy import sparse
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from .fingertips import cross_matrix
from .head import CAMERA, NECK
from .head_hands import CAMERA_LEVERS_M, RAY_WEIGHT, view_residual
from .kinematics import SIDES, fk

# Scale the position rows of the 6D task Jacobian to a length comparable to an arm link.
# Singular values below the reporting threshold indicate poor conditioning at this scale.
ARM_LENGTH_SCALE_M = 0.32
NEAR_SINGULAR = 0.02


def linear_projection(cost, *, A_ub, b_ub, bounds):
    """Use one HiGHS thread per episode worker for both camera and actuator fits."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Unrecognized options detected.*threads", OptimizeWarning)
        return linprog(cost, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                       method="highs", options={"threads": 1})


def time_penalty(times, velocity, acceleration):
    n = len(times)
    dt = np.diff(times)
    if n < 2:
        return sparse.csr_matrix((n, n))
    d1 = sparse.diags((-1/dt, 1/dt), (0, 1), shape=(n-1, n), format="csr")
    mat = (velocity*d1).T @ (velocity*d1)
    if n > 2:
        mid = (dt[:-1]+dt[1:])*0.5
        d2 = sparse.diags(1/mid) @ (d1[1:]-d1[:-1])
        mat += (acceleration*d2).T @ (acceleration*d2)
    return mat.tocsr()


def smooth_hand_path(rig, side, targets, path, times):
    """Smooth six bounded drivers, retaining observed pinch geometry and verified pad clearance."""
    if len(times) < 3 or not targets.valid[:, side].any():
        return
    limb = rig.limbs[side]
    data = rig.data()
    motors = path[:, limb.motor_q].copy()
    penalty = time_penalty(times, velocity=0.016, acceleration=0.0018)
    proposal = spsolve((sparse.eye(len(times))+penalty).tocsc(), motors)
    proposal = np.clip(proposal, *limb.motor_limits)
    palm = data.xmat[limb.base].reshape(3, 3).copy()
    for t in np.flatnonzero(targets.valid[:, side]):
        initial = motors[t]
        limb.set_motors(data, initial)
        fk(rig.model, data)
        _, pinch, _ = limb.hand_target(targets.points[t, side])
        thumb, index = data.site_xpos[limb.tips[:2]]
        old = (thumb-index) @ palm
        vector_budget = np.linalg.norm(old-pinch)+0.0015
        span_budget = abs(np.linalg.norm(old)-np.linalg.norm(pinch))+0.0012
        for fraction in (1., 0.5, 0.25, 0.125):
            trial = initial + fraction*(proposal[t]-initial)
            limb.set_motors(data, trial)
            fk(rig.model, data)
            thumb, index = data.site_xpos[limb.tips[:2]]
            vector = (thumb-index) @ palm
            if (np.linalg.norm(vector-pinch) > vector_budget or
                    abs(np.linalg.norm(vector)-np.linalg.norm(pinch)) > span_budget):
                continue
            mj.mj_collision(rig.model, data)
            rows = rig.clearance.hand_contact_rows(data, side)
            if -data.contact.dist[rows].min(initial=0.) <= 0.0004:
                path[t, limb.motor_q] = trial
                break


def arm_sigma(model, data, limb, jp, jr):
    mj.mj_jacSite(model, data, jp, jr, limb.tips[1])
    jac = np.vstack((jp[:, limb.arm_v]/ARM_LENGTH_SCALE_M, jr[:, limb.arm_v]))
    return np.linalg.svd(jac, compute_uv=False)[-1]


def reproject_smooth_arms(rig, targets, poses, times, speed):
    """Smooth redundant arm angles, then project the proposal back to both observed fingertip pairs."""
    if len(times) < 3:
        return poses
    result = poses.copy()
    model, data = rig.model, rig.data()
    arms = np.stack([limb.arm_q for limb in rig.limbs])
    jp = np.zeros((3, model.nv))
    jr = np.zeros_like(jp)
    system = (sparse.eye(len(times))+time_penalty(times, 0.025, 0.0025)).tocsc()
    for cycle in range(4):
        smooth = spsolve(system, result[:, arms.ravel()]).reshape(-1, 2, 7)
        for parity in (cycle % 2, 1-cycle % 2):
            for t in range(parity, len(times), 2):
                for side, limb in enumerate(rig.limbs):
                    if t == 0 and not targets.valid[t, side]:
                        continue
                    cols, sites = limb.arm_q, limb.tips[:2]
                    lo, hi = limb.arm_limits.copy()
                    for neighbor in (t-1,t+1):
                        if 0 <= neighbor < len(times):
                            span = speed*abs(times[t]-times[neighbor])
                            lo = np.maximum(lo, result[neighbor, cols]-span)
                            hi = np.minimum(hi, result[neighbor, cols]+span)
                    data.qpos[:] = result[t]
                    fk(model, data)
                    original = data.qpos[cols].copy()
                    nominal_palm = data.xmat[limb.base].reshape(3,3).copy()
                    goal = (targets.points[t, side, [4,8]] if targets.valid[t,side]
                            else data.site_xpos[sites].copy())
                    before = np.linalg.norm(data.site_xpos[sites]-goal, axis=1)
                    max_error = np.maximum(0.0018, np.minimum(before+0.0004, np.maximum(0.0048, before+0.00002)))
                    mj.mj_collision(model, data)
                    rows = rig.clearance.self_contact_rows(data)
                    depth_limit = max(0.001, -data.contact.dist[rows].min(initial=0.)+1e-6)
                    preferred = np.clip(smooth[t,side], lo, hi)
                    if not targets.valid[t, side]:
                        # Occlusion supplies no fingertip or palm target. Keep the interpolated
                        # arm free to lose a one-frame flip while still checking the whole robot.
                        for blend in (1., 0.5, 0.25):
                            trial = original+blend*(preferred-original)
                            data.qpos[cols] = trial
                            fk(model, data)
                            mj.mj_collision(model, data)
                            rows = rig.clearance.self_contact_rows(data)
                            if -data.contact.dist[rows].min(initial=0.) <= depth_limit:
                                result[t, cols] = trial
                                break
                        continue
                    for blend in (1.,0.5,0.25):
                        trial = original + blend*(preferred-original)
                        angle_prior = trial.copy()
                        for _ in range(4):
                            data.qpos[cols] = trial
                            fk(model, data)
                            tip_jac = []
                            for site in sites:
                                mj.mj_jacSite(model, data, jp, None, site)
                                tip_jac.append(jp[:, limb.arm_v])
                            mj.mj_jacBody(model, data, None, jr, limb.base)
                            palm = data.xmat[limb.base].reshape(3,3)
                            jac = np.vstack((*tip_jac, 0.025*jr[:,limb.arm_v], 0.022*np.eye(7)))
                            error = np.r_[(data.site_xpos[sites]-goal).ravel(),
                                          0.025*Rotation.from_matrix(palm @ nominal_palm.T).as_rotvec(),
                                          0.022*(trial-angle_prior)]
                            step = np.linalg.solve(jac.T @ jac+0.00012*np.eye(7), -jac.T @ error)
                            trial = np.clip(trial+np.clip(step,-0.12,0.12), lo, hi)
                        data.qpos[cols] = trial
                        fk(model, data)
                        after = np.linalg.norm(data.site_xpos[sites]-goal, axis=1)
                        if (after > max_error).any():
                            continue
                        # A fingertip correction can also be accepted on an almost stationary arm.
                        if (np.linalg.norm(trial-preferred) > np.linalg.norm(original-preferred)+0.006
                                and after.max() >= before.max()-0.0005):
                            continue
                        mj.mj_collision(model, data)
                        rows = rig.clearance.self_contact_rows(data)
                        if -data.contact.dist[rows].min(initial=0.) <= depth_limit:
                            result[t, cols] = trial
                            break
    return result


def smooth_arms(rig, targets, original, times, speed, camera_task=None):
    """Refine both hand targets and an optional head-camera pose on the same timed joint path."""
    n = len(times)
    if n < 3:
        return original.copy()
    model, data = rig.model, rig.data()
    cols = np.stack([limb.arm_q for limb in rig.limbs])
    joints = cols.ravel()
    limits = np.hstack([limb.arm_limits for limb in rig.limbs])
    speeds = np.full(len(joints), speed)
    body_v = np.empty(0, dtype=int)
    if camera_task is not None:
        body_jids = np.r_[rig.waist_joints, [model.joint(name).id for name in NECK]]
        free = np.diff(camera_task.limits, axis=1).ravel() > 1e-10
        body_v = model.jnt_dofadr[body_jids[free]]
        joints = np.r_[joints, model.jnt_qposadr[body_jids[free]]]
        limits = np.hstack((limits, camera_task.limits[free].T))
        speeds = np.r_[speeds, camera_task.speeds[free]]
    base_q = original[:, joints]
    result = original.copy()
    dt = np.diff(times)
    accel_weight = 0.0004 if camera_task is not None else 0.00013
    temporal = sparse.kron(time_penalty(times, 0.0007, accel_weight), sparse.eye(len(joints)), format="csr")
    jp = np.empty((3, model.nv))
    jr = np.empty_like(jp)
    tips = np.array([limb.tips[:2] for limb in rig.limbs])
    hand_ids = [limb.base for limb in rig.limbs]
    elbow_ids = [limb.elbow for limb in rig.limbs]
    goal_tips = targets.points[:, :, [4, 8], :]
    tip_budget = np.empty((n, 2, 2))
    depth_budget = np.empty(n)
    old_tips = np.empty((n, 2, 2, 3))
    old_wrists = np.empty((n, 2, 3))
    old_elbows = np.empty_like(old_wrists)
    old_palm = np.empty((n, 2, 3, 3))
    for t, pose in enumerate(original):
        data.qpos[:] = pose
        fk(model, data)
        old_tips[t] = data.site_xpos[tips]
        old_wrists[t] = data.xpos[hand_ids]
        old_elbows[t] = data.xpos[elbow_ids]
        old_palm[t] = data.xmat[hand_ids].reshape(2, 3, 3)
        errs = np.linalg.norm(old_tips[t]-goal_tips[t], axis=-1)
        # Leave headroom below the training limits while preserving difficult, genuine peaks.
        tip_budget[t] = np.maximum(0.002, np.minimum(errs+0.0006, np.maximum(0.0049, errs+0.00005)))
        mj.mj_collision(model, data)
        rows = rig.clearance.self_contact_rows(data)
        depth_budget[t] = max(0.001, -data.contact.dist[rows].min(initial=0.)+0.00005)

    def arm_block(t, side):
        limb = rig.limbs[side]
        vcols = np.r_[limb.arm_v, body_v]
        rows, residual = [], []
        for k, site in enumerate(tips[side]):
            mj.mj_jacSite(model, data, jp, None, site)
            weight = 1.6 if camera_task is not None else 1.
            rows.append(weight*jp[:, vcols])
            goal = goal_tips[t, side, k] if targets.valid[t, side] else old_tips[t, side, k]
            residual.append(weight*(data.site_xpos[site]-goal))
        mj.mj_jacBody(model, data, jp, jr, limb.base)
        rows.extend((0.35*jp[:, vcols], 0.055*jr[:, vcols]))
        rot = data.xmat[limb.base].reshape(3, 3) @ old_palm[t, side].T
        residual.extend((0.35*(data.xpos[limb.base]-old_wrists[t, side]),
                         0.055*Rotation.from_matrix(rot).as_rotvec()))
        mj.mj_jacBody(model, data, jp, None, limb.elbow)
        rows.append(0.14*jp[:, vcols])
        residual.append(0.14*(data.xpos[limb.elbow]-old_elbows[t, side]))
        sigma = arm_sigma(model, data, limb, jp, jr)
        if sigma < 2*NEAR_SINGULAR and targets.valid[t, side]:
            # Prefer nearby postures with a less ill-conditioned 6D task Jacobian.
            slope = np.empty(7)
            for j,q in enumerate(limb.arm_q):
                data.qpos[q] += 1e-4
                fk(model, data)
                slope[j] = (arm_sigma(model, data, limb, jp, jr)-sigma)/1e-4
                data.qpos[q] -= 1e-4
            fk(model, data)
            rows.append(0.15*np.r_[slope, np.zeros(len(body_v))][None, :])
            residual.append(np.array([0.15*(sigma-2*NEAR_SINGULAR)]))
        jac = np.vstack(rows)
        return jac.T @ jac, jac.T @ np.concatenate(residual)

    left, right = np.meshgrid(*rig.clearance.arm_geoms, indexing="ij")
    compatible = ((model.geom_contype[left] & model.geom_conaffinity[right]) |
                  (model.geom_contype[right] & model.geom_conaffinity[left])) != 0
    left, right = left[compatible], right[compatible]
    radius = model.geom_rbound[left]+model.geom_rbound[right]+0.003
    vcols = np.r_[np.concatenate([limb.arm_v for limb in rig.limbs]), body_v]
    segment = np.empty(6)
    def contact_terms(hessian, gradient):
        delta = data.geom_xpos[right]-data.geom_xpos[left]
        for k in np.flatnonzero(np.sum(delta**2, axis=1) <= radius**2):
            a, b = left[k], right[k]
            dist = mj.mj_geomDistance(model, data, a, b, 0.003, segment)
            if abs(dist) < 1e-9 or dist >= 0.003:
                continue
            normal = (segment[3:]-segment[:3])/dist
            mj.mj_jac(model, data, jp, None, segment[:3], model.geom_bodyid[a])
            mj.mj_jac(model, data, jr, None, segment[3:], model.geom_bodyid[b])
            jac = 4.*normal @ (jr[:, vcols]-jp[:, vcols])
            hessian += np.outer(jac, jac)
            gradient += jac*(4.*min(0.,dist-0.0005))

    def propose():
        width = len(joints)
        blocks = np.tile(np.eye(width)*0.025**2, (n,1,1))
        angles = result[:, joints]
        gradient = 0.025**2*(angles-base_q)
        for t, pose in enumerate(result):
            data.qpos[:] = pose
            fk(model, data)
            for side in range(2):
                col = np.r_[np.arange(7*side, 7*(side+1)), np.arange(14, width)]
                hess, grad = arm_block(t, side)
                blocks[t][np.ix_(col, col)] += hess
                gradient[t, col] += grad
            if camera_task is not None and len(body_v):
                camera = model.body(CAMERA).id
                rot = data.xmat[camera].reshape(3,3)
                goal = camera_task.pose[t]
                residual = view_residual(data.xpos[camera], rot, goal)
                mj.mj_jacBody(model, data, jp, jr, camera)
                translation = jp[:, body_v] if np.isfinite(goal[:3, 3]).all() else np.zeros((3,len(body_v)))
                angular = jr[:, body_v] if np.isfinite(goal[:3, :3]).all() else np.zeros_like(translation)
                jac = np.vstack([translation, *[-w*cross_matrix(axis) @ angular
                                 for w, axis in zip(CAMERA_LEVERS_M, rot.T)]])
                blocks[t, 14:, 14:] += 0.4**2*(jac.T @ jac)
                gradient[t, 14:] += 0.4**2*(jac.T @ residual)
                visible = np.isfinite(camera_task.rays[t]).all(axis=-1)
                cam_jp, cam_jr = jp[:, vcols].copy(), jr[:, vcols].copy()
                ray_weight = 0.4*RAY_WEIGHT / np.sqrt(max(1, visible.sum()))
                for side, tip in zip(*np.nonzero(visible)):
                    site = tips[side, tip]
                    axis = rot @ camera_task.rays[t, side, tip]
                    disp = data.site_xpos[site]-data.xpos[camera]
                    perpendicular = np.eye(3)-np.outer(axis, axis)
                    mj.mj_jacSite(model, data, jp, None, site)
                    jac = (perpendicular @ (jp[:, vcols]-cam_jp)
                           + (np.outer(axis, disp) + (axis @ disp)*np.eye(3)) @ cross_matrix(axis) @ cam_jr)
                    blocks[t] += ray_weight**2*(jac.T @ jac)
                    gradient[t] += ray_weight**2*(jac.T @ (perpendicular @ disp))
            contact_terms(blocks[t], gradient[t])
        block_diag = sparse.bsr_matrix((blocks, np.arange(n), np.arange(n+1)), shape=(width*n, width*n))
        system = (block_diag+temporal).tocsc()
        step = spsolve(system, -gradient.ravel()-temporal @ angles.ravel()).reshape(n, width)
        return angles+np.clip(step, -0.4, 0.4)

    for iteration in range(4):
        desired = propose()
        # Non-neighbouring frames can move together. Adjacent updated poses always
        # give a feasible box because the previous full trajectory satisfied the speed bound.
        for parity in (iteration % 2, 1-iteration % 2):
            for t in range(parity, n, 2):
                lo, hi = limits.copy()
                for other in (t-1, t+1):
                    if 0 <= other < n:
                        span = speeds*dt[min(t, other)]
                        nearby = result[other, joints]
                        lo, hi = np.maximum(lo, nearby-span), np.minimum(hi, nearby+span)
                if t == 0:
                    hidden = np.r_[np.repeat(~targets.valid[0], 7), np.zeros(len(body_v), dtype=bool)]
                    lo[hidden] = hi[hidden] = base_q[t, hidden]
                start = result[t, joints]
                delta = np.clip(desired[t], lo, hi)-start
                data.qpos[:] = result[t]
                for fraction in (1., 0.5, 0.25, 0.125, 0.0625):
                    trial = start+fraction*delta
                    data.qpos[joints] = trial
                    fk(model, data)
                    errs = np.linalg.norm(data.site_xpos[tips]-goal_tips[t], axis=-1)
                    if np.any(errs[targets.valid[t]] > tip_budget[t, targets.valid[t]]):
                        continue
                    mj.mj_collision(model, data)
                    rows = rig.clearance.self_contact_rows(data)
                    if -data.contact.dist[rows].min(initial=0.) <= depth_budget[t]:
                        result[t, joints] = trial
                        break
    return result


def temporal_diagnostics(rig, targets, poses):
    from .pipeline import stats

    times = (targets.timestamp_ns-targets.timestamp_ns[0])*1e-9
    dt = np.diff(times)
    mid = (dt[1:]+dt[:-1])*0.5
    data = rig.data()
    jp = np.empty((3, rig.model.nv))
    jr = np.empty_like(jp)
    sigma = np.empty((len(times), 2))
    for t, pose in enumerate(poses):
        data.qpos[:] = pose
        fk(rig.model, data)
        for s, limb in enumerate(rig.limbs):
            sigma[t, s] = arm_sigma(rig.model, data, limb, jp, jr)
    metrics = dict(jacobian_length_m=ARM_LENGTH_SCALE_M, near_singular_threshold=NEAR_SINGULAR,
                   observed_near_singular_hand_frames=int(np.sum((sigma < NEAR_SINGULAR) & targets.valid)))
    if targets.valid.any():
        t,s = np.unravel_index(np.argmin(np.where(targets.valid, sigma, np.inf)), sigma.shape)
        metrics["worst_observed_sigma"] = dict(value=float(sigma[t, s]), frame=int(targets.frame_index[t]), hand=SIDES[s])
    for name, indices in (("arm", [l.arm_q for l in rig.limbs]), ("hand", [l.motor_q for l in rig.limbs])):
        values = poses[:, np.stack(indices)]
        speed = np.diff(values, axis=0)/dt[:, None, None]
        acc = np.diff(speed, axis=0)/mid[:, None, None]
        jerk = np.diff(acc, axis=0)/((mid[1:]+mid[:-1])*0.5)[:, None, None]
        result = dict(speed_rad_s=stats(np.abs(speed).max(axis=(1,2))),
                      acceleration_rad_s2=stats(np.abs(acc).max(axis=(1,2))),
                      jerk_rad_s3=stats(np.abs(jerk).max(axis=(1,2))))
        if acc.size:
            i,s,j = np.unravel_index(np.abs(acc).argmax(),acc.shape)
            q = indices[s][j]
            jid = np.flatnonzero(rig.model.jnt_qposadr == q)[0]
            item = dict(frame=int(targets.frame_index[i+1]), joint=rig.model.joint(jid).name,
                        angles_deg=np.rad2deg(values[i:i+3,s,j]).tolist(), sigma_min=float(sigma[i+1,s]))
            if targets.valid[i:i+3,s].all():
                item["source_index_step_mm"] = (1000*np.linalg.norm(np.diff(targets.points[i:i+3,s,8],axis=0),axis=1)).tolist()
            result["peak_acceleration"] = item
        metrics[name] = result
    return metrics, sigma
