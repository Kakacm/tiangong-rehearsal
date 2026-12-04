"""Refine the four observed fingertips on a bounded, mesh-checked arm trajectory."""
import mujoco as mj
import numpy as np
from scipy import sparse
from scipy.optimize import lsq_linear, minimize
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from .kinematics import fk
from .temporal import time_penalty


def project_fingertips(rig, targets, poses, times, speed, *, extra_pairs=(), protect_margin=0.,
                       pinch_priority=False):
    """Correct the two arms jointly while keeping the cameras, hand drivers and episode clock fixed."""
    model, data = rig.model, rig.data()
    arms = np.concatenate([limb.arm_q for limb in rig.limbs])
    dofs = np.concatenate([limb.arm_v for limb in rig.limbs])
    tips = np.stack([limb.tips[:2] for limb in rig.limbs])
    palms = [limb.base for limb in rig.limbs]
    limits = np.hstack([limb.arm_limits for limb in rig.limbs])
    goals = targets.points[:, :, [4, 8]]
    path = poses.copy()
    jp = np.empty((3, model.nv))
    jr = np.empty_like(jp)
    segment = np.empty(6)
    eye = np.eye(len(arms))
    smoother = (sparse.eye(len(path))+time_penalty(times,0.025,0.002)).tocsc()

    def set_frame(t, angles):
        data.qpos[:] = poses[t]
        data.qpos[arms] = angles
        fk(model, data)

    def contacts():
        mj.mj_collision(model, data)
        rows = rig.clearance.self_contact_rows(data)
        depth = -data.contact.dist[rows].min(initial=0.)
        pairs = set(map(tuple, data.contact.geom[rows]))
        for a,b in extra_pairs:
            gap = mj.mj_geomDistance(model,data,a,b,.002,None)
            if gap < .002:
                pairs.add((a,b))
                depth = max(depth,-gap)
        return depth,pairs

    def contact_limits(pairs, allowed):
        gradients, gaps = [], []
        for a, b in pairs:
            dist = mj.mj_geomDistance(model, data, a, b, 0.04, segment)
            if abs(dist) < 1e-10 or dist >= 0.04:
                continue
            normal = (segment[3:]-segment[:3])/dist
            mj.mj_jac(model, data, jp, None, segment[:3], model.geom_bodyid[a])
            mj.mj_jac(model, data, jr, None, segment[3:], model.geom_bodyid[b])
            gradients.append(normal @ (jr[:,dofs]-jp[:,dofs]))
            gaps.append(dist+allowed)
        return np.asarray(gradients), np.asarray(gaps)

    def refine(t, preferred, tip_ceiling=None):
        visible = np.flatnonzero(targets.valid[t])
        if not len(visible):
            return
        initial = poses[t, arms]
        q = path[t, arms].copy()
        lo = np.maximum(limits[0], initial-0.32)
        hi = np.minimum(limits[1], initial+0.32)
        if protect_margin:
            lo = np.maximum(lo,np.minimum(initial,limits[0]+protect_margin))
            hi = np.minimum(hi,np.maximum(initial,limits[1]-protect_margin))
        neighbours = [i for i in (t-1,t+1) if 0 <= i < len(path)]
        for i in neighbours:
            rate = speed[min(t,i)] if np.ndim(speed) == 2 else speed
            span = rate*abs(times[t]-times[i])
            lo = np.maximum(lo, path[i, arms]-span)
            hi = np.minimum(hi, path[i, arms]+span)
        if t == 0:
            hidden = np.repeat(~targets.valid[t], 7)
            lo[hidden] = hi[hidden] = initial[hidden]
        free = hi-lo > 1e-9
        if not free.any():
            return
        set_frame(t, initial)
        nominal_rotation = {s: rig.limbs[s].hand_target(targets.points[t,s])[0] for s in visible}
        nominal_wrist = targets.points[t,:,0]
        allowed, pairs = contacts()
        allowed = max(0.0001, allowed)
        set_frame(t, q)
        before = np.linalg.norm(data.site_xpos[tips[visible]]-goals[t,visible], axis=-1)
        # With fixed finger drivers each pinch has a known minimum worst-tip error.
        span = np.linalg.norm(np.diff(data.site_xpos[tips[visible]], axis=1),axis=-1).ravel()
        human_span = np.linalg.norm(np.diff(goals[t,visible],axis=1),axis=-1).ravel()
        if ((before.max(axis=1) <= 0.0005+0.5*abs(span-human_span)).all()
                and np.max(np.abs(q-preferred)) < 0.02):
            return
        max_error = np.maximum(0.00085, before.max(axis=1)+0.00003)
        posture_weight = (.002 if pinch_priority else .018) if tip_ceiling is None else .075
        wrist_weight,palm_weight = (.009,.0015) if pinch_priority else (.09,.013)

        def task(angles, derivatives):
            set_frame(t, angles)
            rows = []
            for side in visible:
                for digit, site in enumerate(tips[side]):
                    if derivatives:
                        mj.mj_jacSite(model, data, jp, None, site)
                        rows.append(jp[:,dofs])
                    else:
                        rows.append(data.site_xpos[site]-goals[t,side,digit])
                if pinch_priority:
                    rows.append(1.2*(rows[-2]-rows[-1]))
                if derivatives:
                    mj.mj_jacBody(model, data, jp, jr, palms[side])
                    rows.extend((wrist_weight*jp[:,dofs], palm_weight*jr[:,dofs]))
                else:
                    rot = data.xmat[palms[side]].reshape(3,3) @ nominal_rotation[side].T
                    rows.extend((wrist_weight*(data.xpos[palms[side]]-nominal_wrist[side]),
                                 palm_weight*Rotation.from_matrix(rot).as_rotvec()))
            if derivatives:
                return np.vstack([*rows, 0.004*eye, posture_weight*eye])[:,free]
            return np.concatenate([*rows, 0.004*(angles-initial), posture_weight*(angles-preferred)])

        residual = task(q, False)
        for _ in range(7):
            jac = task(q, True)
            lower = np.maximum(lo[free]-q[free], -0.13)
            upper = np.minimum(hi[free]-q[free], 0.13)
            # A physical limit on one axis must not suppress correction by the remaining axes.
            step = np.linalg.lstsq(jac, -residual, rcond=None)[0]
            if np.any(step < lower) or np.any(step > upper):
                step = lsq_linear(jac, -residual, bounds=(lower,upper), method="bvls", tol=1e-9).x
            gradients, gaps = contact_limits(sorted(pairs), allowed)
            if len(gaps):
                A = gradients[:,free]
                if np.min(A @ step+gaps) < 0.:
                    # Scale squared metre residuals so SLSQP's stopping test also resolves sub-mm changes.
                    H, g = 1e4*(jac.T @ jac), 1e4*(jac.T @ residual)
                    constraint = dict(type="ineq", fun=lambda x: A @ x+gaps, jac=lambda x: A)
                    qp = minimize(lambda x: 0.5*x @ H @ x+g @ x, np.zeros_like(step), jac=lambda x: H @ x+g,
                                  method="SLSQP", bounds=list(zip(lower,upper)), constraints=[constraint],
                                  options=dict(maxiter=30, ftol=1e-10))
                    if not np.isfinite(qp.x).all():
                        break
                    step = np.clip(qp.x, lower, upper)
            if np.max(np.abs(step)) < 5e-5:
                break
            discovered = set()
            accepted = False
            for fraction in (1., 0.5, 0.25, 0.125):
                trial = q.copy()
                trial[free] += fraction*step
                error = task(trial, False)
                distance = np.linalg.norm(data.site_xpos[tips[visible]]-goals[t,visible],axis=-1)
                if error @ error >= residual @ residual or np.any(distance.max(axis=1) > max_error):
                    continue
                if tip_ceiling is not None and (np.any(distance > tip_ceiling[visible])
                        or np.linalg.norm(trial-preferred) >= np.linalg.norm(q-preferred)):
                    continue
                depth, found = contacts()
                discovered.update(found)
                if depth <= allowed+1e-7:
                    q, residual, accepted = trial, error, True
                    break
            if not accepted and discovered.issubset(pairs):
                break
            pairs.update(discovered)
        path[t, arms] = q

    for frames in (range(len(path)), reversed(range(len(path)))):
        smooth = spsolve(smoother,path[:,arms]).reshape(-1,len(arms))
        for t in frames:
            refine(t, smooth[t])
    if len(path) < 3:
        return path
    # Minimize the trajectory's finite-difference energy with a fixed per-tip accuracy budget.
    # The row minimizer uses current neighbours on the observation clock. Accepted moves reduce
    # the global energy, and the ceiling is measured once rather than accumulated at each sweep.
    ceiling = np.empty((len(path),2,2))
    for t, pose in enumerate(path):
        set_frame(t, pose[arms])
        distance = np.linalg.norm(data.site_xpos[tips]-goals[t],axis=-1)
        ceiling[t] = np.maximum(0.0007, distance+0.00015)
    energy = time_penalty(times, 0.018, 0.002).tocsr()
    diagonal = energy.diagonal()
    for frames in (reversed(range(len(path))), range(len(path)), reversed(range(len(path)))):
        for t in frames:
            a, b = energy.indptr[t:t+2]
            nearby = path[np.ix_(energy.indices[a:b], arms)]
            desired = path[t,arms] - (energy.data[a:b] @ nearby)/diagonal[t]
            refine(t, desired, ceiling[t])
    return path
