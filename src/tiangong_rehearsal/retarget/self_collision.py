"""Resolve remaining robot self-contacts after assembling both arms and filling tracking gaps."""
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

from .kinematics import fk


def resolve_self_contacts(rig, targets, poses, arm_slew, *, lock_hand=False, extra_pairs=()):
    model, data = rig.model, rig.data()
    trajectory = poses.copy()
    cols = rig.upper_q
    limits = np.column_stack([bounds for limb in rig.limbs for bounds in (limb.arm_limits, limb.motor_limits)])
    motor_dofs = dict(zip(model.jnt_qposadr, model.jnt_dofadr))
    velocity = np.zeros((model.nv, len(cols)))
    velocity[[motor_dofs[c] for c in cols], np.arange(len(cols))] = 1.
    for limb in rig.limbs:
        for follower, driver, ratio in limb.followers:
            velocity[motor_dofs[follower], np.flatnonzero(cols == limb.motor_q[driver])] = ratio
    arm_cols = np.isin(cols, np.concatenate([limb.arm_q for limb in rig.limbs]))
    side_at_col = np.concatenate([np.full(len(limb.arm_q)+len(limb.motor_q), s)
                                  for s, limb in enumerate(rig.limbs)])
    dt = np.diff(targets.timestamp_ns)*1e-9
    jp, other_jp = np.empty((3, model.nv)), np.empty((3, model.nv))
    margin = 0.002
    clearance = 0.0002 if lock_hand else margin

    def forward(t, actions):
        data.qpos[:] = trajectory[t]
        data.qpos[cols] = actions
        for limb in rig.limbs:
            limb.set_motors(data, data.qpos[limb.motor_q])
        fk(model, data)

    def collisions():
        mj.mj_collision(model, data)
        rows = rig.clearance.self_contact_rows(data)
        depth = -data.contact.dist[rows].min(initial=0.)
        pairs = set(map(tuple, data.contact.geom[rows]))
        for a,b in extra_pairs:
            gap = mj.mj_geomDistance(model,data,a,b,margin,None)
            if gap < 0:
                depth = max(depth,-gap)
                pairs.add((a,b))
        return depth, pairs

    def adjust(t):
        start = trajectory[t, cols].copy()
        forward(t, start)
        initial_depth, pairs = collisions()
        if initial_depth <= 0.001:
            return False
        lo, hi = limits.copy()
        for neighbour in (t-1, t+1):
            if 0 <= neighbour < len(poses):
                edge = min(t,neighbour)
                rate = arm_slew[edge] if np.ndim(arm_slew) == 2 else arm_slew
                span = rate*dt[edge]
                adjacent = trajectory[neighbour, cols[arm_cols]]
                lo[arm_cols] = np.maximum(lo[arm_cols], adjacent-span)
                hi[arm_cols] = np.minimum(hi[arm_cols], adjacent+span)
        # Keep any initial missing hand at its supplied initial posture.
        if t == 0:
            for s, limb in enumerate(rig.limbs):
                if not targets.valid[t, s]:
                    fixed = np.isin(cols, np.r_[limb.arm_q, limb.motor_q])
                    lo[fixed] = hi[fixed] = start[fixed]
        free = hi-lo > 1e-9
        if lock_hand:
            free &= arm_cols
        if not free.any():
            return False
        local_velocity = velocity[:, free]
        forward(t, poses[t, cols])
        anchors = []
        for s, limb in enumerate(rig.limbs):
            # Prefer moving an interpolated hand over perturbing an observed pinch.
            weight = 1. if targets.valid[t, s] else 0.05
            for site, link, gain in [(False, limb.elbow, 0.25), (False, limb.base, 0.65),
                                     (False, limb.prox[1], 0.35), (False, limb.prox[-1], 0.35),
                                     *[(True, tip, w) for tip, w in zip(limb.tips, (3., 3., 0.2, 0.2, 0.2))]]:
                point = (data.site_xpos if site else data.xpos)[link].copy()
                if lock_hand and targets.valid[t, s] and site and link in limb.tips[:2]:
                    digit = 4 if link == limb.tips[0] else 8
                    point = targets.points[t, s, digit]
                    gain = 6.
                anchors.append((site, link, weight*gain, point))
        regularizer = np.where(arm_cols[free], 0.035, 0.012) * np.where(targets.valid[t, side_at_col[free]], 1., 0.05)
        preferred = poses[t, cols[free]]
        def objective(x, derivative):
            actions = start.copy()
            actions[free] = x
            forward(t, actions)
            blocks = [np.diag(regularizer) if derivative else regularizer*(x-preferred)]
            for site, link, weight, point in anchors:
                if derivative:
                    jac = mj.mj_jacSite if site else mj.mj_jacBody
                    jac(model, data, jp, None, link)
                    blocks.append(weight * (jp @ local_velocity))
                else:
                    pos = (data.site_xpos if site else data.xpos)[link]
                    blocks.append(weight*(pos-point))
            segment = np.empty(6)
            for a, b in active:
                dist = mj.mj_geomDistance(model, data, a, b, margin, segment)
                if not derivative:
                    blocks.append([20.*max(0., clearance-dist)])
                elif abs(dist) <= 1e-12 or dist >= clearance:
                    blocks.append(np.zeros((1, len(x))))
                else:
                    normal = (segment[3:]-segment[:3])/dist
                    mj.mj_jac(model, data, jp, None, segment[:3], model.geom_bodyid[a])
                    mj.mj_jac(model, data, other_jp, None, segment[3:], model.geom_bodyid[b])
                    blocks.append((-20.*normal @ (other_jp-jp) @ local_velocity)[None, :])
            return np.vstack(blocks) if derivative else np.concatenate(blocks)

        best, best_depth = start.copy(), initial_depth
        for _ in range(5):
            active = sorted(pairs)
            fit = least_squares(objective, np.clip(best[free], lo[free], hi[free]), args=(False,),
                                jac=lambda x, _: objective(x, True), bounds=(lo[free], hi[free]), max_nfev=30)
            trial = start.copy()
            trial[free] = fit.x
            forward(t, trial)
            depth, contacts = collisions()
            if depth < best_depth:
                best, best_depth = trial, depth
            if depth <= 0.001 or contacts.issubset(pairs):
                break
            pairs.update(contacts)
        # Deep intersections between finger meshes can have a poor local distance
        # gradient. Test neighbouring arm branches with this frame's fixed hand shape.
        if lock_hand and best_depth > 0.001:
            for neighbour in (t-1, t+1):
                if not 0 <= neighbour < len(trajectory):
                    continue
                trial = start.copy()
                trial[free] = np.clip(trajectory[neighbour, cols[free]], lo[free], hi[free])
                forward(t, trial)
                depth, contacts = collisions()
                if depth < best_depth:
                    best, best_depth = trial.copy(), depth
                active = sorted(pairs | contacts)
                fit = least_squares(objective, trial[free], args=(False,), jac=lambda x, _: objective(x, True),
                                    bounds=(lo[free], hi[free]), max_nfev=30)
                trial[free] = fit.x
                forward(t, trial)
                depth, _ = collisions()
                if depth <= max(best_depth, 0.001):
                    best, best_depth = trial.copy(), depth
                if best_depth <= 0.001:
                    break
        forward(t, best)
        trajectory[t] = data.qpos
        return best_depth > 0.001

    remaining = [t for t in range(len(poses)) if adjust(t)]
    # Revisit tight velocity bounds after neighbouring frames have had a chance to move.
    for t in reversed(remaining):
        adjust(t)
    return trajectory
