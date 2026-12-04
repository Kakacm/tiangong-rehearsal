"""Plan a shared, bounded waist trajectory from both hands' world-space targets."""
from bisect import bisect_left, insort

import numpy as np
from scipy.optimize import least_squares

from .fingertips import FingertipIK, refine_fingertips
from .kinematics import fk


def fingertip_errors(rig, targets, poses):
    data = rig.data()
    errors = np.zeros(len(poses))
    for i, pose in enumerate(poses):
        data.qpos[:] = pose
        fk(rig.model, data)
        for side, limb in enumerate(rig.limbs):
            if targets.valid[i, side]:
                delta = data.site_xpos[limb.tips[:2]] - targets.points[i, side, [4, 8]]
                errors[i] = max(errors[i], np.linalg.norm(delta, axis=1).max())
    return errors


def preferred_waist(solvers, points, valid, reference, hand_reference, joints, limits, previous):
    """Jointly fit one shared waist and the arms of all observed hands at this time."""
    m = solvers[0].model
    qcols, dofs = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
    center = reference[qcols]
    width = len(center)
    blocks = []
    lower, upper = [limits[0]], [limits[1]]
    initial = [center]
    for s in np.flatnonzero(valid):
        solver = solvers[s]
        solver.set_frame(hand_reference, points[s])
        begin = width + 10*len(blocks)
        blocks.append((solver, slice(begin, begin+10)))
        lower.append(solver.limits[0])
        upper.append(solver.limits[1])
        initial.append(reference[solver.qcols])
    lo, hi, seed = np.concatenate(lower), np.concatenate(upper), np.concatenate(initial)
    free = hi-lo > 1e-10
    def expand(values):
        x = (lo+hi)*0.5
        x[free] = values
        return x
    # A 1 rad waist excursion has a 20 mm equivalent penalty. Favour the neutral posture.
    regularizer = np.full(len(seed), 0.001)
    regularizer[:width] = 0.020

    def residual(values):
        x = expand(values)
        parts = []
        for solver, cols in blocks:
            solver.data.qpos[qcols] = x[:width]
            parts.append(solver.residual(x[cols]))
        return np.concatenate([*parts, regularizer*(x-seed)])

    def jacobian(values):
        x = expand(values)
        rows = []
        for solver, cols in blocks:
            solver.data.qpos[qcols] = x[:width]
            local = solver.jacobian(x[cols], dofs)
            jac = np.zeros((len(local), len(x)))
            jac[:, :width], jac[:, cols] = local[:, 10:], local[:, :10]
            rows.append(jac)
        return np.vstack([*rows, np.diag(regularizer)])[:, free]

    def fit(waist):
        start = seed.copy()
        start[:width] = np.clip(waist, *limits)
        return least_squares(residual, np.clip(start[free], lo[free], hi[free]), jac=jacobian, bounds=(lo[free], hi[free]),
                             max_nfev=65, ftol=1e-7, gtol=1e-9, xtol=1e-7)

    best = fit(previous)
    def worst_tip(x):
        worst = 0.0
        for solver, cols in blocks:
            solver.data.qpos[qcols] = x[:width]
            solver.pose(x[cols])
            delta = solver.data.site_xpos[solver.limb.tips[:2]] - solver.points[[4, 8]]
            worst = max(worst, np.linalg.norm(delta, axis=1).max())
        return worst

    if worst_tip(expand(best.x)) > 0.005:
        for guess in (limits[0], limits[1]):
            candidate = fit((center+guess)*0.5)
            if candidate.cost < best.cost:
                best = candidate
    pose = reference.copy()
    x = expand(best.x)
    pose[qcols] = x[:width]
    for solver, cols in blocks:
        pose[solver.qcols] = x[cols]
    return pose, worst_tip(x)


def waist_curve(times, anchor_times, angles, center, limits, speed):
    """Prefer neutral between anchors, preserving each key pose and the physical speed limits."""
    def reachable(t):
        right = np.searchsorted(anchor_times, t, side="right")
        left = right-1
        span = speed*(t-anchor_times[left])
        lo, hi = np.maximum(limits[0], angles[left]-span), np.minimum(limits[1], angles[left]+span)
        between = right < len(angles)
        following = right[between]
        span = speed*(anchor_times[following]-t[between])
        lo[between] = np.maximum(lo[between], angles[following]-span)
        hi[between] = np.minimum(hi[between], angles[following]+span)
        return lo, hi

    lo, hi = reachable(times)
    curve = 0.5*np.clip(center, lo, hi)
    for shift in (-0.15, 0.15):
        before, after = reachable(np.clip(times+shift, times[0], times[-1]))
        curve += 0.25*np.clip(center, before, after)
    return np.clip(curve, lo, hi)


def refine_with_waist(rig, targets, hand_first, geometric, fixed, arm_slew, waist_limits, speeds):
    all_joints = rig.waist_joints
    center = rig.stance[rig.model.jnt_qposadr[all_joints]]
    lo, hi = waist_limits.T
    if np.any(center != np.clip(center, lo, hi)):
        center = np.clip(center, lo, hi)
        hand_first = hand_first.copy()
        hand_first[:, rig.waist_q] = center
        fixed = refine_fingertips(rig, targets, hand_first, geometric, arm_slew, extra_seeds=(fixed,))
    active = hi-lo > 1e-10
    if not active.any():
        return fixed.copy()
    joints = all_joints[active]
    qcols = rig.model.jnt_qposadr[joints]
    center, limits = center[active], np.array([lo[active], hi[active]])
    seconds = (targets.timestamp_ns-targets.timestamp_ns[0]).astype(float)*1e-9
    errors = fingertip_errors(rig, targets, fixed)
    if errors.max() <= 0.003 or len(seconds) == 1:
        return fixed.copy()
    # Sample the most difficult observation in each short window, including isolated peaks.
    bins = np.floor(seconds/0.20)
    edges = np.r_[0, np.flatnonzero(np.diff(bins) != 0)+1, len(seconds)]
    peaks = [a+np.argmax(errors[a:b]) for a, b in zip(edges[:-1], edges[1:])]
    knots = np.unique(np.r_[0, peaks, len(seconds)-1])
    desired = np.tile(center, (len(knots), 1))
    solvers = [FingertipIK(rig, limb) for limb in rig.limbs]
    guides = fixed[knots].copy()
    anchors = [0]
    speed = speeds[active]
    # Fit the largest misses first. Later choices must be reachable from already chosen
    # waist poses, so neighbouring frames cannot choose incompatible IK branches.
    for k in np.argsort(-errors[knots], kind="stable"):
        frame = knots[k]
        if errors[frame] <= 0.003:
            break
        if k == 0:
            continue
        insertion = bisect_left(anchors, k)
        neighbours = anchors[max(0, insertion-1):insertion+1]
        local = limits.copy()
        for j in neighbours:
            span = speed*abs(seconds[frame]-seconds[knots[j]])
            local[0] = np.maximum(local[0], desired[j]-span)
            local[1] = np.minimum(local[1], desired[j]+span)
        closest = min(neighbours, key=lambda j: abs(seconds[frame]-seconds[knots[j]]))
        pose, error = preferred_waist(solvers, targets.points[frame], targets.valid[frame],
                                      fixed[frame], hand_first[frame], joints, local, desired[closest])
        improvement = errors[frame]-error
        if improvement > 0.0005:
            desired[k] = pose[qcols]
            guides[k] = pose
            insort(anchors, k)
    if np.all(desired == center):
        return fixed.copy()
    moved = hand_first.copy()
    for axis, q in enumerate(qcols):
        moved[:, q] = waist_curve(seconds, seconds[knots[anchors]], desired[anchors, axis],
                                  center[axis], limits[:, axis], speed[axis])
    guide = fixed.copy()
    for solver in solvers:
        for q in solver.qcols:
            guide[:, q] = np.interp(seconds, seconds[knots], guides[:, q])
    return refine_fingertips(rig, targets, moved, geometric, arm_slew, extra_seeds=(fixed, guide))
