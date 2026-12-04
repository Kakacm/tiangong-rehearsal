"""Offline IK for the two pinch fingertips, starting from the hand-first solution."""
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

from .kinematics import fk


def cross_matrix(vector):
    x, y, z = vector
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


class FingertipIK:
    # Positions use metres. The rotation weight converts angular error to an equivalent length.
    index_weight = 3.0
    palm_weight = 0.018 / np.sqrt(2.0)
    wrist_weight = 0.08
    finger_posture_weight = 0.009
    posture_weight = 0.001

    def __init__(self, rig, limb, *, lock_hand=False):
        self.model = rig.model
        self.limb = limb
        self.data = rig.data()
        # The thumb has two motors, the index has one. The other three motors retain the hand fit.
        self.finger_count = 0 if lock_hand else 3
        drivers = limb.motor_q[:self.finger_count]
        self.qcols = np.r_[limb.arm_q, drivers]
        self.limits = np.column_stack((limb.arm_limits, limb.motor_limits[:, :self.finger_count]))
        self.velocity_map = np.zeros((rig.model.nv, len(self.qcols)))
        self.velocity_map[limb.arm_v, np.arange(7)] = 1
        dof_at_q = dict(zip(rig.model.jnt_qposadr, rig.model.jnt_dofadr))
        for j, q in enumerate(drivers):
            self.velocity_map[dof_at_q[q], 7+j] = 1
        for q, driver, ratio in limb.followers:
            if driver < self.finger_count:
                self.velocity_map[dof_at_q[q], 7+driver] = ratio
        self.jp = np.empty((3, rig.model.nv))
        self.jr = np.empty_like(self.jp)

    def set_frame(self, pose, points):
        self.data.qpos[:] = pose
        self.motors = pose[self.limb.motor_q].copy()
        self.points = points
        self.rotation, _, _ = self.limb.hand_target(points)

    def pose(self, x):
        self.data.qpos[self.limb.arm_q] = x[:7]
        motors = self.motors.copy()
        motors[:self.finger_count] = x[7:]
        self.limb.set_motors(self.data, motors)
        fk(self.model, self.data)

    def residual(self, x):
        self.pose(x)
        thumb, index = self.data.site_xpos[self.limb.tips[:2]]
        palm = self.data.xmat[self.limb.base].reshape(3, 3)
        return np.concatenate((
            self.index_weight * (index-self.points[8]),
            (thumb-index) - (self.points[4]-self.points[8]),
            (self.palm_weight * (palm-self.rotation)).T.ravel(),
            self.wrist_weight * (self.data.xpos[self.limb.base]-self.points[0]),
            self.finger_posture_weight * (x[7:]-self.motors[:self.finger_count]),
        ))

    def jacobian(self, x, extra_dofs=()):
        self.pose(x)
        def project(jac):
            local = jac @ self.velocity_map
            return np.column_stack((local, jac[:, extra_dofs])) if len(extra_dofs) else local

        mj.mj_jacSite(self.model, self.data, self.jp, None, self.limb.tips[0])
        thumb = project(self.jp)
        mj.mj_jacSite(self.model, self.data, self.jp, None, self.limb.tips[1])
        index = project(self.jp)
        mj.mj_jacBody(self.model, self.data, self.jp, self.jr, self.limb.base)
        omega = project(self.jr)
        axes = self.data.xmat[self.limb.base].reshape(3, 3).T
        return np.vstack((self.index_weight*index, thumb-index,
                          *[-self.palm_weight*cross_matrix(axis) @ omega for axis in axes],
                          self.wrist_weight * project(self.jp),
                          self.finger_posture_weight * np.eye(len(x), len(x)+len(extra_dofs))[7:]))

    def solve(self, seeds, lower, upper, reference):
        # Weak posture regularization resolves near-equivalent configurations within a pass.
        posture_weight = self.posture_weight
        if np.any(upper < lower-1e-9):
            raise ValueError("inconsistent joint and speed limits")
        free = upper-lower > 1e-11
        fixed = (lower+upper)*0.5
        if not free.any():
            return fixed

        def expand(angles):
            x = fixed.copy()
            x[free] = angles
            return x

        def residual(angles):
            x = expand(angles)
            return np.r_[self.residual(x), posture_weight*(x-reference)]

        regularizer = posture_weight * np.eye(len(lower))
        def jacobian(angles):
            return np.vstack((self.jacobian(expand(angles)), regularizer))[:, free]

        seeds = [np.clip(seed[free], lower[free], upper[free]) for seed in seeds]
        start = min(seeds, key=lambda seed: np.linalg.norm(residual(seed)))
        def optimize(seed):
            return least_squares(residual, seed, jac=jacobian, bounds=(lower[free], upper[free]),
                                 max_nfev=40, ftol=1e-7, gtol=2e-9, xtol=1e-7)

        best = optimize(start)
        if np.linalg.norm(best.fun[:3]) > self.index_weight*0.002:
            for seed in seeds:
                if np.linalg.norm(seed-start) > 0.15 and np.linalg.norm(seed-best.x) > 0.15:
                    alternative = optimize(seed)
                    if alternative.cost < best.cost:
                        best = alternative
        return expand(best.x)


def refine_fingertips(rig, targets, hand_first, geometric, arm_slew, extra_seeds=(),
                      solvers=None, elbow_reference=None):
    trajectory = hand_first.copy()
    # Keep differences in int64 before converting a recording clock to relative seconds.
    seconds = (targets.timestamp_ns - targets.timestamp_ns[0]).astype(float)*1e-9
    for side, limb in enumerate(rig.limbs):
        observed = np.flatnonzero(targets.valid[:, side])
        if not len(observed):
            continue
        solver = solvers[side] if solvers is not None else FingertipIK(rig, limb)
        reference = hand_first[:, solver.qcols]
        initial = hand_first[0, solver.qcols]
        candidates = np.empty((len(observed), 2, len(initial)))
        costs = np.empty((len(observed), 2))
        # The reverse path lets joints prepare for upcoming observations near limits.
        for direction, indices in enumerate((range(len(observed)), reversed(range(len(observed))))):
            previous = None
            for k in indices:
                frame = observed[k]
                solver.set_frame(hand_first[frame], targets.points[frame, side])
                if elbow_reference is not None and np.isfinite(elbow_reference[frame, side]).all():
                    solver.set_elbow_reference(elbow_reference[frame, side])
                lo, hi = solver.limits.copy()
                if previous is None:
                    anchor = initial if direction == 0 and frame > 0 else reference[frame]
                else:
                    anchor = candidates[previous, direction]
                    span = arm_slew*abs(seconds[frame]-seconds[observed[previous]])
                    lo[:7] = np.maximum(lo[:7], anchor[:7]-span)
                    hi[:7] = np.minimum(hi[:7], anchor[:7]+span)
                if observed[0] > 0:
                    # Preserve the initial pose (including a supplied arm prior) during a leading gap.
                    span = arm_slew*seconds[frame]
                    lo[:7] = np.maximum(lo[:7], initial[:7]-span)
                    hi[:7] = np.minimum(hi[:7], initial[:7]+span)
                seeds = [anchor, reference[frame]]
                if solvers is not None:
                    neutral = reference[frame].copy()
                    neutral[:7] = rig.stance[limb.arm_q]
                    seeds.append(neutral)
                if geometric is not None:
                    seeds.append(geometric[frame, solver.qcols])
                seeds.extend(path[frame, solver.qcols] for path in extra_seeds)
                if direction:
                    seeds.append(candidates[k, 0])
                x = solver.solve(seeds, lo, hi, anchor)
                candidates[k, direction] = x
                error = solver.residual(x)
                costs[k, direction] = error @ error
                previous = k

        # Select between the two branches only across velocity-feasible edges.
        parents = np.zeros((len(observed), 2), dtype=int)
        total = costs[0].copy()
        for k in range(1, len(observed)):
            dt = seconds[observed[k]]-seconds[observed[k-1]]
            delta = candidates[k][None, :, :] - candidates[k-1][:, None, :]
            edge = solver.posture_weight**2*np.sum(delta**2, axis=2)
            edge[np.max(np.abs(delta[:, :, :7]), axis=2) > arm_slew*dt + 1e-9] = np.inf
            incoming = total[:, None] + edge
            parents[k] = np.argmin(incoming, axis=0)
            total = costs[k] + incoming[parents[k], np.arange(2)]
        if not np.isfinite(total).any():
            raise RuntimeError("no speed-feasible fingertip trajectory")
        branch = int(np.argmin(total))
        for k in range(len(observed)-1, -1, -1):
            frame = observed[k]
            trajectory[frame, solver.qcols] = candidates[k, branch]
            branch = parents[k, branch]
        # Interpolate unobserved times in actuator space, then reconstruct the coupled joints.
        knots = observed
        columns = limb.arm_q if solver.finger_count == 0 else np.r_[limb.arm_q, limb.motor_q]
        if observed[0] > 0:
            knots = np.r_[0, observed]
            trajectory[0, columns] = hand_first[0, columns]
        for joint in columns:
            trajectory[:, joint] = np.interp(seconds, seconds[knots], trajectory[knots, joint])
        for joint, driver, ratio in limb.followers:
            trajectory[:, joint] = ratio*trajectory[:, limb.motor_q[driver]]
    return trajectory
