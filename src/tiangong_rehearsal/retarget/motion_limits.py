"""Project actuator trajectories on their native times and the 50 Hz tracking clock."""
import numpy as np
from scipy import sparse
from .temporal import linear_projection

from .continuous_arms import JUMP_FRACTION

CONTROL_NS = 20_000_000
PROFILE = "bounded_motion_v1"


def _velocity(t):
    dt = np.diff(t)
    return sparse.diags((-1/dt, 1/dt), (0, 1), shape=(len(dt), len(t)), format="csr")


def _control_interpolator(timestamp_ns):
    grid = np.arange(timestamp_ns[0], timestamp_ns[-1]+1, CONTROL_NS, dtype=np.int64)
    right = np.clip(np.searchsorted(timestamp_ns, grid), 1, len(timestamp_ns)-1)
    alpha = (grid-timestamp_ns[right-1])/(timestamp_ns[right]-timestamp_ns[right-1])
    rows = np.arange(len(grid))
    return sparse.csr_matrix((np.r_[1-alpha, alpha], (np.r_[rows, rows], np.r_[right-1, right])),
                             shape=(len(grid), len(timestamp_ns)))


def fit_drives(q, operators, limits):
    """Minimize total absolute change subject to the supplied derivative and angle bounds."""
    n = len(q)
    if not operators:
        return q.copy()
    eye = sparse.eye(n, format="csr")
    derivatives = sparse.vstack(operators, format="csr")
    empty = sparse.csr_matrix(derivatives.shape)
    constraints = sparse.bmat([[derivatives, empty], [-derivatives, empty], [eye, -eye], [-eye, -eye]], format="csr")
    result = q.copy()
    for j, target in enumerate(q.T):
        cap = np.concatenate([np.full(op.shape[0], limit[j]) for op,limit in zip(operators, limits, strict=True)])
        if np.all(np.abs(derivatives @ target) <= cap + 1.e-8):
            continue
        fit = linear_projection(np.r_[np.zeros(n), np.ones(n)], A_ub=constraints, b_ub=np.r_[cap, cap, target, -target],
                                bounds=[(target.min(), target.max())]*n + [(0, None)]*n)
        if not fit.success or np.any(np.abs(derivatives @ fit.x[:n]) > cap + 2.e-6):
            raise ValueError(f"Unverified temporal trajectory for motor {j}: {fit.message}")
        result[:, j] = fit.x[:n]
    return result


def bounded_motion(rig, qpos, timestamp_ns, arm_rates, finger_rates, arm_acceleration):
    clock = np.asarray(timestamp_ns, dtype=np.int64)
    if (not np.isfinite(arm_acceleration) or arm_acceleration <= 0 or len(clock) != len(qpos)
            or not len(clock) or np.any(np.diff(clock) <= 0)):
        raise ValueError("Expected increasing timestamps and a positive arm acceleration")
    arm_columns = np.concatenate([limb.arm_q for limb in rig.limbs])
    hand_columns = np.concatenate([limb.motor_q for limb in rig.limbs])
    arm = qpos[:,arm_columns]
    hand = qpos[:,hand_columns]
    source_accel = np.zeros_like(arm)
    finger_ratio = np.zeros_like(hand)
    control_peak = 0.
    result = qpos.copy()
    if len(clock) > 1:
        seconds = (clock-clock[0])*1.e-9
        velocity = _velocity(seconds)
        operators = [velocity]
        bounds = [JUMP_FRACTION * np.ravel(arm_rates)]
        if len(clock)>2:
            acceleration = _velocity((seconds[:-1]+seconds[1:])*.5) @ velocity
            operators.append(acceleration)
            bounds.append(np.full(arm.shape[1], arm_acceleration))
        interp = _control_interpolator(clock)
        if interp.shape[0]>2:
            control_accel = (interp[2:]-2*interp[1:-1]+interp[:-2])/(CONTROL_NS*1.e-9)**2
            operators.append(control_accel)
            bounds.append(np.full(arm.shape[1],arm_acceleration))
        arm = fit_drives(arm, operators, bounds)
        hand = fit_drives(hand, [velocity], [np.ravel(finger_rates)])
        result[:,arm_columns] = arm
        result[:,hand_columns] = hand
        if len(clock)>2:
            source_accel[2:] = acceleration @ arm
        if interp.shape[0]>2:
            control_peak = float(np.max(np.abs(control_accel @ arm)))
        finger_ratio[1:] = np.abs(velocity @ hand)/np.ravel(finger_rates)
    for limb in rig.limbs:
        for follower, driver, ratio in limb.followers:
            result[:,follower] = ratio*result[:,limb.motor_q[driver]]
    return result, dict(arm_acceleration_rad_s2=source_accel.reshape(len(arm),2,7),
                        finger_speed_ratio=finger_ratio.reshape(len(hand),2,6)), control_peak
