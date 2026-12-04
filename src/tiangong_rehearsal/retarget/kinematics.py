"""MuJoCo geometry, coupled hand FK, and seven-joint arm IK."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .. import paths
from .support import model_lift


SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
TIP_INDEX = np.array([4, 8, 12, 16, 20])
ARM_NAMES = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch",
             "elbow_yaw", "wrist_pitch", "wrist_roll")
DEFAULT_MODEL = paths.TIANGONG_REVO2 / "mujoco/robot.xml"
DEFAULT_STANCE = paths.CONFIGS / "standing.json"


def unit(vector):
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    if np.any(length < 1e-7) or not np.all(np.isfinite(length)):
        raise ValueError("degenerate palm or finger geometry")
    return vector / length


def palm_axes(wrist, knuckles):
    forward = unit(knuckles.mean(axis=0) - wrist)
    across = knuckles[0] - knuckles[-1]
    lateral = unit(across - forward * (forward @ across))
    return np.column_stack((forward, lateral, np.cross(forward, lateral)))


def fk(model, data):
    mj.mj_kinematics(model, data)
    mj.mj_comPos(model, data)


def standing_pose(model, config):
    q = model.qpos0.copy()
    if str(config) != "mjcf":
        values = json.loads(Path(config).read_text())
        root = model.joint("floating_base").qposadr.item()
        q[root:root + 7] = values["root_xyz_wxyz"]
        q[root+2] += model_lift(model)
        for name, value in values["joints_rad"].items():
            joint = model.joint(name)
            if joint.type.item() != mj.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"{name} is not a hinge")
            q[joint.qposadr.item()] = value
    root = model.joint("floating_base").qposadr.item()
    if not np.isfinite(q).all() or not np.isclose(np.linalg.norm(q[root+3:root+7]), 1):
        raise ValueError("invalid standing pose or root quaternion")
    hinges = np.where(model.jnt_limited)[0]
    values = q[model.jnt_qposadr[hinges]]
    if np.any(values < model.jnt_range[hinges, 0]) or np.any(values > model.jnt_range[hinges, 1]):
        raise ValueError("standing pose exceeds a joint limit")
    return q


class Limb:
    def __init__(self, model, data, side):
        self.model = model
        self.side = side
        self.arm = np.array([model.joint(f"{name}_{side[0]}_joint").id for name in ARM_NAMES])
        self.arm_q = model.jnt_qposadr[self.arm]
        self.arm_v = model.jnt_dofadr[self.arm]
        self.arm_limits = model.jnt_range[self.arm].T
        self.base = model.body(f"{side}_hand_base_link").id
        self.elbow = model.body(f"elbow_pitch_{side[0]}_link").id
        self.prox = [model.body(f"{side}_{digit}_proximal_link").id for digit in DIGITS]
        self.dist = [model.body(f"{side}_{digit}_distal_link").id for digit in DIGITS]
        self.tips = [model.site(f"{side}_{digit}_tip").id
                     for digit in ("thumb", "index", "middle", "ring", "little")]
        drivers = ["thumb_metacarpal"] + [f"{digit}_proximal" for digit in DIGITS]
        joints = [model.joint(f"{side}_{name}_joint").id for name in drivers]
        self.motor_q = model.jnt_qposadr[joints]
        self.motor_limits = model.jnt_range[joints].T.copy()
        self.followers = []
        for j, digit in enumerate(DIGITS):
            distal = model.joint(f"{side}_{digit}_distal_joint").id
            rows = np.where((model.eq_type == mj.mjtEq.mjEQ_JOINT) &
                            (model.eq_obj1id == distal) & (model.eq_obj2id == joints[j+1]))[0]
            if len(rows) != 1:
                raise ValueError(f"missing mimic joint for {side} {digit}")
            coeff = model.eq_data[rows[0], :5]
            if np.any(coeff[[0, 2, 3, 4]] != 0) or coeff[1] <= 0:
                raise ValueError("expected a positive linear Revo2 mimic coupling")
            self.followers.append((model.jnt_qposadr[distal], j+1, coeff[1]))
            lo, hi = model.jnt_range[distal] / coeff[1]
            self.motor_limits[:, j+1] = [max(lo, self.motor_limits[0, j+1]),
                                          min(hi, self.motor_limits[1, j+1])]
        self.hand_q = np.r_[self.motor_q, [q for q, _, _ in self.followers]]
        rot = data.xmat[self.base].reshape(3, 3)
        self.palm_in_base = rot.T @ palm_axes(data.xpos[self.base], data.xpos[self.prox[1:]])

    def set_motors(self, data, angles):
        data.qpos[self.motor_q] = angles
        for follower, driver, multiplier in self.followers:
            data.qpos[follower] = multiplier * angles[driver]

    def hand_target(self, points):
        rotation = palm_axes(points[0], points[[5, 9, 13, 17]]) @ self.palm_in_base.T
        local = (points - points[0]) @ rotation
        bases = [2, 5, 9, 13, 17]
        mids = [3, 6, 10, 14, 18]
        directions = unit(np.concatenate((local[mids] - local[bases],
                                          local[TIP_INDEX] - local[mids])))
        return rotation, local[4] - local[8], directions

    def hand_residual(self, data, base_rotation, pinch, directions, previous, pinch_span_weight):
        tips = data.site_xpos[self.tips]
        bones = np.vstack((data.xpos[self.dist]-data.xpos[self.prox], tips-data.xpos[self.dist]))
        local = (tips[0]-tips[1]) @ base_rotation
        span = [pinch_span_weight*(np.linalg.norm(local)-np.linalg.norm(pinch))] if pinch_span_weight else []
        return np.r_[3.*(local-pinch), span, (0.025*(unit(bones) @ base_rotation-directions)).ravel(),
                     0.002*(data.qpos[self.motor_q]-previous)]

    def fit_hand(self, data, pinch, directions, *, pinch_span_weight=0.):
        previous = data.qpos[self.motor_q].copy()
        # The palm comes before the finger joints, so its rotation stays constant here.
        world_to_local_rows = data.xmat[self.base].reshape(3, 3).copy()

        def residual(angles):
            self.set_motors(data, angles)
            mj.mj_kinematics(self.model, data)
            return self.hand_residual(data, world_to_local_rows, pinch, directions, previous, pinch_span_weight)

        result = least_squares(residual, previous, method="dogbox", bounds=self.motor_limits,
                               max_nfev=18, ftol=1e-5, xtol=1e-5, gtol=1e-7)
        self.set_motors(data, result.x)
        fk(self.model, data)
        return result.x

    def solve_arm(self, data, target, goal_rot, anchor, elbow_prior=None, max_step=None, iterations=35, bounds=None):
        """Damped, box-constrained differential IK at the wrist or the solved index site."""
        m = self.model
        jacp = np.empty((3, m.nv))
        jacr = np.empty_like(jacp)
        index_anchor = anchor == "index"
        rot_weight = 0.085
        previous = data.qpos[self.arm_q].copy()
        lo, hi = self.arm_limits
        if bounds is not None:
            lo, hi = np.maximum(lo, bounds[0]), np.minimum(hi, bounds[1])
        if max_step is not None:
            lo, hi = np.maximum(lo, previous-max_step), np.minimum(hi, previous+max_step)

        def error():
            pos = data.site_xpos[self.tips[1]] if index_anchor else data.xpos[self.base]
            rotation = data.xmat[self.base].reshape(3, 3)
            angle = Rotation.from_matrix(goal_rot @ rotation.T).as_rotvec()
            return np.r_[target - pos, rot_weight * angle]

        for _ in range(iterations):
            fk(m, data)
            residual = error()
            if np.linalg.norm(residual[:3]) < 0.0002 and np.linalg.norm(residual[3:]) < 0.0004:
                break
            if index_anchor:
                mj.mj_jacSite(m, data, jacp, None, self.tips[1])
                mj.mj_jacBody(m, data, None, jacr, self.base)
            else:
                mj.mj_jacBody(m, data, jacp, jacr, self.base)
            jac = np.vstack((jacp[:, self.arm_v], rot_weight * jacr[:, self.arm_v]))
            q = data.qpos[self.arm_q].copy()
            free = np.ones(len(q), dtype=bool)
            # A saturated joint can release in the next iteration if the gradient reverses.
            for _ in range(len(q)):
                if not free.any():
                    break
                J = jac[:, free]
                inverse = np.linalg.solve(J.T @ J + 0.012**2 * np.eye(J.shape[1]), J.T)
                dq = inverse @ residual
                secondary = 0.025 * (previous - q)[free]
                if elbow_prior is not None:
                    mj.mj_jacBody(m, data, jacp, None, self.elbow)
                    secondary += 0.3 * jacp[:, self.arm_v[free]].T @ (elbow_prior - data.xpos[self.elbow])
                dq += (np.eye(J.shape[1]) - inverse @ J) @ secondary
                blocked = ((q[free] <= lo[free]+1e-8) & (dq < 0)) | ((q[free] >= hi[free]-1e-8) & (dq > 0))
                if not blocked.any():
                    break
                free[np.flatnonzero(free)[blocked]] = False
            if not free.any():
                break
            step = np.zeros_like(q)
            step[free] = dq
            step *= min(1.0, 0.25 / max(np.max(np.abs(step)), 1e-12))
            norm_before = residual @ residual
            for scale in (1.0, 0.5, 0.2):
                trial = np.clip(q + scale * step, lo, hi)
                data.qpos[self.arm_q] = trial
                mj.mj_kinematics(m, data)
                err = error()
                if err @ err < norm_before - 1e-13:
                    break
            else:
                data.qpos[self.arm_q] = q
                break
        fk(m, data)
