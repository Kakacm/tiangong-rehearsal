"""Arm and hand refinement with a measured or inferred elbow and torso clearance."""
import mujoco as mj
import numpy as np

from .fingertips import FingertipIK, refine_fingertips
from .kinematics import fk
from .self_collision import resolve_self_contacts


class ArmHandIK(FingertipIK):
    index_weight = 3.
    palm_weight = 0.085 / np.sqrt(2.)
    wrist_weight = 0.55
    clearance_m = 0.008
    clearance_weight = 25.
    thumb_weight = None

    def __init__(self, rig, side, inferred_elbow_weight=0.25, *, lock_hand=False):
        super().__init__(rig, rig.limbs[side], lock_hand=lock_hand)
        self.thumb_weight = self.index_weight if self.thumb_weight is None else self.thumb_weight
        self.inferred_elbow_weight = inferred_elbow_weight
        self.shoulder = self.model.jnt_bodyid[self.limb.arm[0]]
        self.torso = rig.clearance.body
        upper = self.data.xpos[self.limb.elbow] - self.data.xpos[self.shoulder]
        self.upper_length = np.linalg.norm(upper)
        self.forearm_length = np.linalg.norm(self.data.xpos[self.limb.base] - self.data.xpos[self.limb.elbow])
        self.rest_direction = (upper / self.upper_length) @ self.data.xmat[self.torso].reshape(3, 3)
        # Use the same collidable geoms as the independent replay. The waist is fixed
        # during this arm solve, so the torso endpoint has zero arm Jacobian.
        pairs = [(t, a) for t in np.flatnonzero(rig.clearance.torso) for a in rig.clearance.arm_geoms[side]
                 if ((self.model.geom_contype[t] & self.model.geom_conaffinity[a])
                     or (self.model.geom_contype[a] & self.model.geom_conaffinity[t]))]
        self.torso_geoms, self.arm_geoms = np.array(pairs, dtype=int).reshape(-1, 2).T
        self.pair_bounds = self.model.geom_rbound[self.torso_geoms] + self.model.geom_rbound[self.arm_geoms]

    def set_frame(self, pose, points):
        super().set_frame(pose, points)
        fk(self.model, self.data)
        shoulder = self.data.xpos[self.shoulder]
        axis = points[0] - shoulder
        distance = np.linalg.norm(axis)
        pole = self.data.xmat[self.torso].reshape(3, 3) @ self.rest_direction
        self.elbow_goal = shoulder + self.upper_length*pole
        if distance > 1e-6:
            axis /= distance
            # The shoulder, elbow and wrist form a triangle. Pick its swivel toward
            # this robot's relaxed, elbow-down stance when the source has no elbow.
            span = np.clip(distance, abs(self.upper_length-self.forearm_length)+1e-6,
                           self.upper_length+self.forearm_length)
            along = (self.upper_length**2-self.forearm_length**2+span**2)/(2*span)
            radial = np.sqrt(max(0., self.upper_length**2-along**2))
            across = pole - (pole @ axis)*axis
            self.elbow_goal = shoulder + along*axis + radial*across/max(np.linalg.norm(across), 1e-6)
        self.elbow_weight = self.inferred_elbow_weight
        self._at = None

    def set_elbow_reference(self, point):
        self.elbow_goal = point
        self.elbow_weight = 1.0

    def clearance(self, x):
        if self._at is not None and np.array_equal(x, self._at):
            return self._depth, self._active
        data = self.data
        depth = np.zeros(len(self.arm_geoms))
        active = []
        delta = data.geom_xpos[self.arm_geoms] - data.geom_xpos[self.torso_geoms]
        nearby = np.flatnonzero(np.sum(delta*delta, axis=1) <= (self.pair_bounds+self.clearance_m)**2)
        segment = np.empty(6)
        for i in nearby:
            g = self.arm_geoms[i]
            dist = mj.mj_geomDistance(self.model, data, self.torso_geoms[i], g, self.clearance_m, segment)
            if dist < self.clearance_m:
                depth[i] = self.clearance_weight * (self.clearance_m-dist)
                if abs(dist) > 1e-12:
                    normal = (segment[3:]-segment[:3])/dist
                    active.append((i, self.model.geom_bodyid[g], segment[3:].copy(), normal))
        self._at, self._depth, self._active = x.copy(), depth, active
        return depth, active

    def residual(self, x):
        hand = super().residual(x)
        thumb = self.data.site_xpos[self.limb.tips[0]] - self.points[4]
        return np.r_[hand, self.thumb_weight*thumb,
                     self.elbow_weight*(self.data.xpos[self.limb.elbow]-self.elbow_goal),
                     self.clearance(x)[0]]

    def jacobian(self, x):
        hand = super().jacobian(x)
        mj.mj_jacSite(self.model, self.data, self.jp, None, self.limb.tips[0])
        thumb = self.thumb_weight * (self.jp @ self.velocity_map)
        mj.mj_jacBody(self.model, self.data, self.jp, None, self.limb.elbow)
        elbow = self.elbow_weight * (self.jp @ self.velocity_map)
        clearance = np.zeros((len(self.arm_geoms), len(x)))
        for i, body, point, normal in self.clearance(x)[1]:
            mj.mj_jac(self.model, self.data, self.jp, None, point, body)
            clearance[i] = -self.clearance_weight * normal @ self.jp @ self.velocity_map
        return np.vstack((hand, thumb, elbow, clearance))


def refine_posture(rig, targets, hand_first, baseline, geometric, arm_slew, prior=None, *, inferred_elbow_weight=0.25):
    reference = hand_first.copy()
    reference[:, rig.waist_q] = baseline[:, rig.waist_q]
    elbows = targets.elbows
    if prior is not None:
        elbows = (elbows.copy() if elbows is not None else np.full((len(prior), 2, 3), np.nan))
        data = rig.data()
        for t, pose in enumerate(prior):
            data.qpos[:] = pose
            fk(rig.model, data)
            for s, limb in enumerate(rig.limbs):
                if not np.isfinite(elbows[t, s]).all():
                    elbows[t, s] = data.xpos[limb.elbow]
    posture = refine_fingertips(rig, targets, reference, geometric, arm_slew, extra_seeds=(baseline,),
                             solvers=[ArmHandIK(rig, s, inferred_elbow_weight) for s in range(len(rig.limbs))],
                             elbow_reference=elbows)
    return resolve_self_contacts(rig, targets, posture, arm_slew)
