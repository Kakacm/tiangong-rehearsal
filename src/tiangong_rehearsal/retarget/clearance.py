"""Geometric checks on the fixed torso, independent of the IK objectives."""
import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .kinematics import SIDES


class TorsoClearance:
    def __init__(self, model, data, limbs):
        torso_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "waist_pitch_link")
        self.body = torso_id
        self.default_origin = data.xpos[torso_id].copy()
        self.default_rotation = data.xmat[torso_id].reshape(3, 3).copy()
        collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        self.torso = (model.geom_bodyid == torso_id) & collidable
        arm_roots = {model.jnt_bodyid[limb.arm[0]]: s for s, limb in enumerate(limbs)}
        body_side = np.full(model.nbody, -1, dtype=int)
        root = model.jnt_bodyid[model.joint("floating_base").id]
        robot_body = np.zeros(model.nbody, dtype=bool)
        hand_body = np.zeros(model.nbody, dtype=bool)
        hand_roots = {limb.base for limb in limbs}
        for b in range(1, model.nbody):
            parent = model.body_parentid[b]
            body_side[b] = arm_roots.get(b, body_side[parent])
            robot_body[b] = b == root or robot_body[parent]
            hand_body[b] = b in hand_roots or hand_body[parent]
        self.geom_side = body_side[model.geom_bodyid]
        self.robot_geom = robot_body[model.geom_bodyid]
        self.hand_geom = hand_body[model.geom_bodyid]
        self.arm_geoms = [np.flatnonzero(collidable & (self.geom_side == s)) for s in range(len(limbs))]
        self.hulls = []
        for g in np.flatnonzero(self.torso & (model.geom_type == mj.mjtGeom.mjGEOM_MESH)):
            mesh = model.geom_dataid[g]
            start = model.mesh_vertadr[mesh]
            verts = model.mesh_vert[start:start+model.mesh_vertnum[mesh]].astype(float)
            try:
                planes = ConvexHull(verts).equations
            except QhullError:
                continue
            self.hulls.append((data.geom_xpos[g].copy(), data.geom_xmat[g].reshape(3, 3).copy(),
                               verts.min(axis=0), verts.max(axis=0), planes))

    def in_default_frame(self, points, data):
        local = (points-data.xpos[self.body]) @ data.xmat[self.body].reshape(3, 3)
        return local @ self.default_rotation.T + self.default_origin

    def target_intrusion(self, targets, torso_aligned=None):
        if not self.hulls:
            return {"available": False}
        indices = np.argwhere(targets.valid)
        points = (targets.points[:, :, 8] if torso_aligned is None else torso_aligned)[targets.valid]
        depths = np.zeros(len(points))
        for origin, rotation, lo, hi, planes in self.hulls:
            local = (points-origin) @ rotation
            possible = np.flatnonzero(((local >= lo) & (local <= hi)).all(axis=1))
            for start in range(0, len(possible), 128):
                subset = possible[start:start+128]
                # For an interior point, the nearest supporting plane bounds a feasible displacement.
                depth = -np.max(local[subset] @ planes[:, :3].T + planes[:, 3], axis=1)
                depths[subset] = np.maximum(depths[subset], depth*1000)
        result = dict(available=True, observed_hand_frames=len(points),
                      deeper_than_1mm=int((depths > 1).sum()),
                      max_depth_mm=float(depths.max(initial=0)))
        if result["max_depth_mm"] > 0:
            frame, side = indices[np.argmax(depths)]
            result["deepest"] = dict(frame_index=int(targets.frame_index[frame]), hand=SIDES[side])
        return result

    def contact_depths_mm(self, data):
        """Maximum replayed penetration and the responsible arm geom, for each side."""
        depths, geoms = np.zeros(len(SIDES)), np.full(len(SIDES), -1, dtype=int)
        a, b = data.contact.geom.T
        arm = np.where(self.torso[a], b, a)
        relevant = (self.torso[a] | self.torso[b]) & (data.contact.dist < 0)
        for s in range(len(SIDES)):
            rows = np.flatnonzero(relevant & (self.geom_side[arm] == s))
            if len(rows):
                row = rows[np.argmin(data.contact.dist[rows])]
                depths[s], geoms[s] = -1000*data.contact.dist[row], arm[row]
        return depths, geoms

    def contact_depth_mm(self, data):
        return float(self.contact_depths_mm(data)[0].max())

    def self_contact_rows(self, data):
        """Contacts of an arm with another robot link, excluding geoms within a single hand."""
        a, b = data.contact.geom.T
        left, right = self.geom_side[a], self.geom_side[b]
        within_hand = self.hand_geom[a] & self.hand_geom[b] & (left == right)
        return np.flatnonzero((data.contact.dist < 0) & self.robot_geom[a] & self.robot_geom[b]
                              & ((left >= 0) | (right >= 0)) & ~within_hand)

    def hand_contact_rows(self, data, side=None):
        """Penetrating collision geoms of the same hand, including the finger pads."""
        a, b = data.contact.geom.T
        inside = self.hand_geom[a] & self.hand_geom[b] & (self.geom_side[a] == self.geom_side[b])
        if side is not None:
            inside &= self.geom_side[a] == side
        return np.flatnonzero(inside & (data.contact.dist < 0))
