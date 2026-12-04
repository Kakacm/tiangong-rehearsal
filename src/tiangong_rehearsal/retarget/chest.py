"""Camera-anchored hand labels and the torso collision mesh, in the torso frame."""
import numpy as np
from scipy.optimize import brentq
from scipy.spatial import ConvexHull, cKDTree


CLEARANCE_M, REACH_M = .05, .42


class ChestGeometry:
    def __init__(self, rig):
        m, d = rig.model, rig.data()
        self.body = rig.clearance.body
        self.geom, = np.flatnonzero(rig.clearance.torso)
        g = self.geom
        mid = m.geom_dataid[g]
        start = m.mesh_vertadr[mid]
        v = m.mesh_vert[start:start+m.mesh_vertnum[mid]].astype(float)
        torso_rot = d.xmat[self.body].reshape(3, 3)
        self.vertices = ((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - d.xpos[self.body]) @ torso_rot)
        self.planes = ConvexHull(self.vertices).equations
        # Equal-norm embedding: nearest plane vector maximizes n·point + offset exactly.
        v = self.planes.copy()
        v[:, 3] /= .25
        norm2 = (v*v).sum(1)
        self.tree = cKDTree(np.column_stack((v, np.sqrt(np.maximum(0., norm2.max()-norm2)))))
        self.shoulder = np.array([m.body(f"shoulder_roll_{s}_link").id for s in "lr"])
        self.shoulder_pos = (d.xpos[self.shoulder]-d.xpos[self.body]) @ torso_rot
        self.extra_geoms = [np.array([m.geom(f"{j}_{s}_link_visual_0").id for j in
                             ("elbow_yaw","wrist_pitch","wrist_roll")]) for s in "lr"]

    def distance(self, points):
        q = np.empty((*points.shape[:-1],5))
        q[..., :3], q[..., 3], q[..., 4] = points, .25, 0.
        _, idx = self.tree.query(q)
        planes = self.planes[idx]
        return np.sum(points*planes[..., :3], axis=-1)+planes[..., 3]

    def points(self, data, camera, k):
        r = data.xmat[self.body].reshape(3,3)
        return (k @ data.xmat[camera].reshape(3,3).T+(data.xpos[camera]-data.xpos[self.body])) @ r

    def lean(self, chain, rule, k, valid):
        base = rule[2]
        top = min(chain.bounds[2,1], base+rule[4]-chain.bounds[4,0])
        if not valid.any() or top <= base:
            return base
        q = rule.copy()
        keys = k[valid]
        def values(lean):
            q[2], q[4] = lean, base+rule[4]-lean
            chain.pose(q)
            points = self.points(chain.data, chain.camera, keys)
            reach = np.linalg.norm(points[:, 0]-self.shoulder_pos[valid], axis=1).max()
            return self.distance(points).min(), reach
        clearance, reach = values(base)
        if reach > REACH_M or clearance >= CLEARANCE_M:
            return base
        best, best_clear = base, clearance
        prev = base
        # Scan in increasing lean, then solve the first clearance/reach boundary continuously.
        for x in np.linspace(base,top,1+int(np.ceil((top-base)/np.deg2rad(1.))))[1:]:
            clearance, reach = values(x)
            if reach > REACH_M:
                x = brentq(lambda a: values(a)[1]-REACH_M, prev,x,xtol=1.e-9)
                clearance = values(x)[0]
            if clearance >= CLEARANCE_M:
                return brentq(lambda a: values(a)[0]-CLEARANCE_M,prev,x,xtol=1.e-9)
            if clearance > best_clear:
                best_clear, best = clearance, x
            if reach > REACH_M:
                break
            prev = x
        return best
