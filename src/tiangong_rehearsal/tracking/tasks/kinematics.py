"""Differentiable Revo2 FK and signed self-collision geometry used on observed and imagined states."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from ..asset import ASSET, TIPS, region


def rotation(quat_wxyz):
    return Rotation.from_quat(np.asarray(quat_wxyz)[..., [1, 2, 3, 0]]).as_matrix()


def skew(axis):
    x, y, z = axis.unbind(-1)
    zero = x * 0
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))


def wrist_points(c, cr, tips, wp, wr):
    """Express the two fingertips of each hand in its own wrist_roll link frame."""
    world = (tips.flatten(-3, -2) @ cr.mT + c.unsqueeze(-2)).unflatten(-2, (2, 2))
    return (world - wp.unsqueeze(-2)) @ wr


def sole_corners(fk):
    corners = []
    for side in ("l", "r"):
        gid = fk.model.geom(f"ankle_roll_{side}_link_geom_1").id
        vert = mesh_points(fk.model, gid)
        sole = vert[vert[:, 2] <= vert[:, 2].min() + 0.005]
        xy = (sole[:, :2] - sole[:, :2].mean(0)) / np.maximum(np.ptp(sole[:, :2], axis=0), 1e-6)
        tips = np.argmax(xy @ np.array([[1, 1, -1, -1], [1, -1, 1, -1]]), axis=0)
        corners.append(sole[tips])
    return fk.tensor(corners)


def support_geometry(com, sole):
    """Both sole heights and the lateral COM fraction (zero at left, one at right)."""
    left, right = sole[..., :2].mean(-2).unbind(-2)
    axis = right - left
    offset = com[..., :2] - 0.5 * (left + right)
    fraction = 0.5 + (offset * axis).sum(-1) / axis.square().sum(-1).clamp_min(0.10**2)
    return torch.cat((sole[..., 2].amin(-1), fraction.unsqueeze(-1)), dim=-1)


class Kinematics:
    def __init__(self, asset=ASSET, device="cpu", dtype=torch.float32):
        asset = Path(asset)
        self.meta = json.loads((asset / "asset.json").read_bytes())
        self.model = m = mj.MjModel.from_xml_path(str(asset / "robot.xml"))
        self.tensor = lambda arr: torch.as_tensor(np.asarray(arr), device=device, dtype=dtype)
        self.index = lambda arr: torch.as_tensor(arr, device=device, dtype=torch.long)
        self.drives = self.meta["drives"]
        self.mass_fraction = self.tensor(m.body_mass / m.body_mass.sum())[:, None]
        self.inertial_offset = self.tensor(m.body_ipos)
        self.sole_corners = sole_corners(self)
        self.qids = np.asarray([m.joint(n).qposadr[0] for n in self.drives])
        self.tipbody = self.index([m.site(n).bodyid[0] for n in TIPS])
        self.tip_offset = self.tensor([m.site(n).pos for n in TIPS])
        self.camera = m.body("camera_head_link").id
        self.pelvis = m.body("pelvis").id
        self.wrists = [m.body(f"wrist_roll_{side}_link").id for side in ("l", "r")]
        self.body_indices = [
            m.body(n).id
            for n in (
                "pelvis",
                "hip_roll_l_link",
                "knee_pitch_l_link",
                "ankle_roll_l_link",
                "hip_roll_r_link",
                "knee_pitch_r_link",
                "ankle_roll_r_link",
                "waist_pitch_link",
                "shoulder_roll_l_link",
                "elbow_pitch_l_link",
                "wrist_roll_l_link",
                "shoulder_roll_r_link",
                "elbow_pitch_r_link",
                "wrist_roll_r_link",
            )
        ]
        self.layers = []
        order = [0, self.pelvis]
        parents = [self.pelvis]
        while parents:
            children = [i for i in range(1, m.nbody) if m.body_parentid[i] in parents]
            if not children:
                break
            parent = [parents.index(m.body_parentid[i]) for i in children]
            axes, anchors, ids, factors = [], [], [], []
            for i in children:
                ji = m.body_jntadr[i]
                fixed = m.body_jntnum[i] == 0
                name = None if fixed else m.joint(ji).name
                driver, mul = self.meta["followers"].get(name, (name, 1))
                ids.append(0 if fixed else self.drives.index(driver))
                factors.append(0 if fixed else mul)
                axes.append(np.zeros(3) if fixed else m.jnt_axis[ji])
                anchors.append(np.zeros(3) if fixed else m.jnt_pos[ji])
            k = skew(self.tensor(axes))
            self.layers.append(
                (
                    self.index(parent),
                    self.index(ids),
                    self.tensor(factors),
                    self.tensor(m.body_pos[children]),
                    self.tensor(rotation(m.body_quat[children])),
                    self.tensor(anchors),
                    k,
                    k @ k,
                )
            )
            order.extend(children)
            parents = children
        if sorted(order) != list(range(m.nbody)):
            raise ValueError("Expected a single floating pelvis")
        self.order = self.index(np.argsort(order))
        self.identity = torch.eye(3, device=device, dtype=dtype)

    def forward(self, base_p, base_R, q):
        p, R = base_p.unsqueeze(-2), base_R.unsqueeze(-3)
        pp, rr = [torch.zeros_like(p), p], [self.identity.expand_as(R), R]
        for parent, joints, factor, offset, fixed, pivot, k, k2 in self.layers:
            angle = (q[..., joints] * factor)[..., None, None]
            hinge = self.identity + angle.sin() * k + (1 - angle.cos()) * k2
            origin = offset + (fixed @ ((self.identity - hinge) @ pivot[..., None])).squeeze(-1)
            rp = R[..., parent, :, :]
            p = p[..., parent, :] + (rp @ origin.unsqueeze(-1)).squeeze(-1)
            R = rp @ fixed @ hinge
            pp.append(p)
            rr.append(R)
        return torch.cat(pp, -2)[..., self.order, :], torch.cat(rr, -3)[..., self.order, :, :]

    def soles(self, body_p, body_R):
        feet = [3, 6]  # ankle_roll_l_link, ankle_roll_r_link in body_indices
        return body_p[..., feet, :].unsqueeze(-2) + self.sole_corners @ body_R[..., feet, :, :].mT

    def center_of_mass(self, p, R):
        inertial = p + (R @ self.inertial_offset[..., None]).squeeze(-1)
        return (inertial * self.mass_fraction).sum(-2)

    def observations(self, p, R):
        c, rot = p[..., self.camera, :], R[..., self.camera, :, :]
        world = p[..., self.tipbody, :] + (R[..., self.tipbody, :, :] @ self.tip_offset[..., None]).squeeze(
            -1
        )
        in_camera = (world - c.unsqueeze(-2)) @ rot
        return c, rot, in_camera.unflatten(-2, (2, 2))


def mesh_points(model, geom):
    mesh = model.geom_dataid[geom]
    start, size = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    vertices = model.mesh_vert[start : start + size].astype(np.float64)
    return vertices @ rotation(model.geom_quat[geom]).T + model.geom_pos[geom]


def _spheres(vertices, count):
    """Greedily cover the convex surface using inscribed balls sampled along inward rays."""
    hull = ConvexHull(vertices)
    tri = vertices[hull.simplices]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    # Area-weighted Halton points keep densely triangulated seams from dominating the fit.
    from scipy.stats import qmc

    uvw = qmc.Halton(d=3, scramble=False).random(max(256, 12 * count) + 1)[1:]
    face_ids = np.searchsorted(np.cumsum(area) / area.sum(), uvw[:, 0])
    a, b, c = tri[face_ids].transpose(1, 0, 2)
    u = np.sqrt(uvw[:, 1, None])
    face = (1.0 - u) * a + u * (1.0 - uvw[:, 2, None]) * b + u * uvw[:, 2, None] * c
    normals = hull.equations[face_ids, :3]
    # Largest inscribed sphere tangent at each sampled face point. For another
    # support plane m.x+d=0, its admissible radius is -(m.p+d)/(1-m.n).
    tangent = np.full(len(face), np.inf)
    for planes in np.array_split(hull.equations, max(1, len(hull.equations) // 128)):
        lengths = -(face @ planes[:, :3].T + planes[:, 3])
        den = 1.0 - normals @ planes[:, :3].T
        bound = np.divide(lengths, den, out=np.full_like(lengths, np.inf), where=den > 1e-8)
        tangent = np.minimum(tangent, bound.min(1))
    tangent = np.maximum(tangent, 0.0)
    vertices_on_hull = vertices[hull.vertices]
    if len(vertices_on_hull) > 500:
        vertices_on_hull = vertices_on_hull[np.linspace(0, len(vertices_on_hull) - 1, 500, dtype=int)]
    surface = np.concatenate((face, vertices_on_hull))
    center = vertices[hull.vertices].mean(0)
    candidates = np.concatenate([face - normals * tangent[:, None], center[None], vertices_on_hull])
    radius = np.r_[
        tangent,
        -(center @ hull.equations[:, :3].T + hull.equations[:, 3]).max(),
        np.zeros(len(vertices_on_hull)),
    ]
    from scipy.spatial.distance import cdist

    available = cdist(surface, candidates) - radius
    chosen = [radius.argmax()]
    gap = available[:, chosen[0]]
    for _ in range(1, count):
        idx = available[np.argmax(gap)].argmin()
        if idx in chosen:
            break
        chosen.append(idx)
        gap = np.minimum(gap, available[:, idx])
    # Balance the one-sided inscribed approximation on the mesh alone. A Voronoi
    # cell uses half of its median surface deficit to resolve tangent/edge bias.
    residual = available[:, chosen]
    owner = residual.argmin(axis=1)
    fit = np.array(
        [np.median(residual[owner == i, i]) if (owner == i).any() else 0.0 for i in range(len(chosen))]
    )
    return candidates[chosen], radius[chosen] + 0.5 * np.maximum(fit, 0.0)


class CollisionProxy:
    def __init__(self, fk):
        model = fk.model
        self.groups = []
        self.geoms = []
        for part in ("torso", "arm_hand"):
            bodies, centers, radii, geoms = [], [], [], []
            for geom in range(model.ngeom):
                idx = model.geom_bodyid[geom]
                if region(model.body(idx).name) != part or model.geom_contype[geom] == 0:
                    continue
                assert model.geom_type[geom] == mj.mjtGeom.mjGEOM_MESH
                name = model.body(idx).name
                count = (
                    96
                    if part == "torso"
                    else (24 if name.startswith(("elbow", "wrist")) or "base" in name else 6)
                )
                c, r = _spheres(mesh_points(model, geom), count)
                bodies.extend([idx] * len(r))
                centers.extend(c)
                radii.extend(r)
                geoms.append(geom)
            self.groups.append((fk.index(bodies), fk.tensor(centers), fk.tensor(radii)))
            self.geoms.append(geoms)

    def distance(self, p, R):
        centers = [p[..., b, :] + (R[..., b, :, :] @ c[..., None]).squeeze(-1) for b, c, _ in self.groups]
        r1, r2 = (g[2] for g in self.groups)
        # Select the closest pair without retaining its entire distance matrix for BPTT.
        # Its local derivative is the derivative of the minimum away from geometric ties.
        a, b = centers
        batch = a.shape[:-2]
        a, b = a.reshape(-1, len(r1), 3), b.reshape(-1, len(r2), 3)
        if a.is_cuda and a.dtype == torch.float32:
            from .proxy_cuda import nearest

            return nearest(a, b, r1, r2).reshape(batch)
        chunk = max(1, 2_000_000 // (len(r1) * len(r2)))
        values = []
        for aa, bb in zip(a.split(chunk), b.split(chunk)):
            with torch.no_grad():
                d = torch.cdist(aa, bb, compute_mode="donot_use_mm_for_euclid_dist") - r1[:, None] - r2
                pair = d.flatten(1).argmin(1)
                ia, ib = pair // len(r2), pair % len(r2)
            rows = torch.arange(len(aa), device=aa.device)
            values.append(torch.linalg.vector_norm(aa[rows, ia] - bb[rows, ib], dim=-1) - r1[ia] - r2[ib])
        return torch.cat(values).reshape(batch)

    def cost(self, p, R):
        return self.distance(p, R).clamp_max(0).square()

    def mesh_distance(self, model, data):
        return min(
            mj.mj_geomDistance(model, data, a, b, 2.0, None) for a in self.geoms[0] for b in self.geoms[1]
        )
