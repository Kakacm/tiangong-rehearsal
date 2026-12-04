"""Constant-height support for a standing Tiangong on a horizontal surface."""
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.optimize import minimize_scalar


LIFT_FIELD = "retarget_root_lift_m"
FLOOR = "retarget_support_floor"


def model_lift(model):
    idx = mj.mj_name2id(model, mj.mjtObj.mjOBJ_NUMERIC, LIFT_FIELD)
    return float(model.numeric_data[model.numeric_adr[idx]]) if idx >= 0 else 0.


def sole_heights(rig, data=None):
    """World heights of the lowest collision point of each foot, left then right."""
    model = rig.model
    if data is None:
        data = rig.data()
    collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    heights = []
    for side in ("l", "r"):
        foot = model.body(f"ankle_roll_{side}_link").id
        subtree = np.zeros(model.nbody, bool)
        for body in range(foot, model.nbody):
            subtree[body] = body == foot or subtree[model.body_parentid[body]]
        bottom = []
        for g in np.flatnonzero(subtree[model.geom_bodyid] & collidable):
            up = data.geom_xmat[g].reshape(3, 3)[2]
            radius, half, _ = size = model.geom_size[g]
            kind = model.geom_type[g]
            if kind == mj.mjtGeom.mjGEOM_CYLINDER:
                extent = abs(up[2])*half + np.linalg.norm(up[:2])*radius
            elif kind == mj.mjtGeom.mjGEOM_BOX:
                extent = abs(up) @ size
            elif kind == mj.mjtGeom.mjGEOM_SPHERE:
                extent = radius
            elif kind == mj.mjtGeom.mjGEOM_CAPSULE:
                extent = radius+half*abs(up[2])
            elif kind == mj.mjtGeom.mjGEOM_ELLIPSOID:
                extent = np.linalg.norm(size*up)
            elif kind == mj.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[g]
                start = model.mesh_vertadr[mesh]
                extent = -(model.mesh_vert[start:start+model.mesh_vertnum[mesh]] @ up).min()
            else:
                raise ValueError(f"unsupported sole geometry {model.geom(g).name}")
            bottom.append(data.geom_xpos[g, 2]-extent)
        if not bottom:
            raise ValueError(f"no collision geometry on the {side} foot")
        heights.append(min(bottom))
    return np.asarray(heights)


def set_support(xml, base, lift):
    """Encode both the platform and floating-base reference in the local replay MJCF."""
    if not np.isfinite(lift) or lift < 0.:
        raise ValueError("root lift must be finite and nonnegative")
    old_lift = model_lift(base.model)
    world = xml.find("worldbody")
    pelvis_name = base.model.body(base.model.jnt_bodyid[base.model.joint("floating_base").id]).name
    pelvis = world.find(f"body[@name='{pelvis_name}']")
    if pelvis is None:
        raise ValueError("the standing root must be a child of world")
    pos = np.array([float(x) for x in pelvis.get("pos", "0 0 0").split()])
    pos[2] += lift-old_lift
    pelvis.set("pos", " ".join(map(str, pos)))
    custom = xml.find("custom")
    if custom is None:
        custom = ET.SubElement(xml.getroot(), "custom")
    field = custom.find(f"numeric[@name='{LIFT_FIELD}']")
    if field is None:
        field = ET.SubElement(custom, "numeric", name=LIFT_FIELD)
    field.set("data", str(float(lift)))
    floor = world.find(f"geom[@name='{FLOOR}']")
    if floor is None:
        floor = ET.SubElement(world, "geom", name=FLOOR, type="plane", size="3 3 0.02",
                              group="0", contype="1", conaffinity="1", rgba="0.27 0.30 0.32 1")
    floor.set("pos", f"0 0 {sole_heights(base).min()+lift-old_lift:.17g}")


def optimal_lift(robot, goal):
    """Nonnegative constant offset minimizing the mean 3-D distance for these optical paths."""
    delta = robot[:, :3, 3] - goal[:, :3, 3]
    delta = delta[np.isfinite(delta).all(axis=1)]
    if not len(delta):
        return 0.
    upper = max(0., -delta[:, 2].min())
    if upper < 1e-6:
        return 0.
    xy2 = np.sum(delta[:, :2]**2, axis=1)

    def error(h):
        return np.sqrt(xy2 + (delta[:, 2]+h)**2).mean()

    best = minimize_scalar(error, bounds=(0., upper), method="bounded", options=dict(xatol=1e-7))
    height = min((0., best.x, upper), key=error)
    return float(height) if error(height) < error(0.)-1e-7 else 0.
