"""Replay the exported joints against the original optical labels on their source clock."""
import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .camera_chain import optical_angles
from .head import CAMERA
from .inputs import hands_in_world
from .continuous_arms import checked_rates


def distribution(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(count=0, mean=None, p50=None, p95=None, max=None)
    return dict(count=len(x), mean=float(x.mean()), p50=float(np.median(x)),
                p95=float(np.percentile(x, 95)), max=float(x.max()))


def support_edges(rig, data):
    feet = [rig.model.body(f"ankle_roll_{s}_link").id for s in "lr"]
    points = []
    for g in np.flatnonzero(np.isin(rig.model.geom_bodyid, feet) & (rig.model.geom_contype != 0) &
                            (rig.model.geom_type == mj.mjtGeom.mjGEOM_CYLINDER)):
        offset = data.geom_xmat[g].reshape(3, 3)[:, 2]*rig.model.geom_size[g, 1]
        points.extend([data.geom_xpos[g]-offset, data.geom_xpos[g]+offset])
    return ConvexHull(np.array(points)[:, :2]).equations


def replay(chain, qpos, human, k, valid, fit_valid, source_targets, sew, times):
    rig, n = chain.rig, len(qpos)
    model, d = rig.model, rig.data()
    if n:
        d.qpos[:] = qpos[0]
        mj.mj_kinematics(model, d)
    edges = support_edges(rig, d)
    sites = np.array([limb.tips[:2] for limb in rig.limbs])
    robot = np.tile(np.eye(4), (n, 1, 1))
    tips = np.empty((n, 2, 2, 3))
    palm = np.full((n, 2), np.nan)
    penetration = np.zeros((n, 3))
    margin = np.empty(n)
    sigma = np.empty((n,2))
    chest = chain.chest
    key_gap = np.full((n,2,21),np.nan)
    reach, native_gap, full_gap = (np.full((n,2),np.nan) for _ in range(3))
    cols = np.array([l.arm_q for l in rig.limbs])
    limits = np.array([l.arm_limits.T for l in rig.limbs])
    arm_q = qpos[:,cols]
    joint_margin = np.degrees(np.minimum(arm_q-limits[:,:,0],limits[:,:,1]-arm_q))
    rates = checked_rates(qpos,cols,times,chain.arm_rates)
    jp,jr = np.empty((3,model.nv)),np.empty((3,model.nv))
    tcps = [model.body(f"{l.side}_tcp_link").id for l in rig.limbs]
    for t, q in enumerate(qpos):
        d.qpos[:] = q
        mj.mj_forward(model, d)
        robot[t, :3, 3] = d.body(CAMERA).xpos
        robot[t, :3, :3] = d.body(CAMERA).xmat.reshape(3, 3)
        tips[t] = d.site_xpos[sites]
        pts = chest.points(d,chain.camera,k[t])
        for s,limb in enumerate(rig.limbs):
            mj.mj_jacBody(model,d,jp,jr,tcps[s])
            sigma[t,s] = np.linalg.svd(np.vstack((jp[:,limb.arm_v],.1*jr[:,limb.arm_v])), compute_uv=False)[-1]
            original = min(mj.mj_geomDistance(model,d,chest.geom,g,.5,None) for g in rig.clearance.arm_geoms[s])
            extra = min(mj.mj_geomDistance(model,d,chest.geom,g,.5,None) for g in chest.extra_geoms[s])
            native_gap[t,s],full_gap[t,s] = 1000.*original,1000.*min(original,extra)
            if valid[t,s]:
                key_gap[t,s] = 1000.*chest.distance(pts[s])
                reach[t,s] = np.linalg.norm(source_targets[t,s,0]-d.xpos[chest.shoulder[s]])
        for s in np.flatnonzero(fit_valid[t]):
            goal = rig.limbs[s].hand_target(source_targets[t, s])[0]
            actual = d.xmat[rig.limbs[s].base].reshape(3, 3)
            palm[t,s] = np.degrees(Rotation.from_matrix(actual.T @ goal).magnitude())
        penetration[t, 0] = max(rig.clearance.contact_depths_mm(d)[0].max(),-full_gap[t].min())
        for j, rows in enumerate((rig.clearance.self_contact_rows(d), rig.clearance.hand_contact_rows(d)), 1):
            penetration[t,j] = -1000*d.contact.dist[rows].min(initial=0.)
        margin[t] = -1000*(edges[:, :2] @ d.subtree_com[0, :2]+edges[:, 2]).max()
    local = (tips-robot[:, None, None, :3, 3]) @ robot[:, None, :3, :3]
    raw = k[:, :, [4, 8]]
    world = hands_in_world(raw, human[:, :3, :3], human[:, :3, 3])
    camera_error = 1000*np.linalg.norm(local-raw, axis=-1)
    world_error = 1000*np.linalg.norm(tips-world, axis=-1)
    camera_error[~valid] = world_error[~valid] = np.nan
    # Only flag an interchange already supported by all four FK tips. Keep original labels.
    crossed = 1000*np.linalg.norm(local[:, ::-1]-raw, axis=-1)
    swapped = valid.all(axis=1) & (crossed <= 20.).all(axis=(1,2)) & (camera_error > 20.).any(axis=(1,2))
    hr, rr = human[:, :3, :3], robot[:, :3, :3]
    rv = np.isfinite(hr).all(axis=(1,2))
    axis, rotation = np.full(n, np.nan), np.full(n, np.nan)
    if rv.any():
        rotation[rv] = np.rad2deg(Rotation.from_matrix(rr[rv].transpose(0,2,1) @ hr[rv]).magnitude())
        axis[rv] = np.rad2deg(np.arccos(np.clip((rr[rv, :, 2]*hr[rv, :, 2]).sum(axis=1), -1., 1.)))
    rh, rr_roll = optical_angles(hr)[1], optical_angles(rr)[1]
    roll = np.abs((np.rad2deg(rr_roll-rh)+180.) % 360.-180.)
    delta = robot[:, :3, 3]-human[:, :3, 3]
    pv = np.isfinite(delta).all(axis=1)
    drift = np.full(n, np.nan)
    if pv.any():
        drift[pv] = 1000*np.linalg.norm(delta[pv]-delta[pv].mean(axis=0), axis=1)
    hinge = np.flatnonzero(model.jnt_limited & (model.jnt_type == mj.mjtJoint.mjJNT_HINGE))
    cols = np.r_[model.jnt_qposadr[hinge], chain.q]
    lo, hi = np.vstack((model.jnt_range[hinge], chain.bounds)).T
    violation = np.maximum(0., np.maximum(lo-qpos[:, cols], qpos[:, cols]-hi)).max(axis=1)
    metrics = dict(tip_camera_mm=camera_error, tip_world_mm=world_error, orientation_deg=rotation,
                   roll_deg=roll, optical_axis_deg=axis, optical_center_drift_mm=drift, palm_deg=palm,
                   penetration_mm=penetration.max(axis=1), torso_penetration_mm=penetration[:,0],
                   arm_self_penetration_mm=penetration[:,1], hand_internal_penetration_mm=penetration[:,2],
                   joint_violation_rad=violation, com_margin_mm=margin, sew_status=sew, suspected_hand_swap=swapped,
                   arm_jacobian_sigma_min=sigma,arm_limit_margin_deg=joint_margin,arm_speed_ratio=rates,
                   chest_keypoint_gap_mm=key_gap,wrist_shoulder_m=reach,arm_torso_native_gap_mm=native_gap,
                   arm_torso_full_gap_mm=full_gap)
    return robot, local, metrics
