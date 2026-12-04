"""Compare fixed, camera-following, and relative head motion on an existing body replay."""
import hashlib
import json
import os
import warnings
from pathlib import Path
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .. import paths
from .inputs import aligned_qpos, episode_files, frame_vectors, load_points, rigid_matrix
from .pipeline import Rig, save, stats
from .support import set_support


NECK = ("head_yaw_joint", "head_pitch_joint")
CAMERA = "camera_head_link"
DEFAULT_NECK_URDF = paths.TIANGONG_NECK_URDF
DEFAULT_ROBOT_HEAD = paths.CONFIGS / "robot_head.json"
HEAD_PITCH_POSITIVE = "optical_axis_down"


def head_settings(config_path=DEFAULT_ROBOT_HEAD, urdf=None, pitch_deg=None):
    path = Path(config_path).resolve()
    cfg = json.loads(path.read_text())
    if cfg["head_pitch_positive"] != HEAD_PITCH_POSITIVE:
        raise ValueError("head_pitch_positive must be optical_axis_down for the Tiangong optical frame")
    reference = Path(urdf) if urdf is not None else paths.REPO / cfg["neck_urdf"]
    limits, origins = {}, {}
    for joint, key in zip(NECK, ("head_yaw_range_deg", "head_pitch_range_deg")):
        cli = joint == NECK[1] and pitch_deg is not None
        values = pitch_deg if cli else cfg[key]
        origins[joint] = "--head-pitch-range-deg" if cli else (str(path) if values is not None else "urdf")
        if values is not None:
            limits[joint] = np.deg2rad(values)
    return reference.resolve(), limits, origins


def neck_metadata(bounds, overrides, origins):
    return dict(neck_limits_deg={k: np.rad2deg(v).tolist() for k, v in zip(NECK, bounds)},
                neck_limits_source="config" if overrides else "urdf",
                neck_limits_origin=origins or {k: ("override" if k in (overrides or {}) else "urdf") for k in NECK},
                head_pitch_positive=HEAD_PITCH_POSITIVE)


def articulated_model(base, urdf, destination, *, root_lift_m=None, neck_limits_rad=None):
    """Restore the two verified URDF axes in a local copy of the Silver kinematic model."""
    if destination.resolve() == base.path:
        raise ValueError("the comparison model needs its own output path")
    overrides = {} if neck_limits_rad is None else neck_limits_rad
    if not isinstance(overrides, dict) or set(overrides).difference(NECK):
        raise ValueError("neck limits must be keyed by the neck joint names")
    reference = ET.parse(urdf)
    xml = ET.parse(base.path)
    compiler = xml.getroot().find("compiler")
    for key in ("meshdir", "texturedir"):
        source = base.path.parent/compiler.get(key, compiler.get("assetdir", ""))
        compiler.set(key, os.path.relpath(source, destination.parent))
    speed_limits = []
    for name in (*NECK, "camera_head_joint"):
        joint = reference.find(f"joint[@name='{name}']")
        if joint is None:
            raise ValueError(f"missing {name} in {urdf}")
        child = joint.find("child").get("link")
        body = base.model.body(child)
        origin = joint.find("origin")
        position = np.fromstring(origin.get("xyz"), sep=" ")
        rotation = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
        body_rotation = Rotation.from_quat(np.roll(body.quat, -1)).as_matrix()
        if (base.model.body(body.parentid.item()).name != joint.find("parent").get("link")
                or not np.allclose(body.pos, position, atol=1e-5)
                or not np.allclose(body_rotation, rotation, atol=1e-4)):
            raise ValueError(f"URDF {name} frame differs from the replay model")
        if name not in NECK:
            continue
        if joint.get("type") != "revolute":
            raise ValueError(f"{name} must be revolute in the reference URDF")
        limit = joint.find("limit")
        bounds = np.array([float(limit.get("lower")), float(limit.get("upper"))])
        velocity = float(limit.get("velocity"))
        if not np.isfinite([*bounds, velocity]).all() or bounds[0] >= bounds[1] or velocity <= 0:
            raise ValueError(f"invalid URDF limits for {name}")
        if name in overrides:
            override = np.asarray(overrides[name], dtype=float)
            if override.shape != (2,) or not np.isfinite(override).all() or override[0] >= override[1]:
                raise ValueError(f"invalid neck limit override for {name}, expected two increasing radians")
            if override[0] < bounds[0]-1e-12 or override[1] > bounds[1]+1e-12:
                warnings.warn(f"{name} override {np.rad2deg(override)} deg extends URDF limits "
                              f"{np.rad2deg(bounds)} deg", UserWarning, stacklevel=2)
            bounds = override
        if compiler.get("angle", "degree") == "degree":
            bounds = np.rad2deg(bounds)
        speed_limits.append(velocity)
        link = xml.find(f".//body[@name='{child}']")
        hinge = link.find(f"joint[@name='{name}']")
        if hinge is None:
            if link.find("joint") is not None:
                raise ValueError(f"unexpected joint already attached to {child}")
            hinge = ET.SubElement(link, "joint", name=name)
        hinge.attrib.update(type="hinge", axis=joint.find("axis").get("xyz"), limited="true",
                            range=" ".join(map(str, bounds)))
    if root_lift_m is not None:
        set_support(xml, base, root_lift_m)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as f:
        try:
            xml.write(f, encoding="utf-8")
            f.close()
            os.replace(f.name, destination)
        finally:
            Path(f.name).unlink(missing_ok=True)
    return Rig(destination, base.stance_name, waist_axes=base.waist_axes), np.array(speed_limits)


def recorded_camera(targets):
    """Return the source optical pose in the registered robot world, with separate position/rotation masks."""
    import pyarrow.parquet as pq

    meta = targets.metadata
    if meta.get("registration") != "recording_world_to_workcell":
        raise ValueError("head comparison needs a Human-1M workcell registration")
    _, row, path, _ = episode_files(meta["shard"], meta["episode_index"])
    columns = ["frame_index", "timestamp", "observation.state.camera_rotation", "observation.state.camera_position"]
    table = pq.read_table(path, columns=columns, filters=[("episode_index", "=", meta["episode_index"])]).sort_by("frame_index")
    clock = np.rint(table["timestamp"].to_numpy().astype(float)*1e9).astype(np.int64)
    if (row["episode_id"] != targets.source_id or not np.array_equal(table["frame_index"].to_numpy(), targets.frame_index)
            or not np.array_equal(clock, targets.timestamp_ns) or len(clock) != row["length"]):
        raise ValueError("head observations and body replay must cover the same episode and clock")
    quats = frame_vectors(table[columns[2]].to_pylist(), 4)
    positions = frame_vectors(table[columns[3]].to_pylist(), 3)
    valid_rot = np.isfinite(quats).all(axis=1) & (np.linalg.norm(quats, axis=1) > 1e-6)
    valid_pos = np.isfinite(positions).all(axis=1) & (valid_rot | (positions != 0.).any(axis=1))
    if not valid_rot.any():
        raise ValueError("no valid camera orientation in the episode")
    world = rigid_matrix(meta["robot_world_from_recording"])
    source = np.tile(np.eye(4), (len(clock), 1, 1))
    source[:, :3] = np.nan
    source[valid_rot, :3, :3] = world[:3, :3] @ Rotation.from_quat(quats[valid_rot]).as_matrix()
    source[valid_pos, :3, 3] = positions[valid_pos] @ world[:3, :3].T + world[:3, 3]
    return source, valid_rot, valid_pos


def head_forward(source, mount):
    return (source[:, :3, :3] @ rigid_matrix(mount)[:3, :3].T)[:, :, 2]


def calibrated_head_pose(source, mount):
    """Desired robot head frame from the source lens and T_head_from_source_lens."""
    mount = rigid_matrix(mount)
    head = source.copy()
    head[:, :3, :3] = source[:, :3, :3] @ mount[:3, :3].T
    if np.any(mount[:3, 3]):
        head[:, :3, 3] -= head[:, :3, :3] @ mount[:3, 3]
    return head


def recorded_forward(targets):
    source, valid, _ = recorded_camera(targets)
    return head_forward(source, targets.metadata["head_from_camera"]), valid


def camera_alignment(robot, source, valid_rot, valid_pos):
    """Compare the two optical frames themselves, including optical-axis roll in the SO(3) metric."""
    delta = robot[valid_pos, :3, 3] - source[valid_pos, :3, 3]
    bias = delta.mean(axis=0) if len(delta) else np.zeros(3)
    angles = Rotation.from_matrix(source[valid_rot, :3, :3].transpose(0, 2, 1)
                                  @ robot[valid_rot, :3, :3]).magnitude() if valid_rot.any() else []
    return dict(center_error_mm=stats(1000*np.linalg.norm(delta, axis=1)),
                mean_robot_minus_source_xyz_mm=(1000*bias).tolist() if len(delta) else None,
                center_bias_norm_mm=float(1000*np.linalg.norm(bias)) if len(delta) else None,
                centered_motion_error_mm=stats(1000*np.linalg.norm(delta-bias,axis=1)),
                source_optical_axis_error_deg=stats(optical_errors(robot, source[:, :3, 2], valid_rot)),
                full_rotation_error_deg=stats(np.rad2deg(angles)))


def optical_rays(points, cameras):
    relative = points-cameras[:, None, None, :3, 3]
    local = np.einsum("thkj,tji->thki", relative, cameras[:, :3, :3])
    lengths = np.linalg.norm(local, axis=-1, keepdims=True)
    return np.divide(local, lengths, out=np.full_like(local, np.nan), where=lengths>1e-8)


def fingertip_view(rig, targets, poses, robot_camera, source_camera):
    """Observed and robot fingertip directions, each in its own optical coordinates."""
    data = rig.data()
    sites = np.array([limb.tips[:2] for limb in rig.limbs])
    actual = np.empty((len(poses), 2, 2, 3))
    for t, pose in enumerate(poses):
        data.qpos[:] = pose
        mj.mj_kinematics(rig.model, data)
        actual[t] = data.site_xpos[sites]
    source = optical_rays(targets.points[:, :, [4, 8]], source_camera)
    source[~targets.valid] = np.nan
    return source, optical_rays(actual, robot_camera)


def hand_view_errors(rig, targets, poses, robot_camera, source_camera):
    source, robot = fingertip_view(rig, targets, poses, robot_camera, source_camera)
    error = np.rad2deg(np.arccos(np.clip(np.sum(source*robot, axis=-1), -1., 1.)))
    return stats(error[targets.valid])


def copy_body_path(source, active, poses):
    result = np.tile(active.stance, (len(poses), 1))
    for j in range(source.model.njnt):
        name = source.model.joint(j).name
        if name in NECK:
            continue
        dst = active.model.joint(name)
        if dst.type.item() != source.model.jnt_type[j]:
            raise ValueError(f"joint type differs for {name}")
        begin = source.model.jnt_qposadr[j]
        end = source.model.jnt_qposadr[j+1] if j+1 < source.model.njnt else source.model.nq
        col = dst.qposadr.item()
        result[:, col:col+end-begin] = poses[:, begin:end]
    return result


def desired_neck(active, body, goals, observed):
    """Invert only the optical forward axis, with the frame's actual waist already applied."""
    model, data = active.model, active.data()
    joints = [model.joint(name).id for name in NECK]
    cols = model.jnt_qposadr[joints]
    camera = model.body(CAMERA).id
    ideal = np.full((len(body), 2), np.nan)
    for t in np.flatnonzero(observed):
        data.qpos[:] = body[t]
        data.qpos[cols] = 0.
        mj.mj_kinematics(model, data)
        neutral = data.xmat[camera].reshape(3, 3)[:, 2].copy()
        up = data.xaxis[joints[0]].copy()
        horizontal = neutral - (neutral @ up)*up
        goal = goals[t]
        yaw = np.arctan2(np.cross(horizontal, goal) @ up, horizontal @ goal)
        def direction(q):
            data.qpos[cols] = q
            mj.mj_kinematics(model, data)
            return data.xmat[camera].reshape(3, 3)[:, 2]
        def jac(q):
            ray = direction(q)
            return np.cross(data.xaxis[joints], ray).T
        result = least_squares(lambda q: direction(q)-goal, [yaw, 0.], jac=jac,
                               bounds=([-np.pi, -np.pi/2], [np.pi, np.pi/2]), gtol=1e-10)
        ideal[t] = result.x
    return ideal


def bounded_track(ideal, observed, times, limits, speeds):
    """Offline 100-ms Gaussian smoothing, then per-axis velocity limiting on the recording clock."""
    knots = np.clip(ideal[observed], limits[:, 0], limits[:, 1])
    angles = np.column_stack([np.interp(times, times[observed], series) for series in knots.T])
    smooth = np.empty_like(angles)
    for i, t in enumerate(times):
        start, end = np.searchsorted(times, [t-0.30, t+0.30], side="left")
        weights = np.exp(-0.5*((times[start:end]-t)/0.10)**2)
        smooth[i] = np.average(angles[start:end], axis=0, weights=weights)
        if i:
            step = speeds*(times[i]-times[i-1])
            smooth[i] = np.clip(smooth[i], smooth[i-1]-step, smooth[i-1]+step)
    return np.clip(smooth, limits[:, 0], limits[:, 1])


def relative_pitch_offset(ideal, valid, limits):
    low, high = np.percentile(ideal[valid, 1], [5, 95])
    shift_lo, shift_hi = limits[1, 0]-low, limits[1, 1]-high
    return np.clip(0., shift_lo, shift_hi) if shift_lo <= shift_hi else (shift_lo+shift_hi)*0.5


def camera_path(rig, poses):
    data = rig.data()
    camera = np.tile(np.eye(4), (len(poses), 1, 1))
    optical = data.body(CAMERA)
    for i, pose in enumerate(poses):
        data.qpos[:] = pose
        mj.mj_kinematics(rig.model, data)
        camera[i, :3, :3] = optical.xmat.reshape(3, 3)
        camera[i, :3, 3] = optical.xpos
    return camera


def optical_errors(camera, goals, valid):
    errors = np.full(len(goals), np.nan)
    dots = np.sum(goals[valid]*camera[valid, :3, 2], axis=1)
    errors[valid] = np.rad2deg(np.arccos(np.clip(dots, -1., 1.)))
    return errors


def compare_head(folder, urdf, out, video=False, coordinate_waist=False, *, neck_limits_rad=None, neck_limit_origins=None):
    report = json.loads((folder/"report.json").read_text())
    targets = load_points(folder/"targets.npz")
    base = Rig.from_report(report)
    if targets.fingerprint() != report["targets_sha256"] or base.model_hash != report["model_xml_sha256"]:
        raise ValueError("body report differs from the saved model or targets")
    trajectory = folder/(report["primary_method"]+".npz")
    original = aligned_qpos(trajectory, targets, base.model)
    with np.load(trajectory, allow_pickle=False) as z:
        if str(z["model_xml_sha256"].item()) != base.model_hash or not np.array_equal(z["valid"], targets.valid):
            raise ValueError("body trajectory differs from the saved model or hand observations")
        waist_enabled = z["waist_enabled"]
    goals, valid = recorded_forward(targets)
    out.mkdir(parents=True, exist_ok=True)
    if (out/"report.json").resolve() == (folder/"report.json").resolve():
        raise ValueError("use a separate output directory for the head comparison")
    active, max_speed = articulated_model(base, urdf, out/"robot_head.xml", neck_limits_rad=neck_limits_rad)
    body = copy_body_path(base, active, original)
    joints = [active.model.joint(name).id for name in NECK]
    cols = active.model.jnt_qposadr[joints]
    limits = active.model.jnt_range[joints]
    speeds = np.minimum(max_speed, np.deg2rad([90., 60.]))
    times = (targets.timestamp_ns-targets.timestamp_ns[0]).astype(float)*1e-9
    ideal = desired_neck(active, body, goals, valid)
    # A constant offset preserves the demonstrated pitch changes. It is a pose
    # mapping for imitation, not an estimate of the human camera's mounting angle.
    offset = relative_pitch_offset(ideal, valid, limits)
    tracks = dict(fixed=np.tile(active.stance[cols], (len(body), 1)),
                  absolute=bounded_track(ideal, valid, times, limits, speeds),
                  relative_pitch=bounded_track(ideal+[0., offset], valid, times, limits, speeds))
    result = dict(source_id=targets.source_id, frames=len(body), observed_camera_frames=int(valid.sum()),
                  model=str(active.path), model_xml_sha256=active.model_hash, source_model=str(base.path),
                  body_trajectory=str(trajectory.resolve()), body_trajectory_sha256=hashlib.sha256(trajectory.read_bytes()).hexdigest(),
                  targets_sha256=targets.fingerprint(), smoothing_sigma_s=0.10,
                  source_model_xml_sha256=base.model_hash, reference_urdf=str(urdf.resolve()),
                  reference_urdf_sha256=hashlib.sha256(urdf.read_bytes()).hexdigest(), head_joint_names=list(NECK),
                  limits_deg=np.rad2deg(limits).tolist(), speed_limits_deg_s=np.rad2deg(speeds).tolist(),
                  raw_neck_min_deg=np.rad2deg(ideal[valid].min(axis=0)).tolist(),
                  raw_neck_max_deg=np.rad2deg(ideal[valid].max(axis=0)).tolist(),
                  relative_pitch_offset_deg=float(np.rad2deg(offset)), waist_axes=list(active.waist_axes), methods={})
    result.update(neck_metadata(limits, neck_limits_rad, neck_limit_origins))
    data, reference = active.data(), base.data()
    tips = np.stack([limb.tips for limb in active.limbs])
    base_tips = np.stack([limb.tips for limb in base.limbs])
    original_tips = np.empty((len(original), *base_tips.shape, 3))
    for i, raw in enumerate(original):
        reference.qpos[:] = raw
        mj.mj_kinematics(base.model, reference)
        original_tips[i] = reference.site_xpos[base_tips]
    poses = {}
    arrays = dict(source_id=targets.source_id, frame_index=targets.frame_index, timestamp_ns=targets.timestamp_ns,
                  targets_sha256=targets.fingerprint(), model_xml_sha256=active.model_hash, joint_names=active.joint_names,
                  head_joint_names=NECK, camera_valid=valid, human_forward_world=goals, desired_head_rad=ideal,
                  head_enabled=True, waist_enabled=waist_enabled, head_pitch_positive=HEAD_PITCH_POSITIVE)
    for name, neck in tracks.items():
        poses[name] = body.copy()
        poses[name][:, cols] = neck
    primary = "relative_pitch"
    if coordinate_waist:
        from .head_waist import coordinated_poses
        coordinated, info, hand_errors = coordinated_poses(active, targets, body, poses["absolute"], ideal,
                                                          goals, valid, times, limits, speeds, waist_enabled, report)
        poses.update(coordinated)
        primary = "coordinated"
        result["coordination"] = info
        arrays.update(balanced_qpos=poses["balanced"], action_joint_names=active.action_names,
                      action_qpos_rad=poses[primary][:, active.action_q],
                      **{"fk_"+key: values for key, values in hand_errors.items()})
    result["primary_method"] = primary
    arrays.update(qpos_method=primary, valid=targets.valid)
    for name, pose in poses.items():
        neck = pose[:, cols]
        camera = camera_path(active, pose)
        hand_delta = np.empty((len(pose), len(active.limbs)))
        for i, full in enumerate(pose):
            data.qpos[:] = full
            mj.mj_kinematics(active.model, data)
            hand_delta[i] = 1000*np.linalg.norm(data.site_xpos[tips]-original_tips[i], axis=-1).max(axis=1)
        err = optical_errors(camera, goals, valid)
        at_limit = np.any(np.abs(neck[:, :, None]-limits[None]) <= np.deg2rad(0.05), axis=2)
        result["methods"][name] = dict(optical_axis_error_deg=stats(err),
                                       neck_min_deg=np.rad2deg(neck.min(axis=0)).tolist(),
                                       neck_max_deg=np.rad2deg(neck.max(axis=0)).tolist(),
                                       frames_at_limit=at_limit.sum(axis=0).tolist(),
                                       peak_speed_deg_s=np.rad2deg(np.max(np.abs(np.diff(neck, axis=0))
                                            / np.diff(times)[:, None], axis=0, initial=0.)).tolist(),
                                       max_fingertip_change_mm=float(hand_delta.max()))
        if coordinate_waist:
            result["methods"][name]["max_tip_change_per_hand_frame_mm"] = dict(
                observed=stats(hand_delta[targets.valid]), unobserved=stats(hand_delta[~targets.valid]))
        arrays[name+"_head_rad"] = neck
        arrays[name+"_world_from_camera"] = camera
        arrays[name+"_optical_axis_error_deg"] = err
    save(out/"head_motion.npz", **arrays, qpos=poses[primary], absolute_qpos=poses["absolute"])
    save(out/"report.json", **result)
    if video:
        from .preview import render_trajectories
        modes = (["absolute", "coordinated", "balanced"] if coordinate_waist else list(tracks))
        labels = (["Original waist", "Waist + neck", "Waist + neck, with nodding"] if coordinate_waist else
                  ["Fixed neck", "Camera direction", "Relative pitch"])
        render_trajectories(active, [targets]*3, [poses[name] for name in modes], labels, out/"head_comparison.mp4", "head", goals)
    return result
