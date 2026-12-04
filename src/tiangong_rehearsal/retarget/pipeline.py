"""Retarget or score time-aligned trajectories using FK on the complete robot."""
import hashlib
from collections import Counter
from copy import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .clearance import TorsoClearance
from .fingertips import refine_fingertips
from .inputs import aligned_qpos
from .kinematics import Limb, SIDES, fk, standing_pose
from .posture import refine_posture
from .waist import refine_with_waist
from .training import tracking_gate, validate_limits


def save(path, **arrays):
    """Publish complete result files without exposing partial archives."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            if path.suffix == ".npz":
                np.savez_compressed(f, **arrays)
            else:
                f.write((json.dumps(arrays, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def stats(values):
    data = np.asarray(values)
    data = data[np.isfinite(data)]
    if not len(data):
        return {"count": 0, "mean": None, "p95": None, "max": None}
    return dict(count=len(data), mean=float(data.mean()), p95=float(np.percentile(data, 95)), max=float(data.max()))


WAIST_YAW_PITCH = ("yaw", "pitch")
WAIST_AXES = ("yaw", "roll", "pitch")


class Rig:
    def __init__(self, model_path, stance, *, waist_axes=WAIST_YAW_PITCH):
        self.path = Path(model_path).resolve()
        self.model = mj.MjModel.from_xml_path(str(self.path))
        self.stance = standing_pose(self.model, stance)
        self.stance_name = str(stance)
        data = self.data()
        self.limbs = [Limb(self.model, data, side) for side in SIDES]
        self.clearance = TorsoClearance(self.model, data, self.limbs)
        moving = np.concatenate([np.r_[limb.arm_q, limb.hand_q] for limb in self.limbs])
        self.frozen = np.setdiff1d(np.arange(self.model.nq), moving)
        self.leg_q = [self.model.joint(f"{name}_{side}_joint").qposadr.item()
                      for side in ("l", "r") for name in ("hip_pitch", "hip_roll", "hip_yaw",
                                                            "knee_pitch", "ankle_pitch", "ankle_roll")]
        head = data.body("camera_head_link")
        self.world_from_head = np.eye(4)
        self.world_from_head[:3, :3] = head.xmat.reshape(3, 3)
        self.world_from_head[:3, 3] = head.xpos
        self.joint_names = [self.model.joint(i).name for i in range(self.model.njnt)]
        self.upper_q = np.concatenate([np.r_[limb.arm_q, limb.motor_q] for limb in self.limbs])
        name_at_q = {a: name for a, name in zip(self.model.jnt_qposadr, self.joint_names)}
        self.upper_names = [name_at_q[i] for i in self.upper_q]
        self._set_waist_axes(waist_axes)
        self.model_hash = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def _set_waist_axes(self, axes):
        self.waist_axes = tuple(axes)
        if self.waist_axes not in (WAIST_YAW_PITCH, WAIST_AXES):
            raise ValueError("expected waist axes yaw/pitch or yaw/roll/pitch")
        names = [f"waist_{axis}_joint" for axis in self.waist_axes]
        self.waist_joints = np.array([self.model.joint(name).id for name in names])
        self.waist_q = self.model.jnt_qposadr[self.waist_joints]
        self.action_q = np.r_[self.waist_q, self.upper_q]
        self.action_names = names + self.upper_names

    def with_waist_axes(self, axes):
        if tuple(axes) == self.waist_axes:
            return self
        rig = copy(self)
        rig._set_waist_axes(axes)
        return rig

    @classmethod
    def from_report(cls, report):
        return cls(report["model"], report["stance"], waist_axes=report.get("waist_axes", WAIST_YAW_PITCH))

    def waist_configuration(self, range_deg, speed_deg_s):
        angles, speed = np.asarray(range_deg, dtype=float), np.asarray(speed_deg_s, dtype=float)
        if angles.shape not in ((2,), (3,), (4,)) or not np.isfinite(angles).all():
            raise ValueError("waist range expects YAW PITCH, YAW ROLL PITCH, or YAW ROLL PITCH_MIN PITCH_MAX")
        axes = WAIST_YAW_PITCH if len(angles) == 2 else WAIST_AXES
        intervals = np.column_stack((-angles[:len(axes)], angles[:len(axes)]))
        if len(angles) == 4:
            intervals[-1] = angles[-2:]
        if np.any(intervals[:, 0] > intervals[:, 1]):
            raise ValueError("waist ranges must have ordered bounds and symmetric excursions must be nonnegative")
        if speed.shape == (2,) and axes == WAIST_AXES:
            speed = speed[[0, 1, 1]]
        if speed.shape != (len(axes),) or not np.isfinite(speed).all() or np.any(speed <= 0):
            raise ValueError("each active waist axis needs a positive finite speed")
        rig = self.with_waist_axes(axes)
        limits = rig.stance[rig.waist_q, None] + np.deg2rad(intervals)
        mechanical = rig.model.jnt_range[rig.waist_joints]
        limits[:, 0] = np.maximum(limits[:, 0], mechanical[:, 0])
        limits[:, 1] = np.minimum(limits[:, 1], mechanical[:, 1])
        if np.any(limits[:, 0] > limits[:, 1]):
            raise ValueError("waist range does not intersect the model's joint limits")
        return rig, limits, np.deg2rad(speed)

    def data(self):
        d = mj.MjData(self.model)
        d.qpos[:] = self.stance
        fk(self.model, d)
        return d


def arm_prior(path, source_xml, targets, rig):
    source = mj.MjModel.from_xml_path(str(source_xml))
    q = aligned_qpos(path, targets, source)
    pose = np.tile(rig.stance, (len(q), 1))
    for limb in rig.limbs:
        for j in limb.arm:
            name = rig.model.joint(j).name
            src = source.joint(name)
            if src.type.item() != mj.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"incompatible source joint {name}")
            pose[:, rig.model.jnt_qposadr[j]] = q[:, src.qposadr.item()]
        angles = pose[:, limb.arm_q]
        if np.any(angles < limb.arm_limits[0]-1e-6) or np.any(angles > limb.arm_limits[1]+1e-6):
            raise ValueError("prior arm angles exceed target model limits")
        pose[:, limb.arm_q] = np.clip(angles, *limb.arm_limits)
    return pose


def run(rig, targets, out, prior=None, dex_root=None, arm_slew_rad_s=12.0,
        waist_range_deg=(45., 15.), waist_speed_deg_s=(30., 15.), train_p95_mm=5., train_max_mm=20.,
        train_torso_max_mm=None):
    rig, waist_limits, speeds = rig.waist_configuration(waist_range_deg, waist_speed_deg_s)
    waist_active = np.any(waist_limits != rig.stance[rig.waist_q, None], axis=1)
    validate_limits(train_p95_mm, train_max_mm, train_torso_max_mm)
    targets = replace(targets, valid=targets.valid.copy())
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    methods = ["wrist", "index"] + (["prior_arms"] if prior is not None else [])
    dex = None
    if dex_root is not None:
        from .dex import DexArms
        dex = DexArms(dex_root, rig)
        methods.extend(["dex_wrist", "dex_index"])
    dex_status = {method: Counter() for method in ("dex_wrist", "dex_index")}
    states = {name: rig.data() for name in methods}
    n = len(targets.points)
    paths = {name: np.empty((n, rig.model.nq)) for name in methods}
    hand = rig.data()
    input_visible = targets.valid.copy()
    if not np.isfinite(arm_slew_rad_s) or arm_slew_rad_s <= 0:
        raise ValueError("arm slew limit must be positive and finite")
    for t in range(n):
        max_step = None
        if t:
            interval_s = (int(targets.timestamp_ns[t]) - int(targets.timestamp_ns[t-1])) * 1e-9
            max_step = min(np.pi, arm_slew_rad_s * interval_s)
        if prior is not None:
            states["prior_arms"].qpos[:] = prior[t]
            fk(rig.model, states["prior_arms"])
            if t == 0:
                for name in methods:
                    states[name].qpos[:] = prior[0]
        for s, limb in enumerate(rig.limbs):
            if targets.valid[t, s]:
                points = targets.points[t, s]
                try:
                    rotation, pinch, directions = limb.hand_target(points)
                except ValueError:
                    targets.valid[t, s] = False
            if targets.valid[t, s]:
                motors = limb.fit_hand(hand, pinch, directions)
                elbow = None
                if targets.elbows is not None and np.isfinite(targets.elbows[t, s]).all():
                    elbow = targets.elbows[t, s]
                elif prior is not None:
                    elbow = states["prior_arms"].xpos[limb.elbow].copy()
                for name in methods:
                    if name == "prior_arms":
                        continue
                    d = states[name]
                    limb.set_motors(d, motors)
                    anchor = name.removeprefix("dex_")
                    point = points[0] if anchor == "wrist" else points[8]
                    if name.startswith("dex_"):
                        status = dex.solve(rig, d, s, point, rotation, anchor, max_step, elbow, states[anchor])
                        dex_status[name][status] += 1
                    else:
                        limb.solve_arm(d, point, rotation, anchor, elbow_prior=elbow, max_step=max_step)
            if prior is not None:
                limb.set_motors(states["prior_arms"], hand.qpos[limb.motor_q])
        for name in methods:
            paths[name][t] = states[name].qpos
    paths["fingertips"] = refine_fingertips(rig, targets, paths["index"], paths.get("dex_index"), arm_slew_rad_s)
    baseline = "fingertips"
    if waist_active.any():
        baseline = "fingertips_waist"
        paths[baseline] = refine_with_waist(rig, targets, paths["index"], paths.get("dex_index"),
                                            paths["fingertips"], arm_slew_rad_s, waist_limits, speeds)
    primary = "arm_hand"
    paths[primary] = refine_posture(rig, targets, paths["index"], paths[baseline],
                                    paths.get("dex_index"), arm_slew_rad_s, prior)
    target_hash = targets.fingerprint()
    save(out / "targets.npz", **targets.archive())
    report = dict(source_id=targets.source_id, frames=n, duration_s=float(
        (targets.timestamp_ns[-1] - targets.timestamp_ns[0]) * 1e-9), input=targets.metadata,
        model=str(rig.path), model_xml_sha256=rig.model_hash, targets_sha256=target_hash,
        stance=rig.stance_name, arm_slew_rad_s=arm_slew_rad_s,
        input_visible_hand_frames=int(input_visible.sum()), valid_hand_frames=int(targets.valid.sum()),
        degenerate_hand_frames=int((input_visible & ~targets.valid).sum()), methods={},
        primary_method=primary, waist_axes=list(rig.waist_axes), waist_range_deg=list(waist_range_deg),
        waist_limits_deg=np.rad2deg(waist_limits).tolist(), waist_speed_deg_s=np.rad2deg(speeds).tolist(),
        index_targets_inside_torso=rig.clearance.target_intrusion(targets),
        torso_reference="default stance; each method also reports intrusion at its replayed pose")
    if dex_root is not None:
        report["dex_root"] = str(dex_root.resolve())
        report["unobserved_elbow_reference"] = "matched robot numerical IK elbow plane"
    for name, qpos in paths.items():
        enabled = waist_active & (name in ("fingertips_waist", "arm_hand"))
        frozen = np.setdiff1d(rig.frozen, rig.waist_q[enabled])
        if not np.array_equal(qpos[:, frozen], np.broadcast_to(rig.stance[frozen], (n, len(frozen)))):
            raise RuntimeError("fixed-stance invariant failed")
        if enabled.any():
            waist = qpos[:, rig.waist_q]
            dt = np.diff(targets.timestamp_ns).astype(float)*1e-9
            if (np.any(waist < waist_limits[:, 0]-1e-9) or np.any(waist > waist_limits[:, 1]+1e-9)
                    or np.any(np.abs(np.diff(waist, axis=0)) > dt[:, None]*speeds+1e-9)):
                raise RuntimeError("waist excursion or speed invariant failed")
        report["methods"][name], frame_errors = measure(rig, targets, qpos, enabled)
        save(out / f"{name}.npz", qpos=qpos, timestamp_ns=targets.timestamp_ns,
             frame_index=targets.frame_index, valid=targets.valid, source_id=targets.source_id,
             joint_names=rig.joint_names, model_xml_sha256=rig.model_hash, default_qpos=rig.stance,
             targets_sha256=target_hash,
             upper_joint_names=rig.upper_names, upper_qpos_rad=qpos[:, rig.upper_q],
             waist_enabled=enabled, action_joint_names=rig.action_names, action_qpos_rad=qpos[:, rig.action_q],
             **{f"fk_{key}": value for key, value in frame_errors.items()})
        if name in dex_status:
            report["methods"][name]["native_solver_status"] = dict(dex_status[name])
    contact = report["methods"][primary]["arm_torso_contacts"]
    depth = contact["max_penetration_mm"] if contact["available"] else None
    self_depth = report["methods"][primary]["arm_self_contacts"]["max_penetration_mm"] if contact["available"] else None
    report["training_gate"] = tracking_gate(report["methods"][primary]["by_hand"], train_p95_mm,
                                             train_max_mm, depth, train_torso_max_mm, self_depth_mm=self_depth)
    save(out / "report.json", **report)
    return report


def evaluate(rig, targets, qpos, waist_enabled=None, head_enabled=False):
    report, _ = measure(rig, targets, qpos, waist_enabled, head_enabled)
    return report


def measure(rig, targets, qpos, waist_enabled=None, head_enabled=False):
    """Replay the exported angles in fresh MuJoCo data, independent of solver residuals."""
    if waist_enabled is None:
        waist_enabled = np.zeros(len(rig.waist_q), dtype=bool)
    d = rig.data()
    n = len(qpos)
    errors = {key: np.full((n, 2), np.nan) for key in
              ("wrist_mm", "index_mm", "thumb_mm", "pinch_vector_mm", "palm_deg")}
    mimic = 0.0
    side_depth = np.zeros((n, 2))
    contact_geoms = np.full((n, 2), -1, dtype=int)
    elbow_height = np.empty((n, 2))
    self_depth = np.zeros(n)
    hand_depth = np.zeros((n, 2))
    worst_self_pair = None
    deepest = 0.
    torso_aligned = np.empty((n, 2, 3)) if np.any(waist_enabled) else None
    for t, pose in enumerate(qpos):
        d.qpos[:] = pose
        # Full forward pass also refreshes MuJoCo's site transforms from the archived qpos.
        mj.mj_forward(rig.model, d)
        side_depth[t], contact_geoms[t] = rig.clearance.contact_depths_mm(d)
        hand_rows = rig.clearance.hand_contact_rows(d)
        if len(hand_rows):
            sides = rig.clearance.geom_side[d.contact.geom[hand_rows, 0]]
            np.maximum.at(hand_depth[t], sides, -1000*d.contact.dist[hand_rows])
        rows = rig.clearance.self_contact_rows(d)
        if len(rows):
            hit = rows[np.argmin(d.contact.dist[rows])]
            self_depth[t] = -1000*d.contact.dist[hit]
            if self_depth[t] > deepest:
                deepest = self_depth[t]
                worst_self_pair = [rig.model.body(rig.model.geom_bodyid[g]).name for g in d.contact.geom[hit]]
        torso_up = d.xmat[rig.clearance.body].reshape(3, 3)[:, 2]
        if torso_aligned is not None:
            torso_aligned[t] = rig.clearance.in_default_frame(targets.points[t, :, 8], d)
        for s, limb in enumerate(rig.limbs):
            shoulder = d.xpos[rig.model.jnt_bodyid[limb.arm[0]]]
            elbow_height[t, s] = (d.xpos[limb.elbow]-shoulder) @ torso_up * 1000
            for follower, motor, ratio in limb.followers:
                mimic = max(mimic, abs(pose[follower] - ratio * pose[limb.motor_q[motor]]))
            if not targets.valid[t, s]:
                continue
            p = targets.points[t, s]
            try:
                rot, _, _ = limb.hand_target(p)
            except ValueError:
                continue
            thumb, index = d.site_xpos[limb.tips[:2]]
            values = (d.xpos[limb.base] - p[0], index - p[8], thumb - p[4],
                      (thumb-index) - (p[4]-p[8]))
            for key, delta in zip(("wrist_mm", "index_mm", "thumb_mm", "pinch_vector_mm"), values):
                errors[key][t, s] = np.linalg.norm(delta) * 1000
            angles = rot @ d.xmat[limb.base].reshape(3, 3).T
            errors["palm_deg"][t, s] = np.degrees(Rotation.from_matrix(angles).magnitude())
    valid = np.isfinite(errors["index_mm"])
    arm_q = np.concatenate([limb.arm_q for limb in rig.limbs])
    motor_q = np.concatenate([limb.motor_q for limb in rig.limbs])
    hinges = np.where(rig.model.jnt_limited)[0]
    limits = rig.model.jnt_range[hinges]
    a = qpos[:, rig.model.jnt_qposadr[hinges]]
    violation = np.maximum(np.maximum(limits[:, 0] - a, a - limits[:, 1]), 0)
    root = rig.model.joint("floating_base").qposadr.item()
    movable = rig.waist_q[np.asarray(waist_enabled, dtype=bool)]
    if head_enabled:
        neck = [rig.model.joint(n).qposadr.item() for n in ("head_yaw_joint", "head_pitch_joint")]
        movable = np.r_[movable, neck]
    frozen = np.setdiff1d(rig.frozen, movable)
    result = dict(pooled={k: stats(v) for k, v in errors.items()},
                  by_hand={side: {k: stats(v[:, s]) for k, v in errors.items()} for s, side in enumerate(SIDES)},
                  observed_hand_frames=int(valid.sum()), total_hand_frames=n*2,
                  index_over_20mm_fraction=float((errors["index_mm"][valid] > 20).mean()) if valid.any() else None,
                  frozen_qpos_max_abs=float(np.max(np.abs(qpos[:, frozen]-rig.stance[frozen]))),
                  leg_drift_max_rad=float(np.abs(qpos[:, rig.leg_q]-rig.stance[rig.leg_q]).max()),
                  root_xyz_drift_max_m=float(np.linalg.norm(qpos[:, root:root+3]-rig.stance[root:root+3], axis=1).max()),
                  max_joint_limit_violation_rad=float(violation.max()),
                  frames_with_joint_limit_violations=int(np.any(violation > 1e-7, axis=1).sum()),
                  max_mimic_error_rad=float(mimic))
    result["within_1mm_hand_frames"] = dict(index=int((errors["index_mm"][valid] <= 1).sum()),
                                             thumb=int((errors["thumb_mm"][valid] <= 1).sum()),
                                             both=int(((errors["index_mm"][valid] <= 1) &
                                                       (errors["thumb_mm"][valid] <= 1)).sum()))
    torso_depth = side_depth.max(axis=1)
    result["arm_torso_contacts"] = dict(available=bool(rig.clearance.torso.any() and
                                                       all(len(g) for g in rig.clearance.arm_geoms)), frames=n,
                                         frames_deeper_than_1mm=int((torso_depth > 1).sum()),
                                         frames_deeper_than_5mm=int((torso_depth > 5).sum()), by_hand={},
                                         max_penetration_mm=float(torso_depth.max(initial=0)))
    for s, side in enumerate(SIDES):
        depth = side_depth[:, s]
        above = depth > 5
        worst = int(depth.argmax())
        summary = dict(max_penetration_mm=float(depth[worst]), frames_deeper_than_5mm=int(above.sum()),
                       observed_frames_deeper_than_5mm=int((above & valid[:, s]).sum()))
        if depth[worst] > 0:
            body = rig.model.geom_bodyid[contact_geoms[worst, s]]
            summary.update(worst_frame_index=int(targets.frame_index[worst]), worst_arm_link=rig.model.body(body).name)
        result["arm_torso_contacts"]["by_hand"][side] = summary
    if torso_depth.max() > 0:
        result["arm_torso_contacts"]["worst_frame_index"] = int(targets.frame_index[np.argmax(torso_depth)])
    result["arm_self_contacts"] = dict(frames=n, frames_deeper_than_5mm=int((self_depth > 5).sum()),
                                        max_penetration_mm=deepest)
    result["hand_internal_contacts"] = dict(frames=n, max_penetration_mm=float(hand_depth.max()),
        frames_deeper_than_5mm=int((hand_depth.max(axis=1) > 5).sum()),
        max_by_hand_mm={side: float(hand_depth[:, s].max()) for s, side in enumerate(SIDES)})
    if worst_self_pair is not None:
        result["arm_self_contacts"].update(worst_frame_index=int(targets.frame_index[np.argmax(self_depth)]),
                                           worst_links=worst_self_pair)
    if valid.any():
        frame, side = np.unravel_index(np.nanargmax(errors["index_mm"]), valid.shape)
        result["worst_index"] = dict(frame_index=int(targets.frame_index[frame]), hand=SIDES[side],
                                     timestamp_ns=int(targets.timestamp_ns[frame]),
                                     mm=float(errors["index_mm"][frame, side]))
    dt = np.diff(targets.timestamp_ns).astype(float) * 1e-9
    result["index_targets_inside_torso"] = rig.clearance.target_intrusion(targets, torso_aligned)
    result["waist"] = {}
    for axis, q in zip(rig.waist_axes, rig.waist_q):
        angle = np.rad2deg(qpos[:, q]-rig.stance[q])
        result["waist"][axis] = dict(min_deg=float(angle.min()), max_deg=float(angle.max()),
                                     max_speed_deg_s=float(np.max(np.abs(np.diff(angle))/dt, initial=0)))
    for part, cols in (("arm", arm_q), ("hand_motor", motor_q)):
        steps = np.abs(np.diff(qpos[:, cols], axis=0))
        result[part + "_max_joint_step_rad"] = stats(steps.max(axis=1))
        result[part + "_max_joint_speed_rad_s"] = stats(steps.max(axis=1) / dt)
    errors["arm_torso_penetration_mm"] = torso_depth
    errors["arm_torso_penetration_by_hand_mm"] = side_depth
    errors["arm_self_penetration_mm"] = self_depth
    errors["hand_internal_penetration_mm"] = hand_depth.max(axis=1)
    errors["elbow_height_over_shoulder_mm"] = elbow_height
    return result, errors
