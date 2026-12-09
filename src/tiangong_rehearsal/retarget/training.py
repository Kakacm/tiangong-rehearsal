"""Whole-episode eligibility, manifest publication, and a manifest-only training reader."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .inputs import load_points
from .kinematics import SIDES


DEFAULT_TORSO_LIMIT_MM = 5.


def validate_limits(p95_mm, max_mm, torso_limit_mm):
    if not (np.isfinite([p95_mm, max_mm]).all() and 0 < p95_mm <= max_mm):
        raise ValueError("training thresholds require 0 < P95 <= maximum in mm")
    if torso_limit_mm is not None and (not np.isfinite(torso_limit_mm) or torso_limit_mm < 0):
        raise ValueError("torso penetration limit must be finite and nonnegative")


def tracking_gate(by_hand, p95_mm=5., max_mm=20., torso_depth_mm=None, torso_limit_mm=None, *,
                  self_depth_mm=None, hand_depth_mm=None):
    if torso_limit_mm is None:
        torso_limit_mm = DEFAULT_TORSO_LIMIT_MM
    validate_limits(p95_mm, max_mm, torso_limit_mm)
    reasons = []
    count = 0
    for side in SIDES:
        for tip in ("index_mm", "thumb_mm"):
            stat = by_hand[side][tip]
            count += stat["count"]
            if stat["count"]:
                for key, limit in (("p95", p95_mm), ("max", max_mm)):
                    value = stat[key]
                    if value is None or not np.isfinite(value) or value > limit:
                        finite = value is not None and np.isfinite(value)
                        reasons.append(dict(hand=side, metric=tip, statistic=key,
                                            value_mm=value if finite else None, limit_mm=limit))
    if count == 0:
        reasons.append({"reason": "no observed fingertips"})
    if torso_depth_mm is None or not np.isfinite(torso_depth_mm) or torso_depth_mm < 0:
        reasons.append({"reason": "no valid arm-to-torso penetration measurement"})
    elif torso_depth_mm > torso_limit_mm:
        reasons.append(dict(metric="arm_torso_penetration_mm", statistic="max",
                            value_mm=torso_depth_mm, limit_mm=torso_limit_mm))
    if self_depth_mm is None or not np.isfinite(self_depth_mm) or self_depth_mm < 0:
        reasons.append({"reason": "no valid robot self-contact measurement"})
    elif self_depth_mm > torso_limit_mm and (torso_depth_mm is None or self_depth_mm > torso_depth_mm):
        reasons.append(dict(metric="arm_self_penetration_mm", statistic="max",
                            value_mm=self_depth_mm, limit_mm=torso_limit_mm))
    if hand_depth_mm is not None:
        if not np.isfinite(hand_depth_mm) or hand_depth_mm < 0:
            reasons.append({"reason": "no valid within-hand penetration measurement"})
        elif hand_depth_mm > torso_limit_mm:
            reasons.append(dict(metric="hand_internal_penetration_mm", statistic="max",
                                value_mm=hand_depth_mm, limit_mm=torso_limit_mm))
    return dict(eligible=not reasons, p95_limit_mm=p95_mm, max_limit_mm=max_mm,
                torso_limit_mm=torso_limit_mm, self_limit_mm=torso_limit_mm, reasons=reasons)


def file_digest(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024*1024), b""):
        digest.update(block)
    return digest.hexdigest()


V01_REASONS = {name: 1 << i for i, name in enumerate((
    "no_hand", "camera_invalid", "fingertip", "orientation", "optical_center_drift",
    "collision", "joint_limit", "suspected_hand_swap", "degenerate_hand", "joint_jump"))}


def v01_gate(valid, fit_valid, camera_valid, metrics, *, motion_profile=None):
    """Evaluate the whole observed tip distribution before applying any frame masks."""
    tips = metrics["tip_camera_mm"]
    from .motion_limits import PROFILE
    if motion_profile not in (None, PROFILE):
        raise ValueError(f"Unknown motion profile {motion_profile}")
    bounded = motion_profile == PROFILE
    observed = tips[valid & fit_valid] if bounded else tips[valid]
    finite = np.isfinite(observed).all()
    p95 = float(np.percentile(observed, 95)) if len(observed) and finite else None
    p95_ok = p95 is not None and p95 <= 5.
    accepted = p95_ok
    quality = {}
    if bounded:
        counts = {str(mm):int(np.sum(observed<=mm)) for mm in (1, 5, 10, 20)}
        accepted = bool(finite and observed.size and 2*counts["10"]>observed.size)
        quality = dict(segment_quality_ok=accepted, tip_counts_within_mm=counts,
                       frames_with_tip_over_20mm=int(((tips>20.) & (valid & fit_valid)[:,:,None]).any(axis=(1,2)).sum()))
    hand_ok = valid.any(axis=1) & camera_valid
    failures = dict(no_hand=~valid.any(axis=1), camera_invalid=~camera_valid,
                    fingertip=((tips > 20.) & valid[:, :, None]).any(axis=(1, 2)),
                    orientation=metrics["orientation_deg"] > 5.,
                    optical_center_drift=metrics["optical_center_drift_mm"] > 50.,
                    collision=metrics["penetration_mm"] > 5.,
                    joint_limit=metrics["joint_violation_rad"] > 1e-7,
                    suspected_hand_swap=metrics["suspected_hand_swap"],
                    degenerate_hand=(valid & ~fit_valid).any(axis=1))
    if "joint_jump" in metrics:
        rates = metrics["arm_speed_ratio"]
        if not np.isfinite(rates).all() or rates.max() > 1.+1e-7:
            raise ValueError("invalid exported arm velocity ratio")
        failures["joint_jump"] = metrics["joint_jump"] | (rates > .5+1e-7).any(axis=(1,2))
    if bounded:
        failures["fingertip"] = np.zeros(len(valid), dtype=bool)
        finger_rates = metrics["finger_speed_ratio"]
        if not np.isfinite(finger_rates).all() or finger_rates.max() > 1.+2.e-6:
            raise ValueError("Exported fingers exceed the rated drive speed")
    reasons = np.zeros(len(valid), np.uint16)
    for k, bad in failures.items():
        reasons[bad] |= V01_REASONS[k]
    usable = (reasons == 0) & accepted
    return hand_ok, usable, reasons, dict(segment_p95_ok=p95_ok, p95_mm=p95, **quality,
              max_mm=float(observed.max()) if len(observed) and finite else None,
              valid_tip_observations=int(observed.size), tip_mask_fraction=float(failures["fingertip"].mean()),
              individually_usable_frames=int((reasons == 0).sum()), usable_frames=int(usable.sum()),
              usable_fraction_of_retained=float(usable.mean()), failure_frames={k: int(v.sum()) for k,v in failures.items()})


def archive_max_depth(archive, field, frames):
    if field in archive:
        depth = archive[field]
        if depth.shape == (frames,) and frames > 0 and np.isfinite(depth).all() and np.all(depth >= 0):
            return float(depth.max())
    return None


def archive_self_depth(archive, frames, folder):
    field = "fk_arm_self_penetration_mm"
    if field in archive:
        return archive_max_depth(archive, field, frames)
    # Old archives have only a torso trace. Replay their hash-identified robot to
    # evaluate the rest of the body before accepting the complete episode.
    import mujoco as mj
    from .pipeline import Rig
    report_path = folder/"report.json"
    if not report_path.is_file() or "model_xml_sha256" not in archive or "qpos" not in archive:
        return None
    report = json.loads(report_path.read_text())
    if not Path(report["model"]).is_file():
        return None
    rig = Rig.from_report(report)
    qpos = archive["qpos"]
    if (rig.model_hash != str(archive["model_xml_sha256"].item())
            or qpos.shape != (frames, rig.model.nq) or not np.isfinite(qpos).all()):
        return None
    maximum = 0.
    data = rig.data()
    for pose in qpos:
        data.qpos[:] = pose
        mj.mj_forward(rig.model, data)
        rows = rig.clearance.self_contact_rows(data)
        maximum = max(maximum, -1000*data.contact.dist[rows].min(initial=0.))
    return maximum


def build_training_set(folders, output, p95_mm=None, max_mm=None, torso_limit_mm=None, *,
                       view_p95_deg=None, center_p95_mm=None, axis_p95_deg=None, holdout_fraction=None):
    from .head import NECK
    from .pipeline import WAIST_YAW_PITCH, Rig, save, stats
    from .support import FLOOR, model_lift, sole_heights

    folders = [Path(f) for f in folders]
    segmented = [(f/"segments.json").is_file() for f in folders]
    if any(segmented):
        if not all(segmented) or any(v is not None for v in
                  (p95_mm, max_mm, torso_limit_mm, view_p95_deg, center_p95_mm, axis_p95_deg)):
            raise ValueError("v01 training requires v01 runs with the section 7 camera gates")
        from .v01_dataset import build_v01_set
        return build_v01_set(folders, output, .1 if holdout_fraction is None else holdout_fraction)
    if holdout_fraction is not None:
        raise ValueError("collector/scene holdout applies to v01 runs")
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(version=2, episodes=[], rejected=[])
    view_limits = {k:v for k,v in (("hand_ray_error_deg", view_p95_deg), ("center_error_mm", center_p95_mm),
                                    ("source_optical_axis_error_deg", axis_p95_deg)) if v is not None}
    if any(not np.isfinite(v) or v < 0. or (k.endswith("_deg") and v > 180.) for k,v in view_limits.items()):
        raise ValueError("camera P95 limits must be finite nonnegative distances or angles in [0,180] degrees")
    if view_limits:
        manifest["camera_p95_limits"] = view_limits
    seen = set()
    for folder in folders:
        folder = Path(folder).resolve()
        report = json.loads((folder/"report.json").read_text())
        method = report.get("primary_method", "fingertips")
        targets = load_points(folder/"targets.npz")
        source_id = targets.source_id
        if source_id in seen:
            raise ValueError(f"duplicate episode {source_id}, select one registration per training set")
        seen.add(source_id)
        fingerprint = targets.fingerprint()
        if (source_id != report["source_id"] or fingerprint != report["targets_sha256"]
                or len(targets.points) != report["frames"]):
            raise ValueError(f"targets differ from the report in {folder}")
        if "source_episode_frames" in targets.metadata:
            expected = targets.metadata["source_first_frame"] + np.arange(targets.metadata["source_episode_frames"])
            if not np.array_equal(expected, targets.frame_index):
                raise ValueError(f"trajectory does not cover the complete source episode in {folder}")
        path = folder/(method+".npz")
        with path.open("rb") as stream, np.load(stream, allow_pickle=False) as z:
            if (str(z["source_id"].item()) != source_id or str(z["targets_sha256"].item()) != fingerprint
                    or str(z["model_xml_sha256"].item()) != report["model_xml_sha256"]
                    or not np.array_equal(z["valid"], targets.valid)
                    or not np.array_equal(z["frame_index"], targets.frame_index)
                    or not np.array_equal(z["timestamp_ns"], targets.timestamp_ns)):
                raise ValueError(f"trajectory identity, frames or clock differ from targets in {folder}")
            by_hand = {side: {} for side in SIDES}
            for tip in ("index_mm", "thumb_mm"):
                errors = z["fk_"+tip]
                if errors.shape != targets.valid.shape or not np.isfinite(errors[targets.valid]).all():
                    raise ValueError(f"missing observed {tip} errors in {folder}")
                for s, side in enumerate(SIDES):
                    by_hand[side][tip] = stats(errors[targets.valid[:, s], s])
            run_gate = report.get("training_gate", {})
            p95 = p95_mm if p95_mm is not None else run_gate.get("p95_limit_mm", 5.)
            maximum = max_mm if max_mm is not None else run_gate.get("max_limit_mm", 20.)
            torso_limit = torso_limit_mm if torso_limit_mm is not None else run_gate.get("torso_limit_mm")
            contact = report["methods"][method].get("arm_torso_contacts", {})
            measured = contact.get("available")
            torso_depth = archive_max_depth(z, "fk_arm_torso_penetration_mm", report["frames"]) if measured else None
            self_depth = archive_self_depth(z, report["frames"], folder) if measured else None
            hand_depth = None
            if method == "groot2":
                hand_depth = archive_max_depth(z, "fk_hand_internal_penetration_mm", report["frames"])
            gate = tracking_gate(by_hand, p95, maximum, torso_depth, torso_limit, self_depth_mm=self_depth,
                                 hand_depth_mm=np.nan if method == "groot2" and hand_depth is None else hand_depth)
            record = dict(source_id=source_id, frames=report["frames"], method=method,
                          observed_hand_frames=int(targets.valid.sum()), p95_limit_mm=p95, max_limit_mm=maximum,
                          torso_limit_mm=gate["torso_limit_mm"], max_torso_penetration_mm=torso_depth,
                          max_self_penetration_mm=self_depth)
            if method == "groot2":
                record["max_within_hand_penetration_mm"] = hand_depth
            rig = None
            if "root_support" in report or "root_lift_m" in z:
                required = ("root_lift_m", "support_plane_z_m", "standing_root_xyz_wxyz", "qpos")
                if any(key not in z for key in required):
                    raise ValueError(f"incomplete standing support reference in {folder}")
                rig = Rig.from_report(report)
                lift, floor = float(z["root_lift_m"]), float(z["support_plane_z_m"])
                root_pose = z["standing_root_xyz_wxyz"]
                support = report.get("root_support", {})
                root = rig.model.joint("floating_base").qposadr.item()
                standing_cols = np.r_[root:root+7, rig.leg_q]
                qpos = z["qpos"]
                if (rig.model_hash != report["model_xml_sha256"] or not np.isfinite([lift, floor]).all()
                        or lift < 0. or lift != support.get("lift_m") or floor != support.get("floor_z_m")
                        or model_lift(rig.model) != lift or rig.model.geom(FLOOR).pos[2] != floor
                        or not np.array_equal(root_pose, rig.stance[root:root+7]) or root_pose[2] != support.get("root_z_m")
                        or abs(sole_heights(rig).min() - floor) > 1e-8
                        or qpos.shape != (report["frames"], rig.model.nq)
                        or not np.all(qpos[:, standing_cols] == rig.stance[standing_cols])):
                    raise ValueError(f"invalid standing support reference or moving lower body in {folder}")
                record.update(root_lift_m=lift, support_plane_z_m=floor, standing_root_xyz_wxyz=root_pose.tolist())
            camera_metrics = report["methods"][method].get("camera_alignment", {})
            if view_limits:
                from .head import camera_alignment, camera_path, hand_view_errors, recorded_camera
                camera_metrics = {}
                if targets.metadata.get("registration") == "recording_world_to_workcell" and "head_qpos_rad" in z:
                    if rig is None:
                        rig = Rig.from_report(report)
                    if rig.model_hash != report["model_xml_sha256"]:
                        raise ValueError(f"camera replay model differs from the recorded model in {folder}")
                    source, rotation_valid, position_valid = recorded_camera(targets)
                    qpos = z["qpos"]
                    robot = camera_path(rig, qpos)
                    camera_metrics = camera_alignment(robot, source, rotation_valid, position_valid)
                    camera_metrics["hand_ray_error_deg"] = hand_view_errors(rig, targets, qpos, robot, source)
                for key, limit in view_limits.items():
                    value = camera_metrics.get(key, {}).get("p95")
                    if value is None or value > limit:
                        gate["reasons"].append(dict(metric=key, statistic="p95", value=value, limit=limit))
            if camera_metrics:
                record["camera_p95"] = {k:v["p95"] for k,v in camera_metrics.items() if isinstance(v,dict)}
            if gate["reasons"]:
                manifest["rejected"].append({**record, "reasons": gate["reasons"]})
                continue
            if "action_joint_names" in z:
                names = z["action_joint_names"].tolist()
                actions = z["action_qpos_rad"]
            else:
                # Fixed-waist archives from earlier runs store the 26 arm/hand commands separately.
                import mujoco as mj
                model = mj.MjModel.from_xml_path(report["model"])
                waist_names = ["waist_yaw_joint", "waist_pitch_joint"]
                cols = [model.joint(name).qposadr.item() for name in waist_names]
                names = waist_names + z["upper_joint_names"].tolist()
                actions = np.column_stack((z["qpos"][:, cols], z["upper_qpos_rad"]))
                record["legacy_waist_qpos_columns"] = cols
            waist_names = [f"waist_{axis}_joint" for axis in report.get("waist_axes", WAIST_YAW_PITCH)]
            width = 26 + len(waist_names)
            if (np.shape(actions) != (report["frames"], width) or len(names) != width or len(set(names)) != width
                    or not np.isfinite(actions).all() or names[:len(waist_names)] != waist_names):
                raise ValueError(f"invalid training action layout in {folder}")
            if manifest.setdefault("action_joint_names", names) != names:
                raise ValueError("mixed joint layouts in one training set")
            if "head_qpos_rad" in z:
                head_names = z["head_joint_names"].tolist()
                angles = z["head_qpos_rad"]
                if (head_names != list(NECK) or angles.shape != (report["frames"], 2)
                        or not np.isfinite(angles).all() or z["camera_valid"].shape != (report["frames"],)
                        or z["camera_valid"].dtype.kind != "b"):
                    raise ValueError(f"invalid synchronized neck trajectory in {folder}")
                record["head_joint_names"] = head_names
            if "source_camera_world" in z:
                source, robot = z["source_camera_world"], z["robot_camera_world"]
                position_valid = z["camera_position_valid"]
                orientation_valid = z["camera_valid"]
                if (source.shape != (report["frames"], 4, 4) or robot.shape != source.shape
                        or position_valid.dtype.kind != "b" or position_valid.shape != orientation_valid.shape
                        or not np.isfinite(robot).all() or not np.isfinite(source[position_valid, :3, 3]).all()
                        or not np.isfinite(source[orientation_valid, :3, :3]).all()):
                    raise ValueError(f"invalid synchronized camera poses in {folder}")
            stream.seek(0)
            record.update(trajectory=os.path.relpath(path, output.parent), sha256=file_digest(stream),
                          head_video=targets.metadata.get("head_video"))
            manifest["episodes"].append(record)
    save(output, **manifest)
    return manifest


def iter_training_episodes(manifest_path, *, split="train"):
    """Yield only complete, admitted trajectories. Replaced files require a new manifest."""
    path = Path(manifest_path)
    manifest = json.loads(path.read_text())
    if manifest.get("format") == "human1m_tiangong_v01":
        from .v01_dataset import iter_v01_segments
        yield from iter_v01_segments(manifest, path.parent, split)
        return
    if split != "train":
        raise ValueError("legacy manifests do not declare evaluation groups")
    for episode in manifest["episodes"]:
        archive_path = path.parent/episode["trajectory"]
        with archive_path.open("rb") as stream:
            if file_digest(stream) != episode["sha256"]:
                raise ValueError(f"training trajectory changed for {episode['source_id']}, rebuild the manifest")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as z:
                # v1 manifests could admit a trajectory without checking torso contacts.
                limit = episode.get("torso_limit_mm")
                limit = DEFAULT_TORSO_LIMIT_MM if limit is None else limit
                depth = archive_max_depth(z, "fk_arm_torso_penetration_mm", episode["frames"])
                if (episode.get("max_torso_penetration_mm") is None or depth is None
                        or not np.isfinite(limit) or limit < 0 or depth > limit):
                    continue
                self_depth = archive_self_depth(z, episode["frames"], archive_path.parent)
                if self_depth is None or self_depth > limit:
                    continue
                if episode.get("method") == "groot2":
                    hand_depth = archive_max_depth(z, "fk_hand_internal_penetration_mm", episode["frames"])
                    if hand_depth is None or hand_depth > limit:
                        continue
                if "legacy_waist_qpos_columns" in episode:
                    actions = np.column_stack((z["qpos"][:, episode["legacy_waist_qpos_columns"]],
                                               z["upper_qpos_rad"]))
                else:
                    actions = z["action_qpos_rad"]
                item = dict(source_id=episode["source_id"], action_qpos_rad=actions,
                            action_joint_names=manifest["action_joint_names"], valid=z["valid"],
                            timestamp_ns=z["timestamp_ns"], frame_index=z["frame_index"],
                            head_video=episode["head_video"])
                if "head_joint_names" in episode:
                    item.update(head_joint_names=episode["head_joint_names"], head_qpos_rad=z["head_qpos_rad"],
                                camera_valid=z["camera_valid"])
                if "root_lift_m" in z:
                    item.update(root_lift_m=float(z["root_lift_m"]), support_plane_z_m=float(z["support_plane_z_m"]),
                                standing_root_xyz_wxyz=z["standing_root_xyz_wxyz"])
                if "source_camera_world" in z:
                    item.update(source_camera_world=z["source_camera_world"], robot_camera_world=z["robot_camera_world"],
                                camera_position_valid=z["camera_position_valid"])
                    if "head_target_world" in z:
                        item["head_target_world"] = z["head_target_world"]
        yield item
