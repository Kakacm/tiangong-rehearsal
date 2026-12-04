"""Read complete Human-1M episodes or paired landmarks in the robot world."""
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import SIDES


DEFAULT_WORKCELL_CENTER = (0.38, 0., 1.06)


@dataclass
class Targets:
    points: np.ndarray          # [time, left/right, 21, xyz], metres in the robot world
    valid: np.ndarray           # [time, left/right]
    timestamp_ns: np.ndarray
    frame_index: np.ndarray
    source_id: str
    metadata: dict
    elbows: np.ndarray | None = None

    def __post_init__(self):
        n = len(self.points)
        if n == 0 or self.points.shape != (n, 2, 21, 3) or self.valid.shape != (n, 2):
            raise ValueError("expected points [T,2,21,3] and a left/right mask [T,2]")
        if self.valid.dtype != np.bool_:
            if not np.isin(self.valid, [0, 1]).all():
                raise ValueError("hand mask must be binary")
            self.valid = self.valid.astype(bool)
        for name, values in (("timestamp_ns", self.timestamp_ns), ("frame_index", self.frame_index)):
            if values.shape != (n,) or values.dtype.kind not in "iu" or np.any(values[1:] <= values[:-1]):
                raise ValueError(f"{name} must be strictly increasing integers of length T")
        if not self.source_id:
            raise ValueError("a source recording or episode identifier is required")
        if self.elbows is not None and self.elbows.shape != (n, 2, 3):
            raise ValueError("elbows must be [T,2,3] in the same robot frame as points")
        self.valid = self.valid & np.isfinite(self.points).all(axis=(2, 3))

    def archive(self):
        values = dict(points=self.points, valid=self.valid, timestamp_ns=self.timestamp_ns,
                      frame_index=self.frame_index, source_id=self.source_id,
                      metadata_json=json.dumps(self.metadata, ensure_ascii=False))
        if self.elbows is not None:
            values["elbows"] = self.elbows
        return values

    def fingerprint(self):
        digest = hashlib.sha256(self.source_id.encode())
        for data, dtype in ((self.points, "<f8"), (self.valid, "?"), (self.timestamp_ns, "<i8"),
                            (self.frame_index, "<i8")):
            digest.update(np.asarray(data, dtype=dtype, order="C").tobytes())
        return digest.hexdigest()


def load_points(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["metadata_json"].item()) if "metadata_json" in z else {}
        return Targets(z["points"].astype(float), z["valid"], z["timestamp_ns"], z["frame_index"],
                       str(z["source_id"].item()), meta, z["elbows"] if "elbows" in z else None)


def place_workspace(targets, offset):
    """Move both hands and measured elbows together in the robot's world coordinates."""
    offset = np.asarray(offset, dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("workspace offset must be a finite xyz translation in metres")
    metadata = {**targets.metadata, "workspace_offset_m": offset.tolist(),
                "unshifted_targets_sha256": targets.fingerprint()}
    previous = targets.metadata.get("workspace_total_hand_offset_m", targets.metadata.get("workspace_offset_m", [0., 0., 0.]))
    metadata["workspace_total_hand_offset_m"] = (np.asarray(previous)+offset).tolist()
    elbows = None if targets.elbows is None else targets.elbows + offset
    return replace(targets, points=targets.points+offset, elbows=elbows, metadata=metadata)


def translated_metadata(metadata, offset):
    placement = rigid_matrix(metadata["robot_world_from_recording"]).copy()
    placement[:3, 3] += offset
    meta = {**metadata, "robot_world_from_recording": placement.tolist()}
    if "workcell_center_m" in meta:
        meta["workcell_center_m"] = (np.asarray(meta["workcell_center_m"])+offset).tolist()
    return meta


def translate_recording(targets, offset):
    """Move one entire recording rigidly, including its camera, hands and measured elbows."""
    shifted = place_workspace(targets, offset)
    return replace(shifted, metadata=translated_metadata(targets.metadata, np.asarray(offset)))


def frame_vectors(values, width):
    """Read fixed-width observations while retaining an Arrow null as an unobserved frame."""
    array = np.full((len(values), width), np.nan)
    for i, value in enumerate(values):
        if value is not None:
            array[i] = np.asarray(value, dtype=float).reshape(width)
    return array


def rigid_matrix(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1)):
        raise ValueError("expected a rigid 4x4 transform with a proper rotation")
    return matrix


def optical_heading(optical):
    # Optical +x is the wearer's right and remains horizontal when looking down.
    right = optical[:, 0]
    if np.linalg.norm(right[:2]) > 0.1:
        return np.arctan2(right[0], -right[1])
    forward = optical[:, 2]
    return np.arctan2(forward[1], forward[0])


def body_heading(optical):
    """Yaw of optical forward minus optical down, projected into the gravity plane."""
    heading = optical[..., :, 2] - optical[..., :, 1]
    return np.arctan2(heading[..., 1], heading[..., 0])


def hands_in_world(camera_points, rotations, centers):
    """Map all 21 hand landmarks from each optical frame into its world frame."""
    return np.einsum("tij,thkj->thki", rotations, camera_points) + centers[:, None, None, :]


def camera_registration(world_from_head, head_from_camera, n, quaternions=None):
    """Remove translation from the human head, retain gravity and compensate head turns."""
    head = rigid_matrix(world_from_head)
    extrinsic = rigid_matrix(head_from_camera)
    if quaternions is None:
        pose = head @ extrinsic
        return (np.broadcast_to(pose[:3, :3], (n, 3, 3)), np.broadcast_to(pose[:3, 3], (n, 3)),
                np.ones(n, bool), {"registration": "fixed_optical_frame"})

    quaternions = np.asarray(quaternions, dtype=float)
    if quaternions.shape != (n, 4):
        raise ValueError("expected one xyzw camera quaternion per frame")
    valid = np.isfinite(quaternions).all(axis=1) & (np.linalg.norm(quaternions, axis=1) > 1e-6)
    if not valid.any():
        raise ValueError("no usable camera orientation for gravity-aligned registration")
    rotations = np.full((n, 3, 3), np.nan)
    rotations[valid] = Rotation.from_quat(quaternions[valid]).as_matrix()
    human_head = rotations @ extrinsic[:3, :3].T

    first = np.flatnonzero(valid)[0]
    alignment = Rotation.from_rotvec([0, 0, optical_heading(head[:3, :3])-optical_heading(human_head[first])]).as_matrix()
    offsets = head[:3, 3] + (alignment @ human_head) @ extrinsic[:3, 3]
    return (alignment @ rotations, offsets, valid,
            {"registration": "head_centered_gravity_aligned", "heading_frame": int(first),
             "world_from_recording_yaw": alignment.tolist(), "valid_camera_frames": int(valid.sum())})


def workcell_registration(camera_points, observed, quaternions, translations, world_from_head,
                          head_from_camera, center):
    """Reconstruct in the recording world, then place the entire episode by one rigid transform."""
    center = np.asarray(center, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("workcell center must be a finite xyz point in robot-world metres")
    head, extrinsic = rigid_matrix(world_from_head), rigid_matrix(head_from_camera)
    q, positions = frame_vectors(quaternions, 4), frame_vectors(translations, 3)
    camera_ok = np.isfinite(q).all(axis=1) & (np.linalg.norm(q, axis=1) > 1e-6) & np.isfinite(positions).all(axis=1)
    if not camera_ok.any():
        raise ValueError("no usable camera pose for workcell registration")
    rotations = np.full((len(q), 3, 3), np.nan)
    rotations[camera_ok] = Rotation.from_quat(q[camera_ok]).as_matrix()
    world = hands_in_world(camera_points, rotations, positions)
    valid = observed & camera_ok[:, None] & np.isfinite(world).all(axis=(2, 3))
    # Some source presence flags accompany a zero-filled hand. Such a sentinel maps
    # to the camera origin and would bias the estimated task center toward the head.
    measured = valid & (np.ptp(camera_points, axis=2).max(axis=-1) > 1e-7)
    work = measured.all(axis=1)
    if not work.any():
        work = measured.any(axis=1)
    headings = [optical_heading(r @ extrinsic[:3, :3].T) for r in rotations[work if work.any() else camera_ok]]
    heading_xy = np.median(np.c_[np.cos(headings), np.sin(headings)], axis=0)
    yaw = np.arctan2(heading_xy[1], heading_xy[0]) if np.linalg.norm(heading_xy) > 1e-6 else headings[0]
    rotation = Rotation.from_rotvec([0., 0., optical_heading(head[:3, :3])-yaw]).as_matrix()
    rotated = world @ rotation.T
    if work.any():
        pinch = rotated[work][:, :, [4, 8]].mean(axis=2)
        hand_centers = np.where(measured[work, :, None], pinch, 0.).sum(axis=1) / measured[work].sum(axis=1)[:, None]
        task_origin = np.median(hand_centers, axis=0)
    else:
        task_origin = positions[camera_ok][0] @ rotation.T
    placement = np.eye(4)
    placement[:3, :3], placement[:3, 3] = rotation, center-task_origin
    metadata = dict(registration="recording_world_to_workcell", workcell_center_m=center.tolist(),
                    robot_world_from_recording=placement.tolist(), placement_frames=int(work.sum()),
                    valid_camera_frames=int(camera_ok.sum()))
    return rotated + placement[:3, 3], valid, metadata


def episode_files(shard, episode, *, calibration=False):
    """Locate this episode's frame table and camera streams using its metadata row."""
    import pyarrow.parquet as pq

    shard = Path(shard)
    info = json.loads((shard / "meta/info.json").read_text())
    rows = []
    cameras = [name for name in ("observation.images.main", "observation.images.main_left",
                                  "observation.images.head", "observation.images.head_left")
               if (shard / "videos" / name).is_dir()]
    for path in sorted((shard / "meta/episodes").rglob("*.parquet")):
        columns = ["episode_id", "length", "data/chunk_index", "data/file_index"]
        names = pq.ParquetFile(path).schema_arrow.names
        for cam in cameras:
            group = [f"videos/{cam}/{field}" for field in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")]
            if all(k in names for k in group):
                columns.extend(group)
            if calibration:
                lens = cam.rsplit(".", 1)[-1]
                columns.extend(k for k in (f"camera_intrinsics/{lens}", f"camera_model/{lens}",
                                           f"camera_intrinsics_parameter_names/{lens}") if k in names)
        rows.extend(pq.read_table(path, filters=[("episode_index", "=", episode)], columns=columns).to_pylist())
    if len(rows) != 1:
        raise ValueError(f"expected one metadata row for episode {episode}, found {len(rows)}")
    row = rows[0]
    file = shard / info["data_path"].format(chunk_index=row["data/chunk_index"], file_index=row["data/file_index"])
    return info, row, file, cameras


def human1m(shard, episode, world_from_head, head_from_camera, min_confidence=0.0,
            registration="workcell", workcell_center=DEFAULT_WORKCELL_CENTER):
    import pyarrow.parquet as pq

    shard = Path(shard)
    info, row, file, cameras = episode_files(shard, episode)
    schema = pq.ParquetFile(file).schema_arrow.names
    columns = ["timestamp", "frame_index"]
    if registration in ("workcell", "gravity"):
        columns.append("observation.state.camera_rotation")
        if registration == "workcell":
            columns.append("observation.state.camera_position")
    elif registration != "optical":
        raise ValueError("registration must be workcell, gravity or optical")
    for side in SIDES:
        columns.extend([f"observation.state.hand_{side}_cam", f"{side}_hand_mask"])
        confidence = f"{side}_hand_confidence"
        if confidence in schema:
            columns.append(confidence)
        elif min_confidence > 0:
            raise ValueError(f"missing requested confidence column {confidence}")
    table = pq.read_table(file, columns=columns, filters=[("episode_index", "=", episode)]).sort_by("frame_index")
    indices = table["frame_index"].to_numpy()
    if len(indices) != row["length"] or np.any(np.diff(indices) != 1):
        raise ValueError("incomplete or non-contiguous episode frame rows")
    time = table["timestamp"].to_numpy().astype(float)
    if not np.isfinite(time).all():
        raise ValueError("invalid episode clock")
    quats = table["observation.state.camera_rotation"].to_pylist() if registration != "optical" else None
    points, visible = [], []
    for side in SIDES:
        coords = frame_vectors(table[f"observation.state.hand_{side}_cam"].to_pylist(), 63)
        coords = coords.reshape(len(indices), 21, 3)
        mask = table[f"{side}_hand_mask"].to_numpy() == 1
        conf = f"{side}_hand_confidence"
        if conf in columns:
            mask &= table[conf].to_numpy() >= min_confidence
        points.append(coords)
        visible.append(mask)
    points, visible = np.stack(points, axis=1), np.stack(visible, axis=1)
    if registration == "workcell":
        positions = table["observation.state.camera_position"].to_pylist()
        points, visible, placement = workcell_registration(points, visible, quats, positions,
                                        world_from_head, head_from_camera, workcell_center)
    else:
        rotations, offsets, head_valid, placement = camera_registration(world_from_head, head_from_camera, len(indices), quats)
        points = points @ rotations.transpose(0, 2, 1)[:, None] + offsets[:, None, None, :]
        visible &= head_valid[:, None]
    meta = dict(shard=str(shard.resolve()), episode_index=episode, fps=info["fps"],
                source_episode_frames=int(row["length"]), source_first_frame=int(indices[0]),
                world_from_head_default=world_from_head.tolist(), head_from_camera=head_from_camera.tolist(),
                min_confidence=min_confidence, **placement)
    for cam in cameras:
        prefix = f"videos/{cam}/"
        if row.get(prefix+"file_index") is None:
            continue
        file = shard / info["video_path"].format(video_key=cam, chunk_index=row[prefix+"chunk_index"],
                                                file_index=row[prefix+"file_index"])
        if file.is_file():
            meta["head_video"] = dict(path=str(file.resolve()), camera=cam,
                                      start_s=row[prefix+"from_timestamp"], end_s=row[prefix+"to_timestamp"])
            break
    return Targets(points, visible, np.rint(time * 1e9).astype(np.int64), indices, row["episode_id"], meta)


def aligned_qpos(archive, targets, model):
    """Require a matching clock and explicit joint model for external trajectories."""
    with np.load(archive, allow_pickle=False) as z:
        q = np.asarray(z["qpos"], dtype=float)
        if q.shape != (len(targets.points), model.nq) or not np.isfinite(q).all():
            raise ValueError(f"qpos must be finite with shape {(len(targets.points), model.nq)}")
        if "timestamp_ns" in z:
            clock = z["timestamp_ns"]
        elif "source_relative_time_s" in z:
            seconds = np.asarray(z["source_relative_time_s"], dtype=float)
            if not np.isfinite(seconds).all():
                raise ValueError("invalid relative source clock")
            clock = np.rint(seconds * 1e9).astype(np.int64)
        else:
            raise ValueError("trajectory needs timestamp_ns or source_relative_time_s")
        if not np.array_equal(clock, targets.timestamp_ns):
            raise ValueError("trajectory clock differs from the observations")
        if "source_id" in z and str(z["source_id"].item()) != targets.source_id:
            raise ValueError("trajectory belongs to a different recording")
        if "targets_sha256" in z and str(z["targets_sha256"].item()) != targets.fingerprint():
            raise ValueError("trajectory targets differ in registration, clock, landmarks or validity")
        for key in ("original_source_frame_indices", "frame_index"):
            if key in z and not np.array_equal(z[key], targets.frame_index):
                raise ValueError("trajectory frame indices differ from the observations")
        names = [model.joint(i).name for i in range(model.njnt)]
        if "joint_names" in z and z["joint_names"].tolist() != names:
            raise ValueError("trajectory joint order differs from its MJCF")
        root = model.joint("floating_base").qposadr.item()
        if not np.allclose(np.linalg.norm(q[:, root+3:root+7], axis=1), 1, atol=1e-5, rtol=0):
            raise ValueError("trajectory has an invalid floating-base quaternion")
    return q
