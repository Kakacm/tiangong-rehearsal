"""Read a complete Human-1M episode and find independent, fixed-stance intervals."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.spatial.transform import Rotation

from .inputs import body_heading, episode_files, frame_vectors
from .kinematics import SIDES


HZ = 10
STRIDE = 3
STANCE_Z_M = (0., .05, .1, .15, .2, .3)
STANCE_X_M = (.383, .332, .32, .306, .297, .28)
MOTION_LIMITS = dict(head_angular_deg_s=20., head_linear_m_s=.2, wrist_m_s=1.)


@dataclass
class Recording:
    timestamp_ns: np.ndarray
    frame_index: np.ndarray
    rotation: np.ndarray
    position: np.ndarray
    hands: np.ndarray
    valid: np.ndarray
    meta: dict

    def fingerprint(self):
        digest = hashlib.sha256(json.dumps(self.meta, sort_keys=True).encode())
        for a in (self.timestamp_ns, self.frame_index, self.rotation, self.position, self.hands, self.valid):
            digest.update(np.ascontiguousarray(a).tobytes())
        return digest.hexdigest()


def read_episode(shard, episode):
    shard = Path(shard).resolve()
    info, row, path, cameras = episode_files(shard, episode, calibration=True)
    cols = recording_columns(pq.ParquetFile(path).schema_arrow.names)
    table = pq.read_table(path, columns=cols, filters=[("episode_index", "=", episode)])
    return recording_from_table(shard, episode, info, row, cameras, table)


def recording_columns(names):
    return ["frame_index", "timestamp", "observation.state.camera_rotation", "observation.state.camera_position",
            *(f"observation.state.hand_{side}_cam" for side in SIDES),
            *(f"{side}_hand_mask" for side in SIDES), *(k for k in ("collector_id", "scene_id") if k in names)]


def _vectors(column, width):
    if not pa.types.is_fixed_size_list(column.type) or column.type.list_size != width:
        return frame_vectors(column.to_pylist(), width)
    parts = []
    for chunk in column.chunks:
        elements = chunk.values.slice(chunk.offset * width, len(chunk) * width)
        part = elements.to_numpy(zero_copy_only=False).astype(float).reshape(-1, width)
        if chunk.null_count:
            part[chunk.is_null().to_numpy(zero_copy_only=False)] = np.nan
        parts.append(part)
    return np.concatenate(parts) if parts else np.empty((0, width))


def recording_from_table(shard, episode, info, row, cameras, table):
    t = table.sort_by("frame_index")
    ids = [k for k in ("collector_id", "scene_id") if k in t.column_names]
    index = t["frame_index"].to_numpy().astype(np.int64)
    ts = t["timestamp"].to_numpy().astype(float)
    if not len(t) or len(t) != row["length"] or np.any(np.diff(index) != 1) or not np.isfinite(ts).all():
        raise ValueError("v01 requires a complete, contiguous episode and a finite source clock")
    ns = np.rint(ts*1e9).astype(np.int64)
    if info["fps"] != 30 or np.any(np.diff(ns) <= 0):
        raise ValueError("expected an increasing 30 Hz Human-1M clock")
    quat = _vectors(t["observation.state.camera_rotation"], 4)
    good = np.isfinite(quat).all(1) & (np.linalg.norm(quat, axis=1) > 1e-6)
    rot = np.full((len(t), 3, 3), np.nan)
    if good.any():
        rot[good] = Rotation.from_quat(quat[good]).as_matrix()
    pos = _vectors(t["observation.state.camera_position"], 3)
    points = np.stack([_vectors(t[f"observation.state.hand_{side}_cam"], 63).reshape(-1, 21, 3)
                       for side in SIDES], axis=1)
    valid = np.column_stack([t[f"{side}_hand_mask"].to_numpy() == 1 for side in SIDES])
    valid &= np.isfinite(points).all(axis=(2, 3)) & (np.ptp(points, axis=2).max(axis=-1) > 1e-7)
    video = None
    for cam in cameras:
        prefix = f"videos/{cam}/"
        if row.get(prefix+"file_index") is None:
            continue
        video_file = shard/info["video_path"].format(video_key=cam, chunk_index=row[prefix+"chunk_index"],
                                                      file_index=row[prefix+"file_index"])
        if video_file.is_file():
            lens = cam.rsplit(".", 1)[-1]
            video = dict(path=str(video_file), camera=cam, start_s=row[prefix+"from_timestamp"],
                         end_s=row[prefix+"to_timestamp"], shape=info["features"][cam]["shape"],
                         intrinsics=row.get(f"camera_intrinsics/{lens}"), model=row.get(f"camera_model/{lens}"),
                         parameter_names=row.get(f"camera_intrinsics_parameter_names/{lens}"))
            break
    if video is None:
        raise FileNotFoundError(f"missing head video for {shard}, episode {episode}")
    meta = dict(shard=str(shard), vendor=shard.parents[2].name, episode_index=int(episode),
                episode_id=row["episode_id"], source_frames=len(t), fps=info["fps"], head_video=video)
    for k in ("collector_id", "scene_id"):
        meta[k] = sorted(x for x in t[k].unique().to_pylist() if x is not None) if k in ids else []
    return Recording(ns, index, rot, pos, points, valid, meta)


def gravity_check(rec):
    r = rec.rotation[np.isfinite(rec.rotation).all(axis=(1, 2))]
    return float(np.median(-r[:, 2, 1])) if len(r) else None


def motion_check(rec, start, end):
    samples = slice(start, end, STRIDE)
    r, p = rec.rotation[samples], rec.position[samples]
    dt = np.diff(rec.timestamp_ns[samples])*1e-9
    interval = (dt > .05) & (dt < .2)
    rel = r[:-1].transpose(0, 2, 1) @ r[1:]
    angular = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2)-1)/2, -1., 1.)))/dt
    linear = np.linalg.norm(np.diff(p, axis=0), axis=1)/dt
    wrist = p[:, None]+np.einsum("tij,thj->thi", r, rec.hands[samples, :, 0])
    wrist_speed = np.linalg.norm(np.diff(wrist, axis=0), axis=-1)/dt[:, None]
    visible = rec.valid[samples]
    rows = (angular[interval], linear[interval], wrist_speed[interval[:, None] & visible[1:] & visible[:-1]])
    means = {}
    for key, values in zip(MOTION_LIMITS, rows):
        values = values[np.isfinite(values)]
        means[key] = float(values.mean()) if len(values) else None
    failed = [k for k, v in means.items() if v is None or v > MOTION_LIMITS[k]]
    return dict(means=means, failed=failed)


def _stance_run(position, rotation):
    """Greedy reference filter on a contiguous 10 Hz block. Intervals are half-open."""
    c = uniform_filter1d(median_filter(position, size=(5, 1), mode="nearest"), 5, axis=0, mode="nearest")
    heading = uniform_filter1d(np.unwrap(body_heading(rotation)), 5, mode="nearest")
    n = len(c)
    idx = np.arange(n)
    speed = np.linalg.norm((c[np.minimum(idx+5, n-1)]-c[np.maximum(idx-5, 0)])[:, :2], axis=1)
    fast = speed > .3
    reason = np.full(n, "", dtype="U24")
    reason[fast] = "speed"
    kept, i = [], 0
    while i < n:
        if fast[i]:
            i += 1
            continue
        yaw = np.median(heading[i:i+HZ])
        rot = Rotation.from_euler("z", -yaw).as_matrix()
        lo = hi = rot @ c[i]
        low_yaw = high_yaw = heading[i]
        j, why = i+1, "short"
        while j < n:
            if fast[j]:
                why = "speed"
                break
            point = rot @ c[j]
            lo, hi = np.minimum(lo, point), np.maximum(hi, point)
            low_yaw, high_yaw = min(low_yaw, heading[j]), max(high_yaw, heading[j])
            span = hi-lo
            if span[1] > .15:
                why = "lateral"
                break
            if span[2] > .30 or span[0] > np.interp(span[2], STANCE_Z_M, STANCE_X_M):
                why = "sagittal"
                break
            if high_yaw-low_yaw > np.deg2rad(60.):
                why = "turn"
                break
            j += 1
        if j-i >= 3*HZ:
            kept.append((i, j))
        else:
            reason[i:j] = why
        i = j
    return kept, reason


def stance_segments(rec, whole_episode=False):
    n = len(rec.frame_index)
    r, c = rec.rotation[::STRIDE], rec.position[::STRIDE]
    ok = np.isfinite(c).all(1) & np.isfinite(r).all(axis=(1, 2))
    reason = np.full(len(ok), "camera_invalid", dtype="U24")
    kept = []
    for a, b in np.flatnonzero(np.diff(np.r_[False, ok, False])).reshape(-1, 2):
        spans, reason[a:b] = _stance_run(c[a:b], r[a:b])
        kept.extend((int((a+i)*STRIDE), min(int((a+j)*STRIDE), n)) for i, j in spans)
    reason = np.repeat(reason, STRIDE)[:n]
    # The last 10 Hz sample may represent fewer than three source frames.
    for a, b in kept:
        if b-a < 90:
            reason[a:b] = "short"
    kept = [(a, b) for a, b in kept if b-a >= 90]
    if whole_episode:
        if kept and np.all(reason == ""):
            return kept, reason
        reason[reason == ""] = "whole_episode"
        return [], reason
    return kept, reason


def registration(rotation, position, nominal_camera):
    heading = np.unwrap(body_heading(rotation[np.isfinite(rotation).all(axis=(1, 2))]))
    center = position[np.isfinite(position).all(1)].mean(axis=0)
    g = np.eye(4)
    g[:3, :3] = Rotation.from_euler("z", -np.median(heading)).as_matrix()
    g[:3, 3] = nominal_camera-g[:3, :3] @ center
    return g
