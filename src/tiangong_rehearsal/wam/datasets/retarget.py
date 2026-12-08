"""Convert admitted Human-1M references into causal Tiangong observation proxies."""

from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
import torch

from ...retarget.video_clock import container_ticks
from ...tracking.asset import sha
from ...tracking.mdp.actions import BodyAction
from ...tracking.reference import MAX_GAP
from ...tracking.tasks.kinematics import Kinematics
from ...tracking.tasks.state import state
from ..reference import control_joints


@lru_cache(maxsize=1)
def _body_action():
    fk = Kinematics()
    if tuple(fk.drives) != control_joints():
        raise ValueError("Retarget and controller drive order differ")
    limits = torch.tensor(fk.model.actuator_ctrlrange.copy(), dtype=torch.float32)
    return BodyAction(SimpleNamespace(device="cpu", drives=fk.drives, meta=fk.meta, lo=limits[:, 0], hi=limits[:, 1]))


def causal_states(segment, dt_ns):
    times = segment["timestamp_ns"]
    names = segment["joint_names"].tolist()
    pose = segment["qpos"]
    if (
        times.dtype != np.int64
        or len(times) < 2
        or (np.diff(times) <= 0).any()
        or names[0] != "floating_base"
        or len(set(names)) != len(names)
        or pose.shape != (len(times), len(names) + 6)
    ):
        raise ValueError("Invalid retarget capture clock or free-root joint layout")
    joints = pose[:, [names.index(n) + 6 for n in control_joints()]]
    valid = (
        segment["robot_action_ok"].astype(bool)
        & np.isfinite(pose).all(1)
        & (np.linalg.norm(pose[:, 3:7], axis=1) > 1e-6)
    )
    if not valid.any():
        raise ValueError("No usable retarget poses")
    # Invalid rows carry a finite placeholder, and never supervise or condition an eligible window.
    last = np.maximum.accumulate(np.where(valid, np.arange(len(times)), -1)).clip(0)
    pos, q, quat = [
        np.where(valid[last, None], x[last], default)
        for x, default in ((pose[:, :3], 0), (joints, 0), (pose[:, 3:7], [1, 0, 0, 0]))
    ]
    rot = Rotation.from_quat(quat, scalar_first=True)
    dt = np.diff(times)[:, None] * 1e-9

    def velocity(delta):
        return np.vstack((np.zeros((1, delta.shape[1])), delta / dt))

    twist = velocity((rot[1:] * rot[:-1].inv()).as_rotvec())
    ticks = np.arange(times[0], times[-1] + 1, dt_ns, dtype=np.int64)
    rows = np.searchsorted(times, ticks, side="right") - 1
    data = [
        torch.from_numpy(x[rows]).float()
        for x in (pos, rot.as_matrix(), velocity(np.diff(pos, axis=0)), twist, q, velocity(np.diff(q, axis=0)))
    ]
    action = _body_action()
    body = data[4][:, :29].clamp(action.env.lo[:29], action.env.hi[:29])
    prev = torch.zeros_like(body)
    prev[1:] = (body[:-1] - action.neutral[:29]) / action.scale[:29]
    # Require a valid backward derivative, prior control target and fresh capture.
    good = valid & np.r_[False, valid[:-1] & (np.diff(times) <= MAX_GAP)]
    good = good[rows] & (ticks - times[rows] <= MAX_GAP)
    ok = torch.from_numpy(good & np.r_[False, good[:-1]])
    return dict(
        state_ns=torch.from_numpy(ticks),
        state=state(*data),
        prev_action=prev,
        neutral=action.neutral,
        motion_ok=ok,
        robot_motion_ok=ok.clone(),
    )


def _source_clock(entry, label):
    root = Path(entry["shard"])
    template = json.loads((root / "meta/info.json").read_text())["data_path"]
    path = root / template.format(chunk_index=entry["data_chunk"], file_index=entry["data_file"])
    t = pq.read_table(path, columns=["frame_index", "timestamp"], filters=[("episode_index", "=", entry["episode"])])
    frame = t["frame_index"].to_numpy()
    order = frame.argsort()
    ns = np.rint(t["timestamp"].to_numpy()[order].astype(np.float64) * 1e9).astype(np.int64)
    if (
        len(ns) != label["frames"]
        or not np.array_equal(frame[order], label["source_first_frame"] + np.arange(len(ns)))
        or (np.diff(ns) <= 0).any()
    ):
        raise ValueError("Source frame numbers or capture clock differ from annotations")
    return torch.from_numpy(ns)


def human_episodes(training, annotations, grid, limit=None):
    training, annotations = Path(training), Path(annotations)
    manifest, labels = [json.loads(p.read_text()) for p in (training, annotations)]
    if labels["format"] != "tiangong_wam_annotations_v1" or labels["training_sha256"] != sha(training):
        raise ValueError("Annotations must match the frozen retarget manifest")
    selection = training.parent / "selection.json"
    if labels["selection_sha256"] != sha(selection):
        raise ValueError("Retarget selection differs from annotations")
    entries = {e["episode_id"]: e for e in json.loads(selection.read_text())["episodes"]}
    by_id = {e["episode_id"]: e for e in labels["episodes"]}
    emitted = 0
    for row in manifest["episodes"]:
        ident = row["source_id"]
        label = by_id[ident]
        report = training.parent / row["report"]
        archive = report.parent / row["archive"]
        if (
            label["report_sha256"] != row["report_sha256"]
            or sha(report) != row["report_sha256"]
            or sha(archive) != row["archive_sha256"]
            or manifest["source_splits"][ident] != label["split"]
            or row["split"] != label["split"]
        ):
            raise ValueError(f"Retarget provenance mismatch for {ident}")
        frame_ns = _source_clock(entries[ident], label)
        source = Path(row["head_video"])
        if source.resolve() != Path(label["head_video"]).resolve():
            raise ValueError(f"Camera source differs from annotation for {ident}")
        edges, num, den = container_ticks(str(source))
        first = label["video_start_frame"]
        pts = edges[first : first + len(frame_ns)].copy()
        local = row["start_frame"] - label["source_first_frame"]
        stop = row["end_frame_exclusive"] - label["source_first_frame"]
        with np.load(archive, allow_pickle=False) as segment:
            if (
                len(pts) != len(frame_ns)
                or int(segment["robot_action_ok"].sum()) != row["usable_frames"]
                or list(row["video_time_base"]) != [num, den]
                or not np.array_equal(segment["frame_index"], np.arange(row["start_frame"], row["end_frame_exclusive"]))
                or not np.array_equal(segment["head_video_frame_index"], first + np.arange(local, stop))
                or not np.array_equal(segment["head_video_pts"], pts[local:stop])
                or not np.array_equal(segment["timestamp_ns"], frame_ns[local:stop].numpy())
            ):
                raise ValueError(f"Video and retarget frame binding differs for {ident}")
            raw = causal_states(segment, grid.dt_ns)
        rec = dict(
            episode_id=f"{ident}/{row['start_frame']}-{row['end_frame_exclusive']}",
            source_id=ident,
            split={"eval": "val"}.get(row["split"], row["split"]),
            modality="human_ego",
            task=label["task"],
            occurrences=label["occurrences"],
            source_first_frame=label["source_first_frame"],
            sha256=row["archive_sha256"],
            report_sha256=row["report_sha256"],
            state_source="retargeted",
            prev_action_source="previous_retarget_target",
            action_source="retargeted_robot",
        )
        raw.update(
            frame_ns=frame_ns, image_ns=frame_ns, view_mask=torch.tensor([True]), image_pts=torch.from_numpy(pts)[None]
        )
        yield rec, raw, [source]
        emitted += 1
        if limit is not None and emitted >= limit:
            return
