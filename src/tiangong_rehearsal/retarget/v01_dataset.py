"""Build and read camera-gated training segments without collector or scene leakage."""
import json
import os
from pathlib import Path

import numpy as np

from .head import NECK
from .pipeline import save
from .training import v01_gate
from .v01 import FORMAT, file_hash, json_hash
from .video_clock import VERSION as VIDEO_CLOCK_VERSION, episode_clock


def group_splits(sources, holdout_fraction):
    if not np.isfinite(holdout_fraction) or not 0 <= holdout_fraction <= 1:
        raise ValueError("holdout fraction must be in [0,1]")
    parent = {}
    def find(k):
        parent.setdefault(k,k)
        while k != parent[k]:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    groups = {}
    for source in sources:
        keys = [(field, value) for field in ("collector_id","scene_id") for value in source[field]]
        groups[source["episode_id"]] = keys
        for key in keys[1:]:
            a, b = find(keys[0]), find(key)
            parent[max(a,b)] = min(a,b)
    split = {}
    for s in sources:
        if not s["scene_id"] or not s["collector_id"]:
            split[s["episode_id"]] = "unassigned"
            continue
        group = find(groups[s["episode_id"]][0])
        draw = int(json_hash(group)[:16],16) / 2**64
        split[s["episode_id"]] = "eval" if draw < holdout_fraction else "train"
    return split


def load_segment(path, row, report):
    if file_hash(path) != row["archive_sha256"]:
        raise ValueError(f"v01 archive checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["metadata_json"].item())
        if (meta.get("diagnostic_only") or meta["input_sha256"] != report["input_sha256"]
                or meta["config_sha256"] != report["config_sha256"] or meta["code_version"] != report["code_version"]
                or z["model_xml_sha256"].item() != report["model_sha256"] or z["targets_sha256"].item() != row["targets_sha256"]
                or meta["episode_id"] != report["source"]["episode_id"] or meta["shard"] != report["source"]["shard"]):
            raise ValueError(f"v01 provenance mismatch: {path}")
        metrics = {k:z["metric_"+k] for k in z["metrics"].tolist()}
        n = row["frames"]
        if (z["action_qpos_rad"].shape != (n,29) or z["head_qpos_rad"].shape != (n,2) or
                z["head_joint_names"].tolist() != list(NECK) or z["action_joint_names"].tolist()[:3] !=
                ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"] or
                not np.isfinite(z["qpos"]).all() or not np.all(np.diff(z["timestamp_ns"]) > 0) or
                not np.array_equal(z["frame_index"], np.arange(row["start_frame"], row["end_frame_exclusive"]))):
            raise ValueError(f"v01 action layout or clock mismatch: {path}")
        camera = np.isfinite(z["human_camera_world"]).all(axis=(1,2))
        human, usable, reasons, gate = v01_gate(z["hands_valid"], z["hands_fit_valid"], camera, metrics,
                                                motion_profile=report.get("configuration",{}).get("motion_profile"))
        for key, value in (("human_action_ok", human), ("robot_action_ok", usable), ("reasons", reasons)):
            if not np.array_equal(z[key], value):
                raise ValueError(f"v01 stored {key} differs from FK metric gate: {path}")
        if any(gate[k] != row["training_gate"][k] for k in gate):
            raise ValueError(f"v01 gate differs from segment manifest: {path}")
        item = {k:z[k] for k in ("qpos","action_qpos_rad","head_qpos_rad","action_joint_names","head_joint_names",
                 "timestamp_ns","frame_index","G","hands_human_camera","hands_valid","hands_fit_valid","tips_robot_camera",
                 "robot_camera_world","human_camera_world","human_action_ok","robot_action_ok","reasons")}
        if "joint_names" in z:
            item["joint_names"] = z["joint_names"]
        if meta.get("video_clock")==VIDEO_CLOCK_VERSION:
            ix,pts=z["head_video_frame_index"],z["head_video_pts"]
            num,den=meta["video_time_base"]
            if (ix.shape!=(n,) or pts.shape!=(n,) or num<=0 or den<=0 or np.any(np.diff(pts)<=0)
                    or not np.array_equal(ix,np.arange(meta["video_start_frame"],meta["video_end_frame_exclusive"]))
                    or float(pts[0])*num/den!=meta["video_start_s"] or float(pts[-1])*num/den>=meta["video_end_s"]
                    or any(row.get(k)!=meta[k] for k in ("video_clock","video_start_frame","video_end_frame_exclusive",
                                                          "video_start_s","video_end_s","video_time_base"))):
                raise ValueError(f"invalid video frame binding: {path}")
            item.update(head_video_frame_index=ix,head_video_pts=pts)
        elif Path(report["source"]["head_video"]["path"]).is_file():
            first=meta.get("source_first_frame",min(r["start_frame"] for r in report["segments"]+report.get("rejected",[])))
            fields,arrays=episode_clock(report["source"],first).segment(item["frame_index"])
            meta.update(fields)
            item.update(arrays)
        else:
            meta.pop("video_start_s",None)
            meta.pop("video_end_s",None)
            meta["video_clock"]="requires_local_source"
        if "head_video_pts" in item:
            num,den=meta["video_time_base"]
            item["head_video_pts_s"]=item["head_video_pts"].astype(float)*num/den
    return dict(**item, metadata=meta, metrics=metrics)


def build_v01_set(folders, output, holdout_fraction=.1):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = [Path(f).resolve()/"segments.json" for f in folders]
    reports = [json.loads(p.read_text()) for p in paths]
    sources = [r["source"] for r in reports]
    if len({s["episode_id"] for s in sources}) != len(sources):
        raise ValueError("duplicate source episode in v01 training inputs")
    splits = group_splits(sources, holdout_fraction)
    result = dict(format=FORMAT, version=1, holdout_fraction=holdout_fraction,
                  split_by=["collector_id","scene_id"], source_splits=splits, episodes=[], rejected=[])
    for path, report in zip(paths, reports):
        if report.get("diagnostic_only") or report.get("format") != FORMAT or report["config_sha256"] != json_hash(report["configuration"]):
            raise ValueError(f"expected a production v01 manifest: {path}")
        if report["segments"] and file_hash(path.parent/report["model"]) != report["model_sha256"]:
            raise ValueError(f"v01 model checksum mismatch: {path}")
        ident = report["source"]["episode_id"]
        if not report["segments"]:
            result["rejected"].append(dict(source_id=ident, reasons=report["s0_failures"] or ["stance_or_motion"]))
        for row in report["segments"]:
            verified=load_segment(path.parent/row["archive"], row, report)
            entry = dict(source_id=ident, start_frame=row["start_frame"], end_frame_exclusive=row["end_frame_exclusive"],
                         frames=row["frames"], split=splits[ident], report=os.path.relpath(path,output.parent),
                         report_sha256=file_hash(path), archive=row["archive"], archive_sha256=row["archive_sha256"],
                         usable_frames=row["training_gate"]["usable_frames"])
            video=verified["metadata"]
            if video.get("video_clock")==VIDEO_CLOCK_VERSION:
                entry.update(head_video=report["source"]["head_video"]["path"],**{k:video[k] for k in
                    ("video_clock","video_start_frame","video_end_frame_exclusive","video_start_s","video_end_s","video_time_base")})
            if splits[ident] == "unassigned" or not entry["usable_frames"]:
                gate = row["training_gate"]
                rejected_quality = not gate.get("segment_quality_ok", gate["segment_p95_ok"])
                quality_reason = "segment_tip_coverage" if "segment_quality_ok" in gate else "segment_p95"
                entry["reasons"] = (["missing_group_id"] if splits[ident] == "unassigned" else []) + (
                    [] if entry["usable_frames"] else [quality_reason if rejected_quality else "all_frames_masked"])
                result["rejected"].append(entry)
            else:
                result["episodes"].append(entry)
    save(output, **result)
    return result


def iter_v01_segments(manifest, parent, split):
    if split not in ("train","eval"):
        raise ValueError("v01 split must be train or eval")
    for entry in manifest["episodes"]:
        if entry["split"] != split:
            continue
        path = parent/entry["report"]
        if file_hash(path) != entry["report_sha256"]:
            raise ValueError(f"episode manifest changed: {path}")
        report = json.loads(path.read_text())
        row = next(s for s in report["segments"] if s["archive"] == entry["archive"])
        if row["archive_sha256"] != entry["archive_sha256"] or file_hash(path.parent/report["model"]) != report["model_sha256"]:
            raise ValueError(f"v01 archive/model checksum mismatch: {path}")
        yield load_segment(path.parent/row["archive"], row, report)
