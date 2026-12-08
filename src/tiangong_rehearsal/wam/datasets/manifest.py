"""Manifest paths are relative to the signed snapshot. Normalization is never fitted at read time."""

from dataclasses import dataclass
import json
from pathlib import Path
import torch

from ...tracking.asset import sha
from ..reference import control_joints


@dataclass
class Normalization:
    mean: dict
    std: dict
    sha256: str

    @classmethod
    def read(cls, path, digest):
        if sha(path) != digest:
            raise ValueError("Normalization statistics SHA-256 mismatch")
        data = json.loads(Path(path).read_text())
        mean, std = {}, {}
        for name, dims in (("robot_motion", 58), ("smpl_motion", 153)):
            mean[name], std[name] = [torch.tensor(data[name][k], dtype=torch.float32) for k in ("mean", "std")]
            if (
                mean[name].shape != (dims,)
                or std[name].shape != (dims,)
                or not torch.isfinite(mean[name]).all()
                or not torch.isfinite(std[name]).all()
                or (std[name] <= 0).any()
            ):
                raise ValueError(f"Invalid {name} normalization")
        return cls(mean, std, digest)

    def normalize(self, name, x):
        return (x - self.mean[name].to(x)) / self.std[name].to(x)

    def denormalize(self, name, x):
        return x * self.std[name].to(x) + self.mean[name].to(x)


def open_snapshot(path, digest):
    import hashlib

    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Dataset snapshot SHA-256 mismatch")
    data = json.loads(payload)
    if data.get("schema_version") == 2:
        from .lance_store import LanceSnapshot

        return LanceSnapshot(path, digest, data)
    return Snapshot(path, digest)


class Snapshot:
    def __init__(self, path, digest):
        self.path = Path(path)
        if sha(path) != digest:
            raise ValueError("Dataset snapshot SHA-256 mismatch")
        data = json.loads(self.path.read_text())
        if data["schema_version"] != 1 or tuple(data["drive_names"]) != control_joints():
            raise ValueError("Invalid episode manifest schema or joint order")
        self.sha256 = digest
        self.episodes = data["episodes"]
        ids = [r["episode_id"] for r in self.episodes]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate episode or split leakage")
        sources = {}
        for record in self.episodes:
            for key in (record["sha256"], record.get("source_id", record["episode_id"])):
                if sources.setdefault(key, record["split"]) != record["split"]:
                    raise ValueError("A source recording appears in more than one split")
            anchors = record["anchors_ns"]
            if (
                not anchors
                or any(type(t) is not int for t in anchors)
                or any(a >= b for a, b in zip(anchors, anchors[1:]))
            ):
                raise ValueError("QC index needs strictly increasing int64 anchors")
        self.verified = set()

    def episode_path(self, record):
        path = self.path.parent / record["path"]
        if path not in self.verified:
            if sha(path) != record["sha256"]:
                raise ValueError(f"Episode checksum mismatch: {path}")
            self.verified.add(path)
        return path


def build_manifest(catalog, output, grid, stride_ticks=1):
    """Index raw .safetensors recordings using chronological sensor rows and T1/T2 annotation records."""
    import os
    from uuid import uuid4
    from safetensors import safe_open
    from .subtask_keyframe import bind_subtask

    catalog, output = Path(catalog), Path(output)
    source = json.loads(catalog.read_text())
    annotations = {}
    if "annotations" in source:
        annotations_path = catalog.parent / source["annotations"]
        if sha(annotations_path) != source["annotations_sha256"]:
            raise ValueError("Annotation snapshot fingerprint differs")
        labels = json.loads(annotations_path.read_text())
        if labels["format"] != "tiangong_wam_annotations_v1":
            raise ValueError("Expected wam.annotations index")
        annotations = {r["episode_id"]: r for r in labels["episodes"]}
    if stride_ticks < 1:
        raise ValueError("QC index stride must be positive")
    episodes = []
    for rec in source["episodes"]:
        path = (catalog.parent / rec["path"]).resolve()
        digest = sha(path)
        if "sha256" in rec and rec["sha256"] != digest:
            raise ValueError(f"Input recording changed: {path}")
        record = dict(rec, path=os.path.relpath(path, output.parent), sha256=digest)
        if annotations:
            label = annotations[rec["episode_id"]]
            record.update({k: label[k] for k in ("task", "occurrences", "source_first_frame", "split")})
        if not record["task"].strip() or record["modality"] not in ("robot", "smpl", "teleop", "human_ego"):
            raise ValueError("Invalid T1 or modality")
        with safe_open(str(path), framework="pt") as f:
            state, image, frame = (f.get_tensor(k) for k in ("state_ns", "image_ns", "frame_ns"))
            for clock in (state, image, frame):
                if clock.dtype != torch.int64 or clock.ndim != 1 or not len(clock) or (clock.diff() <= 0).any():
                    raise ValueError(f"Invalid capture clock at {path}")
            if (state.diff() != grid.dt_ns).any() or not f.get_tensor("view_mask").any():
                raise ValueError(f"Invalid control rate or absent camera at {path}")
            if tuple(f.get_slice("state").get_shape()) != (len(state), 104) or f.get_slice("images").get_shape()[
                1
            ] != len(image):
                raise ValueError("Raw sensor length differs from capture clock")
        first_frame = record.get("source_first_frame", 0)
        occurrences = record["occurrences"]
        steps = [s for s in occurrences if s["kind"] == "subtask" and s["boundary_frame"] is not None]
        # Validate every annotation even when no anchor would hit that subtask.
        if steps:
            bind_subtask(int(frame[steps[0]["start_frame"] - first_frame]), frame, steps, first_frame, grid.done_ns)
        vis_step = grid.dt_vis_ms * 1_000_000
        anchors = []
        for t in state[9::stride_ticks].tolist():
            if not int(frame[0]) <= t <= int(frame[-1]):
                continue
            if steps and not any(
                int(frame[s["start_frame"] - first_frame]) <= t
                and (
                    s["end_frame_exclusive"] - first_frame == len(frame)
                    or t < int(frame[s["end_frame_exclusive"] - first_frame])
                )
                for s in steps
            ):
                continue
            times = t + (torch.arange(grid.history) + 1 - grid.history) * vis_step
            rows = torch.searchsorted(image, times, right=True) - 1
            if (rows < 0).any() or (rows.diff() <= 0).any() or (times - image[rows] >= vis_step).any():
                continue
            anchors.append(t)
        if not anchors:
            raise ValueError(f"No admissible causal windows for {path}")
        record["anchors_ns"] = anchors
        episodes.append(record)
    result = dict(schema_version=1, drive_names=control_joints(), episodes=episodes)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + "." + uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(result, sort_keys=True))
    digest = sha(tmp)
    Snapshot(tmp, digest)
    os.replace(tmp, output)
    return digest


if __name__ == "__main__":
    import argparse
    from ..configs.schema import load_wam_config

    parser = argparse.ArgumentParser(description=build_manifest.__doc__)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stride-ticks", type=int, default=1)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    print(build_manifest(args.catalog, args.out, load_wam_config(args.config, args.set).grid, args.stride_ticks))
