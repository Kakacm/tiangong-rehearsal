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
        for name, dims in (("robot_motion",58),("smpl_motion",153)):
            mean[name], std[name] = [torch.tensor(data[name][k],dtype=torch.float32) for k in ("mean","std")]
            if (mean[name].shape != (dims,) or std[name].shape != (dims,)
                    or not torch.isfinite(mean[name]).all() or not torch.isfinite(std[name]).all()
                    or (std[name] <= 0).any()):
                raise ValueError(f"Invalid {name} normalization")
        return cls(mean,std,digest)

    def normalize(self, name, x):
        return (x-self.mean[name].to(x))/self.std[name].to(x)

    def denormalize(self, name, x):
        return x*self.std[name].to(x)+self.mean[name].to(x)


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
        for record in self.episodes:
            anchors = record["anchors_ns"]
            if (not anchors or any(type(t) is not int for t in anchors)
                    or any(a >= b for a,b in zip(anchors,anchors[1:]))):
                raise ValueError("QC index needs strictly increasing int64 anchors")
        self.verified = set()

    def episode_path(self, record):
        path = self.path.parent / record["path"]
        if path not in self.verified:
            if sha(path) != record["sha256"]:
                raise ValueError(f"Episode checksum mismatch: {path}")
            self.verified.add(path)
        return path

