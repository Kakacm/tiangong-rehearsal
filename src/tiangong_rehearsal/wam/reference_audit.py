"""Audit paired Human-1M reference windows without rendering or running a policy."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from tiangong_rehearsal.retarget.pipeline import save
from tiangong_rehearsal.retarget.kinematics import ARM_NAMES
from tiangong_rehearsal.retarget.v01 import file_hash
from tiangong_rehearsal.retarget.v01_dataset import load_segment
from .data import valid_starts
from .reference import GROUP_FRAMES, control_joints, group_ends, reference_window


def audit(manifest_path, horizon=48):
    group_ends(horizon)
    manifest = json.loads(manifest_path.read_text())
    if manifest["format"] != "human1m_tiangong_v01":
        raise ValueError("expected a Human-1M v01 training manifest")
    counts = {split: Counter() for split in ("train", "eval")}
    example = None
    for entry in manifest["episodes"]:
        report_path = manifest_path.parent / entry["report"]
        path = report_path.parent / entry["archive"]
        if file_hash(path) != entry["archive_sha256"]:
            raise ValueError(f"changed retarget trajectory: {path}")
        with np.load(path, allow_pickle=False) as archive:
            ok = archive["robot_action_ok"]
            visible = archive["hands_valid"] & archive["hands_fit_valid"]
        starts = valid_starts(ok, np.zeros(len(ok), dtype=int), horizon)
        if not len(starts):
            continue
        sums = np.vstack((np.zeros(2, dtype=int), visible.cumsum(axis=0)))
        seen = sums[starts+horizon+1] - sums[starts+1]
        hidden = (seen < horizon).any(axis=1)
        ends_visible = visible[starts+horizon].all(axis=1)
        counts[entry["split"]].update(windows=len(starts), fully_visible=int((~hidden).sum()),
            reappeared_by_end=int((hidden & ends_visible).sum()), missing_at_end=int((~ends_visible).sum()),
            side_absent_throughout=int((seen == 0).any(axis=1).sum()))

        candidates = np.flatnonzero(ends_visible & visible[starts].all(axis=1) & (seen.min(axis=1) <= horizon-8))
        if example is None and entry["split"] == "eval" and len(candidates):
            if file_hash(report_path) != entry["report_sha256"]:
                raise ValueError(f"changed episode report: {report_path}")
            report = json.loads(report_path.read_text())
            row = next(s for s in report["segments"] if s["archive"] == entry["archive"])
            segment = load_segment(path, row, report)
            a = int(starts[candidates[0]])
            window = reference_window(segment, a, horizon)
            admitted = window.human["visible"]
            # Compare the delivered reference to holding the last visible *reference*, in degrees.
            sides = []
            for side, name in enumerate(("left", "right")):
                arm = {f"{axis}_{name[0]}_joint" for axis in ARM_NAMES}
                idx = np.array([i for i, joint in enumerate(control_joints()) if joint.startswith(name+"_") or joint in arm])
                missing = ~admitted[:, side]
                if missing.any():
                    last = np.maximum.accumulate(np.where(~missing, np.arange(len(missing)), 0))
                    q = window.robot["joint_rad"][:, idx]
                    hidden_rows = np.flatnonzero(missing)
                    delta = np.rad2deg(np.abs(q-q[last])[missing])
                    frame, joint = np.unravel_index(delta.argmax(), delta.shape)
                    sides.append(dict(side=name, hidden_frames=len(hidden_rows), joint=control_joints()[idx[joint]],
                        source_frame=int(segment["frame_index"][a+hidden_rows[frame]]),
                        max_difference_from_hold_deg=float(delta[frame,joint])))
            ends = group_ends(horizon)
            example = dict(shard=window.segment[0], episode_id=window.segment[1],
                segment_archive=entry["archive"], source_anchor=int(segment["frame_index"][a]),
                archive_sha256=entry["archive_sha256"], hidden=sides,
                first_two_groups_s=((window.timestamp_ns[ends[:3]]-window.timestamp_ns[0])*1e-9).tolist())
    return dict(manifest=str(manifest_path.resolve()), manifest_sha256=file_hash(manifest_path),
                horizon=horizon, group_frames=GROUP_FRAMES, splits=counts, example=example)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = audit(args.manifest, args.horizon)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save(args.out, **result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
