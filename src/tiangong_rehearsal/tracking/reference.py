"""Index Human-1M tracks on the 50 Hz control clock and read contiguous paired SONIC windows."""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .asset import CORPUS, DATA, RUNS, sha

DT = 20_000_000
OFFSETS = np.arange(10, dtype=np.int64) * 5
LOOK = int(OFFSETS[-1])
MAX_GAP = 50_000_000
OUT = (DATA if CORPUS else RUNS) / "S3"


def support_ranges(ns, frames, ok, visible):
    """Classify each 50 Hz anchor once, including every source frame between its two endpoints."""
    ns, frames, ok, visible = map(np.asarray, (ns, frames, ok, visible))
    if not len(ns) or frames.shape != ns.shape or ok.shape != ns.shape or visible.shape != (len(ns), 2):
        raise ValueError("Invalid source clock or mask dimensions")
    counts = Counter()
    spans = []
    # A nonmonotonic clock starts a new epoch. No search or difference crosses an epoch.
    cuts = np.r_[0, np.flatnonzero(np.diff(ns) <= 0)+1, len(ns)]
    for begin, end in zip(cuts[:-1], cuts[1:]):
        t = ns[begin:end]
        good = ok[begin:end]
        boundary = (np.diff(frames[begin:end]) != 1) | (np.diff(t) > MAX_GAP)
        grid = np.arange(t[0], t[-1]+1, DT, dtype=np.int64)
        last = grid + LOOK*DT
        left = np.searchsorted(t, grid, side="right")-1
        right = np.searchsorted(t, last).clip(0, len(t)-1)
        tail = last > t[-1]
        gap_prefix = np.r_[0, np.cumsum(boundary)]
        bad_prefix = np.r_[0, np.cumsum(~good)]
        gap = ~tail & (gap_prefix[right] != gap_prefix[left])
        bad = ~tail & ~gap & (bad_prefix[right+1] != bad_prefix[left])
        keep = ~(tail | gap | bad)
        counts.update(dict(candidates=len(grid), windows=int(keep.sum()), segment_end=int(tail.sum()),
                           interpolation_boundary=int(gap.sum()), bad_frame=int(bad.sum())))
        counts["clock_restarts"] += int(begin > 0)
        miss = (~visible[begin:end]).any(1)
        prefix = np.r_[0, np.cumsum(miss)]
        counts["occluded_windows"] += int((keep & (prefix[right+1] != prefix[left])).sum())
        upper = np.searchsorted(t, grid)
        counts["occluded_now"] += int((keep & (miss[left] | miss[upper])).sum())
        starts = np.flatnonzero(good & np.r_[True, ~good[:-1] | boundary])
        ends = np.flatnonzero(good & np.r_[~good[1:] | boundary, True])+1
        local_windows = 0
        for a, b in zip(starts, ends):
            first = int(t[0] + ((t[a]-t[0]+DT-1)//DT)*DT)
            samples = int((t[b-1]-first)//DT)+1
            windows = samples-LOOK
            if windows <= 0:
                continue
            spans.append(dict(start=int(begin+a), stop=int(begin+b), first_ns=first,
                              samples=samples, windows=windows))
            counts["covered_ns"] += (samples-1)*DT
            local_windows += windows
        if local_windows != int(keep.sum()):
            raise AssertionError("Bounds and source support disagree")
    return spans, counts


def bracket(t, times):
    right = np.searchsorted(t, times)
    if right.max() >= len(t) or times.min() < t[0]:
        raise ValueError("Interpolation outside the source interval")
    left = np.maximum(right-1, 0)
    left = np.where(t[right] == times, right, left)
    weight = (times-t[left])/np.maximum(1, t[right]-t[left])
    return left,right,weight


def interpolate(values, left, right, weight):
    w = weight.reshape((-1,)+(1,)*(values.ndim-1))
    return values[left]*(1-w) + values[right]*w


def sample_rotations(t, rotations, times):
    if np.all(rotations == rotations[0]):
        return np.broadcast_to(rotations[0], (len(times),3,3)).copy()
    return Slerp((t-t[0])*1e-9, Rotation.from_matrix(rotations))((times-t[0])*1e-9).as_matrix()


def read_source(path):
    fields=("timestamp_ns","qpos","robot_action_ok","frame_index","joint_names","human_camera_world",
            "hands_human_camera","hands_valid","hands_fit_valid")
    with np.load(path) as archive:
        return {k:archive[k] for k in fields}


def hand_features(points,visible,lo,hi,w):
    """Two wrists and twenty wrist-relative optical-frame landmarks per side, in metres."""
    visible=(visible & np.isfinite(points).all(axis=(2,3)) &
             (np.ptp(points,axis=2).max(axis=-1)>1e-7))
    points=interpolate(np.where(visible[...,None,None],points,0.),lo,hi,w)
    ok=visible[lo] & visible[hi] & (np.ptp(points,axis=2).max(axis=-1)>1e-7)
    wrist=points[:,:,0]
    side=np.concatenate(((points[:,:,1:]-wrist[:,:,None]).reshape(len(points),2,60),wrist),-1)
    return np.where(ok[...,None],side,0.).reshape(len(points),126),ok


def read_span(record, span, drives, data=DATA, source=None, full_hands=False):
    path = data/record["archive"]
    z = read_source(path) if source is None else source
    s = slice(span["start"],span["stop"])
    t, pose = z["timestamp_ns"][s], z["qpos"][s]
    if not z["robot_action_ok"][s].all() or np.any(np.diff(t)<=0) or np.any(np.diff(t)>MAX_GAP) or np.any(np.diff(z["frame_index"][s])!=1):
        raise ValueError(f"Unexpected interpolation boundary in {path}")
    labels = list(z["joint_names"])[1:]
    q = pose[:,[7+labels.index(n) for n in drives]]
    human = z["human_camera_world"][s]
    tips = z["hands_human_camera"][s][:,:,[4,8],:]
    visible = z["hands_valid"][s] & z["hands_fit_valid"][s]
    times = span["first_ns"]+np.arange(span["samples"],dtype=np.int64)*DT
    lo,hi,w = bracket(t,times)
    root = sample_rotations(t,Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix(),times)
    root_p = interpolate(pose[:,:3],lo,hi,w)
    cam = sample_rotations(t,human[:,:3,:3],times)
    c = interpolate(human[:,:3,3],lo,hi,w)
    local_c = np.einsum("tji,tj->ti",root,c-root_p)
    local_R = root.transpose(0,2,1)@cam
    if full_hands:
        hand,hand_ok=hand_features(z["hands_human_camera"][s],visible,lo,hi,w)
    else:
        hand_ok = visible[lo] & visible[hi]
        tips = interpolate(np.where(visible[...,None,None],tips,0.),lo,hi,w)
        hand = np.where(hand_ok[...,None,None],tips,0.).reshape(-1,12)
    velocity = np.gradient(q, (t-t[0])*1e-9, axis=0)
    arrays = dict(q=interpolate(q,lo,hi,w), qd=interpolate(velocity,lo,hi,w),
                  root_p=root_p, root_R=root, human=np.concatenate((local_c,local_R[:,:,:2].reshape(-1,6),
                  hand,hand_ok),axis=1))
    if not all(np.isfinite(arr).all() for arr in arrays.values()):
        raise ValueError(f"Nonfinite paired reference in {path}")
    return {k:np.asarray(v,dtype=np.float32) for k,v in arrays.items()}


def atomic_json(path, obj):
    tmp = path.with_name(path.name+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,separators=(",",":"))+"\n")
    os.replace(tmp,path)


@lru_cache(maxsize=1024)
def report_digest(path):
    return sha(path)


def index(data, out):
    start = time.monotonic()
    source = data/"training.json"
    man = json.loads(source.read_bytes())
    groups = defaultdict(Counter)
    entries = []
    for row in man["episodes"]:
        report = data/row["report"]
        archive = report.parent/row["archive"]
        if man["source_splits"][row["source_id"]]!=row["split"] or report_digest(report)!=row["report_sha256"] or sha(archive)!=row["archive_sha256"]:
            raise ValueError(f"Split or fingerprint mismatch at {archive}")
        with np.load(archive) as z:
            spans, cnt = support_ranges(z["timestamp_ns"],z["frame_index"],z["robot_action_ok"],
                                        z["hands_valid"] & z["hands_fit_valid"])
        vendor = next(p[-6:] for p in Path(row["head_video"]).parts if p.startswith("vendor_"))
        cnt.update(segments=1,spans=len(spans))
        groups[row["split"],vendor].update(cnt)
        if spans:
            entries.append(dict(archive=str(archive.relative_to(data)),sha256=row["archive_sha256"],
                         source=row["source_id"],split=row["split"],vendor=vendor,spans=spans))
    out.mkdir(parents=True,exist_ok=True)
    totals = {s:dict(sum((v for (sp,_),v in groups.items() if sp==s),Counter())) for s in ("train","eval")}
    result=dict(source_sha256=sha(source),dt_ns=DT,offsets_control=OFFSETS.tolist(),max_source_gap_ns=MAX_GAP,
                records=entries)
    atomic_json(out/"index.json",result)
    summary=dict(source_sha256=result["source_sha256"],index_sha256=sha(out/"index.json"),totals=totals,
                 by_split_vendor=[dict(split=s,vendor=v,**dict(c)) for (s,v),c in sorted(groups.items())],
                 elapsed_s=time.monotonic()-start)
    atomic_json(out/"counts.json",summary)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--data",type=Path,default=DATA)
    cli.add_argument("--out",type=Path,default=OUT)
    args=cli.parse_args()
    index(args.data,args.out)
