"""Pilot samples from complete source episodes. Raw MP4s stay in place."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

import cv2
import numpy as np

from tiangong_rehearsal.retarget.pipeline import save
from tiangong_rehearsal.retarget.v01 import file_hash, json_hash
from tiangong_rehearsal.retarget.v01_preview import video_decode_command
from .annotations import read_json


GRID = (18, 32)


def cell_edges(shape):
    return tuple(np.linspace(0,n,c+1,dtype=np.int32) for n,c in zip(shape,GRID))


def image_features(rgb):
    """First model operation, exact per-cell RGB means over the native field of view."""
    y,x = cell_edges(rgb.shape[:2])
    sums = cv2.integral(rgb, sdepth=cv2.CV_64F)
    rows = sums[y[1:]] - sums[y[:-1]]
    cells = rows[:,x[1:]] - rows[:,x[:-1]]
    return (cells/(np.diff(y)[:,None,None]*np.diff(x)[None,:,None]*255)).astype(np.float32)


def render_pixels(rgb, delta):
    """Lift the learned cell residual onto every pixel of the current, native RGB image."""
    y,x = cell_edges(rgb.shape[:2])
    residual = np.repeat(np.repeat(delta,np.diff(y),axis=0),np.diff(x),axis=1)
    return np.rint(np.clip(rgb.astype(np.float32)+255*residual,0,255)).astype(np.uint8)


def read_video_frames(path, ordinals, shape):
    """Read sorted unique presentation ordinals, including VFR inside shared episode MP4s."""
    ordinals = np.asarray(ordinals,np.int64)
    if len(ordinals)==0:
        return
    if np.any(np.diff(ordinals)<=0):
        raise ValueError("video ordinals must be sorted and unique")
    # Limit filter depth and seek over long gaps between sparse annotations.
    groups = np.split(ordinals,np.flatnonzero(np.diff(ordinals)>120)+1)
    for group in groups:
        for k in range(0,len(group),128):
            items = group[k:k+128]
            cmd = video_decode_command(path,int(items[0]),int(items[-1]-items[0]+1))
            if len(items)!=items[-1]-items[0]+1:
                expr = "+".join(f"eq(n,{j})" for j in items-items[0])
                cmd[cmd.index("-vf")+1] += ",select='"+expr+"'"
                cmd[cmd.index("-frames:v")+1] = str(len(items))
            with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
                for ordinal in items:
                    raw = proc.stdout.read(int(np.prod(shape)))
                    if len(raw)!=int(np.prod(shape)):
                        raise ValueError(f"short source video at presentation frame {ordinal}: {path}")
                    yield int(ordinal),np.frombuffer(raw,np.uint8).reshape(shape)[:,:,::-1]
                if proc.wait():
                    raise RuntimeError(f"video decoder failed: {path}")


def valid_starts(ok, segment, horizon):
    """Anchor plus H future observations must share one run with a valid robot label."""
    edges = np.flatnonzero(np.r_[True, (ok[1:]!=ok[:-1]) | (segment[1:]!=segment[:-1]), True])
    spans = [np.arange(a,b-horizon) for a,b in zip(edges,edges[1:]) if ok[a] and b-a>horizon]
    return np.concatenate(spans) if spans else np.empty(0,np.int64)


def goal_steps(episode):
    return [s for s in episode["occurrences"] if s["kind"]=="subtask" and s["boundary_label_matches"]]


def select_episodes(episodes, split, count, seed):
    eligible = [e for e in episodes if e["split"]==split]
    if count==0 or count>=len(eligible):
        return sorted(eligible,key=lambda e:e["episode_id"])
    if count<1:
        raise ValueError("episode count must be nonnegative")
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for e in eligible:
        groups[e["vendor"]].append(e)
    pools = {}
    for v,rows in sorted(groups.items()):
        # Include fine supervision and task-only data in a small, source-stratified pilot.
        fine = [e for e in rows if e["has_distinct_subtasks"]]
        other = [e for e in rows if not e["has_distinct_subtasks"]]
        rng.shuffle(fine); rng.shuffle(other)
        order=[]
        while fine or other:
            for _ in range(min(3,len(fine))):order.append(fine.pop())
            if other:order.append(other.pop())
        pools[v]=order
    return [e for group in zip_longest_rows(pools.values()) for e in group][:count]


def zip_longest_rows(groups):
    from itertools import zip_longest
    return ([e for e in row if e is not None] for row in zip_longest(*groups))


def prepare_episode(e, root, destination, cfg):
    ident=e["episode_id"]; target=destination/(ident+".npz")
    fingerprint=json_hash(dict(report=e["report_sha256"],source=cfg["annotations_sha256"],
                               horizon=cfg["horizon"],pixel_stride=cfg["pixel_stride"],seed=cfg["seed"],
                               windows=cfg["windows"],progress_stride=cfg["progress_stride"],format=cfg["format"]))
    if target.is_file():
        with np.load(target,allow_pickle=False) as z:
            if z["fingerprint"].item()!=fingerprint:raise ValueError(f"conflicting samples: {target}")
            return dict(episode_id=ident,chunks=len(z["anchors"]),observations=len(z["observed"]),sha256=file_hash(target))
    report_path=root/e["report"]
    if file_hash(report_path)!=e["report_sha256"]:raise ValueError(f"changed retarget report for {ident}")
    report=read_json(report_path); n=e["frames"]; first=e["source_first_frame"]
    q=np.zeros((n,31),np.float32); hand=np.zeros((n,2,21,3),np.float32)
    hand_ok=np.zeros((n,2),bool); cam=np.tile(np.eye(4,dtype=np.float32),(n,1,1))
    clock=np.full(n,-1,np.int64); ok=np.zeros(n,bool); segment=np.full(n,-1,np.int32)
    for j,s in enumerate(report["segments"]):
        if not s["training_gate"]["usable_frames"]:continue
        path=report_path.parent/s["archive"]
        if file_hash(path)!=s["archive_sha256"]:raise ValueError(f"changed trajectory: {path}")
        sl=slice(s["start_frame"]-first,s["end_frame_exclusive"]-first)
        with np.load(path,allow_pickle=False) as z:
            q[sl]=np.column_stack((z["action_qpos_rad"],z["head_qpos_rad"]))
            hand[sl]=np.nan_to_num(z["hands_human_camera"])
            hand_ok[sl]=z["hands_valid"]; cam[sl]=z["human_camera_world"]
            clock[sl]=z["timestamp_ns"]; ok[sl]=z["robot_action_ok"]; segment[sl]=j
    H=cfg["horizon"]; offsets=pixel_offsets(H,cfg["pixel_stride"])
    starts=valid_starts(ok,segment,H)
    rng=np.random.default_rng(int(json_hash([ident,cfg["seed"]])[:16],16))
    if cfg["windows"] and len(starts)>cfg["windows"]:
        starts=np.sort(rng.choice(starts,cfg["windows"],replace=False))
    steps=goal_steps(e)
    # A fixed-rate causal stream for evaluation. Boundary oversampling is training-only.
    if steps:
        grid=np.arange(0,n,cfg["progress_stride"])
        active=np.zeros(n,bool)
        for s in steps:active[s["start_frame"]-first:s["end_frame_exclusive"]-first]=True
        observed=grid[active[grid]]
        if e["split"]=="train":
            extra=[max(s["start_frame"],s["boundary_frame"]-d)-first for s in steps for d in (0,3,6)]
            observed=np.union1d(observed,extra)
    else:observed=np.empty(0,np.int64)
    ends=np.array([s["boundary_frame"]-first for s in steps],np.int64)
    context=np.union1d(observed,starts)
    needed=np.unique(np.r_[context,np.maximum(context-cfg["progress_stride"],0),ends,
                            (starts[:,None]+offsets).ravel()]).astype(np.int64)
    shape=report["source"]["head_video"]["shape"]
    patches=np.empty((len(needed),*GRID,3),np.float32)
    for k,(_,img) in enumerate(read_video_frames(e["head_video"],needed+e["video_start_frame"],shape)):
        patches[k]=image_features(img)
    save(target,fingerprint=fingerprint,anchors=starts,observed=observed,image_frames=needed,images=patches,
         q=q,hand=hand,hand_ok=hand_ok,camera=cam,ok=ok,segment=segment,timestamp_ns=clock,shape=shape)
    return dict(episode_id=ident,chunks=len(starts),observations=len(observed),sha256=file_hash(target))


def pixel_offsets(horizon,stride):
    if not 40<=horizon<=50 or stride<1:raise ValueError("expected 40–50 actions and a positive image stride")
    return np.unique(np.r_[np.arange(stride,horizon+1,stride),horizon])


def prepare(args):
    if args.windows<0 or args.progress_stride<1 or args.workers<1:raise ValueError("invalid sampling configuration")
    pixel_offsets(args.horizon,args.pixel_stride)
    annotations=read_json(args.annotations);root=Path(annotations["retarget_root"])
    if file_hash(root/"training.json")!=annotations["training_sha256"]:raise ValueError("changed training split")
    cfg=dict(format="tiangong_wam_pilot_v1",annotations=str(args.annotations.resolve()),
             annotations_sha256=file_hash(args.annotations),horizon=args.horizon,pixel_stride=args.pixel_stride,
             windows=args.windows,progress_stride=args.progress_stride,seed=args.seed)
    episodes=select_episodes(annotations["episodes"],"train",args.train_episodes,args.seed)
    episodes+=select_episodes(annotations["episodes"],"eval",args.eval_episodes,args.seed+1)
    destination=args.out/"episodes";destination.mkdir(parents=True,exist_ok=True)
    def work(e):return prepare_episode(e,root,destination,cfg)
    with ThreadPoolExecutor(args.workers) as pool:rows=list(pool.map(work,episodes))
    save(args.out/"samples.json",**cfg,episodes=rows)
    print(f"{len(rows)} episodes, {sum(e['chunks'] for e in rows)} chunks, {sum(e['observations'] for e in rows)} progress observations")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--train-episodes",type=int,default=96);p.add_argument("--eval-episodes",type=int,default=32)
    p.add_argument("--windows",type=int,default=16);p.add_argument("--horizon",type=int,default=48)
    p.add_argument("--pixel-stride",type=int,default=8);p.add_argument("--progress-stride",type=int,default=8)
    p.add_argument("--workers",type=int,default=4);p.add_argument("--seed",type=int,default=20261203)
    prepare(p.parse_args())
