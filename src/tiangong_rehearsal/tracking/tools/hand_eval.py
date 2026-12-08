"""Paired physical hand replays. All commands go through the ordinary substep delay and PD."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from ..asset import HAND, sha
from ..env import TrackingEnv, draw_delays, physics_config
from ..reference import OUT, atomic_json
from ..tasks.domain_randomization import DomainRandomization
from ...sonic.supermimic import tracking_policy
from ..tasks.kinematics import wrist_points
from ..tasks.reference_bank import pick_records
from ..tasks.state import history_step, matvec, rot, split
from ..config.load import load_run_config
from ..tasks.tiangong import TrackingTask


def layout(selection, horizon, fixed):
    tiles = []
    for i, (_, s) in enumerate(selection):
        transitions = s["windows"] - 1
        for offset in range(0, transitions, horizon):
            tiles.append((i, offset, min(horizon, transitions-offset)))
            if fixed:
                break
    return tiles


def span_groups(selection,batch):
    # Bound the padded batch size for long uninterrupted recordings.
    spans=sorted(((i,0,s["windows"]-1) for i,(_,s) in enumerate(selection)),key=lambda t:t[2])
    group=[]
    for tile in spans:
        if group and (len(group)==batch or (len(group)+1)*tile[2]>16000 or tile[2]>2*group[0][2]):
            yield group
            group=[]
        group.append(tile)
    if group:
        yield group


@torch.no_grad()
def replay(task, bank, policy, tiles, seed, direct, continuous=False):
    e = task.env
    k, dev = len(tiles), e.device
    lanes = torch.arange(e.count, device=dev)
    clip, offset, lengths = torch.tensor(tiles, device=dev).T
    ix = lanes % k
    branches = len(policy.encoders)
    active_lanes = branches*k
    human = (lanes // k) % branches if hasattr(policy, "mixture") else (lanes >= k) & (lanes < active_lanes)
    f = (bank.starts[clip] + offset)[ix]
    end = f + lengths[ix]
    g = torch.Generator(device=dev).manual_seed(seed)
    e.queue.delay.copy_(draw_delays(e.drives, k, g, dev, e.servo)[ix])
    task.reset_pose(bank, f, lanes)
    s = task.read()
    start_xy = s[:, :2].clone()
    old = s.new_zeros(e.count, task.action_dim)
    hist = task.proprio(s, old)[:, None].expand(-1, 10, -1).clone()
    alive = torch.ones_like(f, dtype=torch.bool)
    fields = {}
    hand = [e.drives.index(n) for n in HAND]
    wrist = [10, 13]  # left/right wrist_roll in the tracked 14-point list
    for step in range(max(t[2] for t in tiles)):
        active = alive & (f < end)
        if continuous and step%32==0 and not active[:active_lanes].any():
            break
        next_f = torch.minimum(f+1, end)
        ref=bank.window(f)
        a,decoded,_ = policy.commands(ref,split(s)[1],hist,human)
        b = bank.arr
        refq = b["q"][next_f]
        cmd = task.drive_command(a, 0., bank, next_f, ref, decoded)
        if direct:
            if task.action_mode=="passthrough":raise ValueError("Passthrough evaluation must use decoded hand commands")
            cmd[:, hand] = refq[:, hand]
        _, impulse = e.step(cmd, measure=True)
        s = task.read()
        p, R, _, _, q, _ = split(s)
        bp, br = task.actual_fk()
        c, cr, tips = task.fk.observations(bp, br)
        bp, br = bp[:, task.fk.body_indices], br[:, task.fk.body_indices]
        wr = wrist_points(c, cr, tips, bp[:, wrist], br[:, wrist])
        wr_ref = wrist_points(b["c"][next_f], b["cr"][next_f], b["tips"][next_f],
                              b["bp"][next_f][:, wrist], b["br"][next_f][:, wrist])
        rp, rr = b["root_p"][next_f], b["root_R"][next_f]
        yaw = rot.yaw_mat(R @ rr.mT)
        anchor = torch.cat((p[:, :2], rp[:, 2:3]), -1)
        bodyref = anchor[:, None] + matvec(yaw[:, None], b["bp"][next_f] - rp[:, None])
        u, v = cr[..., 2], b["cr"][next_f][..., 2]
        norm = torch.linalg.vector_norm
        stop = ((p[:, 2]-rp[:, 2]).abs() > task.cfg.terminations.height_limit) | (
            (R[:, 2, 2]-rr[:, 2, 2]).abs() > task.cfg.terminations.tilt_limit)
        values = dict(alive=active, fall=stop & active, visible=b["human"][next_f, -2:].bool(),
                      camera_mm=1000*norm(tips-b["tips"][next_f], dim=-1),
                      wrist_mm=1000*norm(wr-wr_ref, dim=-1), q=q[:,hand], qref=refq[:,hand],
                      axis_deg=torch.rad2deg(torch.atan2(norm(torch.linalg.cross(u,v),dim=-1),(u*v).sum(-1))),
                      body14_mm=1000*norm(bp-bodyref,dim=-1), body29_mse=(q[:,:29]-refq[:,:29]).square().mean(-1),
                      xy_mm=1000*norm(p[:,:2]-start_xy,dim=-1), contact=impulse.amax(-1)>0)
        if decoded is not None:
            values.update(decoded=decoded,visible_now=ref["human"][:,-2:].bool())
        for name, value in values.items():
            fields.setdefault(name, []).append(value[:active_lanes].reshape(branches, k, *value.shape[1:]).clone())
        alive = alive & ~stop
        f = next_f
        hist = history_step(hist, task.proprio(s, a))
    return {n:torch.stack(v).cpu().numpy() for n,v in fields.items()}


def run(args):
    from isaaclab.app import launch_simulation
    setup_path=args.run/"setup.json"
    setup = json.loads((setup_path if setup_path.is_file() else args.run/"result.json").read_bytes())
    cfg = load_run_config(setup)
    ckpt = args.run / args.checkpoint
    digest = sha(ckpt)
    if args.expect and digest != args.expect:
        raise ValueError("Checkpoint fingerprint mismatch")
    index = json.loads((OUT / "index.json").read_bytes())
    if sha(OUT / "index.json") != setup["index_sha256"]:
        raise ValueError("Reference index fingerprint mismatch")
    fixed = args.cohort == "fixed"
    if fixed:
        selection = [(r,{k:r[k] for k in ("start","stop","first_ns","samples","windows")}) for r in setup["heldout"]]
        if args.parts != 1 or args.part != 0:
            raise ValueError("Keep the original eight lanes together")
    else:
        full = pick_records(index, "eval", None, cfg.data.data_seed+1, 2)
        keys = sorted({r["source"] for r,_ in full})
        take = set(keys[args.part::args.parts])
        selection = [(r,s) for r,s in full if r["source"] in take]
    if args.cohort=="spans":
        groups=list(span_groups(selection,args.batch))
    else:
        tiles=layout(selection,args.horizon,fixed)
        if fixed and min(x[2] for x in tiles) != args.horizon:
            raise ValueError("Short fixed evaluation clip")
        per=len(tiles) if fixed else args.batch
        groups=[tiles[j:j+per] for j in range(0,len(tiles),per)]
    torch.manual_seed(cfg.algo.seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    dev = "cuda:0"
    cfg_sim = physics_config(dev)
    args.out.mkdir(parents=True, exist_ok=True)
    per = len(selection) if fixed else args.batch
    with launch_simulation(cfg_sim, {"device":dev}):
        policy = tracking_policy(cfg).to(dev)
        evaluated = len(policy.encoders)*per
        n = max(32, evaluated) if fixed else evaluated
        env = TrackingEnv(cfg_sim, n, seed=cfg.algo.seed, servo=cfg.task.servo)
        if env.meta["xml_sha256"] != setup["asset"]:
            raise ValueError("Evaluation asset fingerprint mismatch")
        mode = cfg.task.action.mode
        task = TrackingTask(env, cfg.task)
        if cfg.algo.unified_config:
            task.paired_window_dir = policy.net.cfg.paired_window_dir
        bank = task.reference_bank(selection)
        DomainRandomization(env, evaluated, cfg.algo.seed+13)
        policy.load_state_dict(torch.load(ckpt,map_location=dev,weights_only=True)["policy"])
        policy.eval()
        if args.variants is None:args.variants=["policy"]
        batches = []
        j=0
        for group in groups:
            for variant in args.variants:
                name = f"{args.cohort}-{args.part:02d}-{j:05d}-{variant}.npz"
                values = replay(task,bank,policy,group,cfg.data.data_seed+2+j,variant=="direct",args.cohort=="spans")
                path = args.out/name
                with path.with_suffix(".tmp").open("wb") as f:
                    np.savez_compressed(f,**values)
                os.replace(path.with_suffix(".tmp"),path)
            batches.append(dict(prefix=f"{args.cohort}-{args.part:02d}-{j:05d}",tiles=group))
            j+=len(group)
            print(args.part,j,sum(len(g) for g in groups),flush=True)
        atomic_json(args.out/f"{args.cohort}-{args.part:02d}.json",
                    dict(checkpoint=digest,action_mode=mode,encoders=policy.encoders,hand_names=HAND,asset=setup["asset"],parts=args.parts,
                         horizon=args.horizon,variants=args.variants,manifest=bank.manifest,batches=batches))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--checkpoint",default="final.pt")
    p.add_argument("--expect")
    p.add_argument("--cohort",choices=("fixed","holdout","spans"),required=True)
    p.add_argument("--part",type=int,default=0)
    p.add_argument("--parts",type=int,default=1)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--horizon",type=int,default=125)
    p.add_argument("--variants",nargs="+",choices=("policy","direct"))
    run(p.parse_args())
