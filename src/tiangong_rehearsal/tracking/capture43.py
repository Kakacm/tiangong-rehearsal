"""Record one physical rollout per policy encoder and the shared reference on the evaluation clock."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from .asset import sha
from .env import TrackingEnv, physics_config
from .reference import DT
from .runners.evaluation import evaluate
from .tasks.domain_randomization import DomainRandomization
from ..sonic.supermimic import tracking_policy

from .tasks.state import rot
from .config.load import load_run_config
from .tasks.tiangong import TrackingTask


class RecordedTask(TrackingTask):
    def __init__(self, env, lanes, cfg):
        super().__init__(env, cfg)
        self.lanes = lanes
        self.poses = []
        self.optics = []

    def read(self):
        state = super().read()
        self.poses.append(self.env.mj_qpos()[:self.lanes].clone())
        p, r = self.actual_fk()
        self.optics.append(self.fk.observations(p[:self.lanes], r[:self.lanes]))
        return state


SPAN_KEYS = ("start", "stop", "first_ns", "samples", "windows")
STEP_BUDGET = 256 * 1500


def load_run(run, head_hand=None):
    manifest=run/"result.json"
    result=json.loads((manifest if manifest.exists() else run/"setup.json").read_bytes())
    cfg = load_run_config(result)
    if head_hand:
        action = cfg.task.action
        if action.head_hand_checkpoint_sha256 not in (None, sha(head_hand)):
            raise ValueError("Local head/hand checkpoint differs from the one the run used")
        action.head_hand_checkpoint = str(head_hand.resolve())
    return result, cfg


def load_policy(cfg, checkpoint, dev):
    policy = tracking_policy(cfg).to(dev)
    ck=torch.load(checkpoint,map_location=dev,weights_only=True)
    policy.load_state_dict(ck["policy"] if "policy" in ck else ck)
    return policy


def record(task, policy, held, horizon, seed, max_steps=None):
    """Replay every clip in `held` for `horizon` control steps, or as long as the shortest allows."""
    env, dev, e, k = task.env, task.env.device, len(policy.encoders), len(held)
    task.lanes, task.poses, task.optics = e*k, [], []
    bank = task.reference_bank([(r, {key:r[key] for key in SPAN_KEYS}) for r in held])
    if horizon is None:
        horizon = min(int((bank.ends-bank.starts).min()), max_steps or 1<<62)
    metrics, traces = evaluate(task, bank, policy, seed, horizon, trace=True)
    if len(task.poses) != horizon+1:
        raise RuntimeError("Expected reset and one recorded pose per control step")
    f = bank.starts[None, :] + torch.arange(horizon+1, device=dev)[:, None]
    ref_pose = torch.cat((bank.arr["root_p"][f], rot.mat_to_quat(bank.arr["root_R"][f]),
                          bank.arr["q"][f][..., task.mj_driver]*task.mj_mul), dim=-1)
    def three(ref, actual):
        return torch.stack((ref, *actual[:, :e*k].split(k, dim=1)), dim=1).cpu().numpy()
    center, rotation, tips = (torch.stack(part) for part in zip(*task.optics))
    qpos = three(ref_pose, torch.stack(task.poses))
    tip_cam = three(bank.arr["tips"][f], tips)
    measured = np.asarray(traces["tip_mm"]).reshape(horizon,e,k,2,2)
    np.testing.assert_allclose(np.linalg.norm(tip_cam[1:,1:]-tip_cam[1:,:1], axis=-1)[np.isfinite(measured)]*1000,
                               measured[np.isfinite(measured)], atol=.02, rtol=0.)
    metadata = dict(heldout=held, hinge_names=env.names, seed=seed, metrics=metrics,
                    order=["reference",*policy.encoders], clock_ns=DT)
    out = dict(qpos=qpos, tip_camera=tip_cam, camera_center=three(bank.arr["c"][f],center),
               camera_rotation=three(bank.arr["cr"][f],rotation),
               visible=bank.arr["human"][f][...,-2:].bool().cpu().numpy(),
               alive=traces["alive"].reshape(horizon,e,k), tip_mm=measured,
               axis_deg=traces["axis_deg"].reshape(horizon,e,k),
               timestamp_ns=np.array([r["first_ns"] for r in held])[None,:]+np.arange(horizon+1)[:,None]*DT)
    for name in ("decoded_hand_rad","measured_hand_rad","reference_hand_rad"):
        if name in traces:out[name]=traces[name]
    return out, metadata


def save(output, out, metadata):
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name+f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **out, metadata=json.dumps(metadata,ensure_ascii=False,allow_nan=False))
    os.replace(tmp,output)


def setup_torch(cfg):
    torch.manual_seed(cfg.algo.seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")


def capture(run, output, expected_sha, cohort_manifest=None, weights="final.pt", long=False, head_hand=None):
    from isaaclab.app import launch_simulation
    result, cfg = load_run(run, head_hand)
    held = result["heldout"]
    checkpoint = run / weights
    digest = sha(checkpoint)
    if expected_sha and digest != expected_sha:
        raise ValueError("Final checkpoint SHA256 mismatch")
    horizon=cfg.eval.eval_steps
    if long:
        if cohort_manifest or not result.get("long_heldout"):
            raise ValueError("Long captures use the run's own long-horizon clips")
        horizon,held=cfg.eval.long_eval_steps,result["long_heldout"]
    if cohort_manifest:
        cohort=json.loads(cohort_manifest.read_bytes())
        if cohort["index_sha256"]!=result["index_sha256"] or cohort["clock_ns"]!=DT:
            raise ValueError("Physical replay cohort uses a different reference clock")
        horizon,held=cohort["horizon"],cohort["heldout"]
    k=len(held)
    setup_torch(cfg)
    dev = "cuda:0"
    sim = physics_config(dev)
    with launch_simulation(sim, {"device":dev}), torch.no_grad():
        policy = load_policy(cfg, checkpoint, dev)
        e = len(policy.encoders)
        env = TrackingEnv(sim, max(32, e*k+1), seed=cfg.algo.seed, servo=cfg.task.servo)
        if env.meta["xml_sha256"] != result["asset"]:
            raise ValueError("Evaluation asset fingerprint mismatch")
        task = RecordedTask(env, e*k, cfg.task)
        if cfg.algo.unified_config:
            task.paired_window_dir = policy.net.cfg.paired_window_dir
        DomainRandomization(env, e*k, cfg.algo.seed+13)
        out, metadata = record(task, policy, held, horizon, cfg.data.data_seed+2)
    metadata |= dict(checkpoint_sha256=digest, asset_sha256=result["asset"],
                     cohort_sha256=sha(cohort_manifest) if cohort_manifest else None)
    save(output, out, metadata)
    print(f"{output}  {horizon} steps  {k} clips  {digest}", flush=True)


def corpus_files(held, max_steps, clips):
    """Spans grouped by similar length; each file replays its group up to the group's shortest span."""
    length = lambda r: min(r["windows"], max_steps or r["windows"])
    held = sorted(held, key=length)
    groups, i = [], 0
    while i < len(held):
        size = max(1, min(clips, STEP_BUDGET // length(held[i])))
        j = i+1
        while j < len(held) and j-i < size and length(held[j]) <= 1.25*length(held[i]):
            j += 1
        groups.append(held[i:j])
        i = j
    return groups


def capture_corpus(run, output, weights="final.pt", head_hand=None, roles=None, sample=None, max_seconds=None, clips=128):
    """Record any part of the reference corpus into a folder of capture files the viewer can browse."""
    from isaaclab.app import launch_simulation
    from .evaluate_corpus import CONTROL_HZ, ROLES, plan_spans, source_roles
    from .reference import OUT
    result, cfg = load_run(run, head_hand)
    index_path = OUT/"index.json"
    if sha(index_path) != result["index_sha256"]:
        raise ValueError("Local reference index differs from the run's")
    index = json.loads(index_path.read_bytes())
    rows = plan_spans(index, source_roles(index, cfg, result["index_sha256"]), set(roles or ROLES), sample, cfg.data.data_seed)
    held = []
    for i, j, role in rows:
        record_ = index["records"][i]
        held.append(dict({key:record_[key] for key in ("archive","sha256","split","source","vendor")}, **record_["spans"][j], role=role))
    max_steps = round(max_seconds*CONTROL_HZ) if max_seconds else None
    groups = corpus_files(held, max_steps, clips)
    checkpoint = run / weights
    digest = sha(checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    (output/"corpus.json").write_text(json.dumps(dict(run=str(run.resolve()), checkpoint_sha256=digest, roles=roles,
        sample=sample, max_steps=max_steps, files=[len(g) for g in groups]), indent=1))
    setup_torch(cfg)
    dev = "cuda:0"
    sim = physics_config(dev)
    with launch_simulation(sim, {"device":dev}), torch.no_grad():
        policy = load_policy(cfg, checkpoint, dev)
        e = len(policy.encoders)
        env = TrackingEnv(sim, max(32, e*clips+1), seed=cfg.algo.seed, servo=cfg.task.servo)
        if env.meta["xml_sha256"] != result["asset"]:
            raise ValueError("Evaluation asset fingerprint mismatch")
        task = RecordedTask(env, e*clips, cfg.task)
        DomainRandomization(env, env.count, cfg.algo.seed+13)
        for n, group in enumerate(groups):
            path = output/f"{n:04d}.npz"
            if path.exists():
                continue
            out, metadata = record(task, policy, group, None, cfg.data.data_seed+2, max_steps)
            metadata |= dict(checkpoint_sha256=digest, asset_sha256=result["asset"], cohort_sha256=None)
            save(path, out, metadata)
            print(f"{path}  {len(out['alive'])} steps  {len(group)} clips  [{n+1}/{len(groups)}]", flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path,help="Capture file, or a folder with --corpus")
    p.add_argument("--expected-sha")
    p.add_argument("--cohort-manifest",type=Path)
    p.add_argument("--weights",default="final.pt")
    p.add_argument("--long",action="store_true",help="Record the run's long-horizon clips instead of its held-out ones")
    p.add_argument("--head-hand-checkpoint",type=Path,help="Local copy of the run's frozen head/hand tokenizer")
    p.add_argument("--corpus",action="store_true",help="Record spans of the whole reference index into a folder")
    p.add_argument("--roles",nargs="+",help="Corpus roles: heldout long_heldout train eval_split unused")
    p.add_argument("--sample",type=int,help="Seeded random subset of this many corpus spans")
    p.add_argument("--max-seconds",type=float,help="Truncate corpus spans after this much reference time")
    p.add_argument("--clips-per-file",type=int,default=128)
    args=p.parse_args()
    if args.corpus:
        capture_corpus(args.run,args.out,args.weights,args.head_hand_checkpoint,args.roles,args.sample,args.max_seconds,args.clips_per_file)
    else:
        capture(args.run,args.out,args.expected_sha,args.cohort_manifest,args.weights,args.long,args.head_hand_checkpoint)
