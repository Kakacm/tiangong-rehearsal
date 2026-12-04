"""Record the two physical policy rollouts and their shared reference on the evaluation clock."""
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
from .models.sonic import policy_from_config
from .tasks.reference_bank import ReferenceMotionBank
from .tasks.state import rot
from .tasks.rewards import reward_options
from .tasks.tiangong import TiangongTrackingTask


class RecordedTask(TiangongTrackingTask):
    def __init__(self, env, lanes, action_mode, **reward_config):
        super().__init__(env,action_mode,**reward_config)
        self.lanes = lanes
        self.poses = []
        self.optics = []

    def read(self):
        state = super().read()
        self.poses.append(self.env.mj_qpos()[:self.lanes].clone())
        p, r = self.actual_fk()
        self.optics.append(self.fk.observations(p[:self.lanes], r[:self.lanes]))
        return state


def capture(run, output, expected_sha, cohort_manifest=None, weights="final.pt"):
    from isaaclab.app import launch_simulation
    manifest=run/"result.json"
    result=json.loads((manifest if manifest.exists() else run/"setup.json").read_bytes())
    cfg, held = result["config"], result["heldout"]
    checkpoint = run / weights
    digest = sha(checkpoint)
    if expected_sha and digest != expected_sha:
        raise ValueError("Final checkpoint SHA256 mismatch")
    horizon=cfg["eval_steps"]
    if cohort_manifest:
        cohort=json.loads(cohort_manifest.read_bytes())
        if cohort["index_sha256"]!=result["index_sha256"] or cohort["clock_ns"]!=DT:
            raise ValueError("Physical replay cohort uses a different reference clock")
        horizon,held=cohort["horizon"],cohort["heldout"]
    k=len(held)
    spans = [(r, {key:r[key] for key in ("start", "stop", "first_ns", "samples", "windows")}) for r in held]
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    dev = "cuda:0"
    sim = physics_config(dev)
    with launch_simulation(sim, {"device":dev}), torch.no_grad():
        env = TrackingEnv(sim, max(32, 2*k+1), seed=cfg["seed"])
        if env.meta["xml_sha256"] != result["asset"]:
            raise ValueError("Evaluation asset fingerprint mismatch")
        task = RecordedTask(env, 2*k, cfg.get("action_mode","legacy"), **reward_options(cfg))
        bank = ReferenceMotionBank(spans, task.fk, dev, task.action_mode, task.reward_max)
        DomainRandomization(env, 2*k, cfg["seed"]+13)
        policy = policy_from_config(cfg).to(dev)
        ck=torch.load(checkpoint,map_location=dev,weights_only=True)
        policy.load_state_dict(ck["policy"] if "policy" in ck else ck)
        metrics, traces = evaluate(task, bank, policy, cfg["data_seed"]+2, horizon, trace=True)
        if len(task.poses) != horizon+1:
            raise RuntimeError("Expected reset and one recorded pose per control step")
        f = bank.starts[None, :] + torch.arange(horizon+1, device=dev)[:, None]
        ref_pose = torch.cat((bank.arr["root_p"][f], rot.mat_to_quat(bank.arr["root_R"][f]),
                              bank.arr["q"][f][..., task.mj_driver]*task.mj_mul), dim=-1)
        def three(ref, actual):
            return torch.stack((ref, actual[:, :k], actual[:, k:]), dim=1).cpu().numpy()
        center, rotation, tips = (torch.stack(part) for part in zip(*task.optics))
        qpos = three(ref_pose, torch.stack(task.poses))
        tip_cam = three(bank.arr["tips"][f], tips)
        measured = np.asarray(traces["tip_mm"]).reshape(horizon,2,k,2,2)
        np.testing.assert_allclose(np.linalg.norm(tip_cam[1:,1:]-tip_cam[1:,:1], axis=-1)[np.isfinite(measured)]*1000,
                                   measured[np.isfinite(measured)], atol=.02, rtol=0.)
        metadata = dict(checkpoint_sha256=digest, asset_sha256=result["asset"], heldout=held,
                        cohort_sha256=sha(cohort_manifest) if cohort_manifest else None,
                        hinge_names=env.names, seed=cfg["data_seed"]+2, metrics=metrics,
                        order=["reference","robot","human"], clock_ns=DT)
        out = dict(qpos=qpos, tip_camera=tip_cam, camera_center=three(bank.arr["c"][f],center),
                   camera_rotation=three(bank.arr["cr"][f],rotation),
                   visible=bank.arr["human"][f][...,-2:].bool().cpu().numpy(),
                   alive=traces["alive"].reshape(horizon,2,k), tip_mm=measured,
                   axis_deg=traces["axis_deg"].reshape(horizon,2,k),
                   timestamp_ns=np.array([r["first_ns"] for r in held])[None,:]+np.arange(horizon+1)[:,None]*DT,
                   metadata=json.dumps(metadata,ensure_ascii=False,allow_nan=False))
        for name in ("decoded_hand_rad","measured_hand_rad","reference_hand_rad"):
            if name in traces:out[name]=traces[name]
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name+f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **out)
    os.replace(tmp,output)
    print(f"{output}  {horizon} steps  {k} clips  {digest}", flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--expected-sha")
    p.add_argument("--cohort-manifest",type=Path)
    p.add_argument("--weights",default="final.pt")
    args=p.parse_args()
    capture(args.run,args.out,args.expected_sha,args.cohort_manifest,args.weights)
