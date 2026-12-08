import argparse
import json
import torch
from torch.nn import functional as F

from ..losses.flow_matching import mean_valid
from ..inference.predictor import WAMPredictor
from ..datasets.cache_latents import build_dataset
from ..tokenizers.base import build_video
from ..tokenizers.sonic_bridge import SonicBridge
from ...sonic.config import load_sonic_config
from ...sonic.unified_policy import build_policy
from ..models.wam_model import WAMModel
from ..contracts.deploy_contract import DeployContract
from ..trainer.checkpoint import read_checkpoint
from ..configs.schema import load_wam_config


def image_metrics(pred,target,mask):
    x,y = (v.float().flatten(0,2)/255. for v in (pred,target))
    t = pred.shape[2]
    weight = mask.flatten().repeat_interleave(t)
    mse = (x-y).square().mean((1,2,3))
    coords = torch.arange(-5,6,device=x.device)/1.5
    g = (-coords.square()/2).softmax(0)
    kernel = (g[:,None]*g[None,:]).expand(3,1,11,11).contiguous()
    def smooth(a):
        return F.conv2d(a,kernel,groups=3)
    mx,my = smooth(x),smooth(y)
    vx,vy,cov = smooth(x*x)-mx*mx,smooth(y*y)-my*my,smooth(x*y)-mx*my
    ssim = ((2*mx*my+.01**2)*(2*cov+.03**2)/((mx.square()+my.square()+.01**2)*(vx+vy+.03**2))).mean((1,2,3))
    return mean_valid(-10*torch.log10(mse.clamp_min(1e-12)),weight),mean_valid(ssim,weight)


@torch.inference_mode()
def evaluate_window(predictor,batch,seed=0):
    dev = batch.obs.proprio.device
    rng = torch.Generator(device=dev).manual_seed(seed)
    policy = predictor.predict_policy(batch.obs,decode_keyframe_rgb=True,generator=rng)
    world = predictor.predict_world(batch.obs,batch.action_trunk,generator=rng)
    wire = predictor.bridge.to_s0_packet(batch.action_trunk)
    metrics = dict(action_l1=mean_valid((policy.action_trunk-batch.action_trunk).abs(),batch.action_mask),
                   fsq_match=mean_valid((policy.packet.tokens==wire.tokens).float(),batch.action_mask))
    if world.future_robot_motion is not None:
        target = predictor.stats.denormalize("robot_motion",batch.robot_motion)
        wrist_error = (world.future_robot_motion[...,52:]-target[...,52:]).unflatten(-1,(2,3)).norm(dim=-1)
        metrics["wrist_mm"] = 1000*mean_valid(wrist_error,batch.robot_motion_mask)
    video = predictor.video
    kf = video.decode(batch.kf_vis_latent)
    z = torch.cat((batch.obs.vis_latent,batch.fut_vis_latent),2)
    future = video.decode(z)[:,:,predictor.model.cfg.grid.history:]
    metrics["kf_psnr"],metrics["kf_ssim"] = image_metrics(policy.keyframe_rgb,kf,batch.has_kf_vis)
    metrics["world_psnr"],metrics["world_ssim"] = image_metrics(world.future_rgb,future,batch.has_fut_vis)
    pred = torch.stack((policy.packet.subtask_done,policy.packet.task_done),1)>.5
    valid = torch.stack((batch.has_subtask,torch.ones_like(batch.has_subtask)),1)
    actual = batch.done.bool()
    for i,name in enumerate(("subtask","task")):
        for key,flags in (("tp",pred & actual),("fp",pred & ~actual),("fn",~pred & actual)):
            metrics[f"{name}_{key}"] = (flags & valid)[:,i].sum()
    return metrics,policy.keyframe_rgb,world.future_rgb


def aggregate(records):
    metrics = {k:sum(float(row[k]) for row in records)/len(records) for k in records[0]}
    for name in ("subtask","task"):
        tp,fp,fn = (metrics.pop(f"{name}_{key}") for key in ("tp","fp","fn"))
        metrics[f"{name}_done_f1"] = 2*tp/max(1e-12,2*tp+fp+fn)
    return metrics


def load_predictor(cfg,directory,device,stats):
    scfg = load_sonic_config(cfg.sonic_config)
    contract = DeployContract.from_files(scfg.body_checkpoint,scfg.head_hand_checkpoint,cfg.data.norm_stats)
    state = read_checkpoint(directory,contract)
    from ..configs.schema import WAMExperimentConfig, _typed
    saved_cfg = _typed(WAMExperimentConfig,state["config"],"checkpoint")
    if saved_cfg.grid != cfg.grid or saved_cfg.codec != cfg.codec or saved_cfg.model != cfg.model:
        raise ValueError("Inference grid, codec or model differs from checkpoint")
    if stats.sha256!=contract.norm_stats_sha256:
        raise ValueError("Inference normalization differs from checkpoint")
    model = WAMModel(cfg,load_pretrained=False).to(device)
    model.load_state_dict(state["ema"],strict=True)
    sonic = build_policy(scfg).to(device)
    return WAMPredictor(model,build_video(cfg.codec,device),SonicBridge(sonic.bridge.tokenizer,cfg.codec.bridge_mode),stats)


def main():
    p=argparse.ArgumentParser(description="Evaluate EMA on a deterministic split")
    p.add_argument("--config",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--set",action="append",default=[])
    args=p.parse_args()
    cfg=load_wam_config(args.config,args.set)
    data=build_dataset(cfg,"val",args.device)
    predictor=load_predictor(cfg,args.checkpoint,args.device,data.stats)
    rows=[evaluate_window(predictor,data[i].to(args.device),cfg.train.seed+i)[0] for i in range(len(data))]
    print(json.dumps(aggregate(rows),indent=2))


if __name__=="__main__":
    main()

