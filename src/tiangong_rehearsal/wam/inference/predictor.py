from dataclasses import dataclass, replace
import torch
from torch import Tensor

from ..models.dit_backbone import KVCache
from ..models.wam_model import FlowTimes, Streams
from ..tokenizers.sonic_bridge import SonicActionPacket


@dataclass
class PolicyOutput:
    packet: SonicActionPacket
    action_trunk: Tensor
    kf_vis_latent: Tensor
    kf_motion: Tensor
    keyframe_rgb: Tensor | None


@dataclass
class WorldRolloutOutput:
    future_video_latent: Tensor
    future_rgb: Tensor
    future_robot_motion: Tensor | None
    future_smpl_motion: Tensor | None
    keyframe_rgb: Tensor
    kf_motion: Tensor


class WAMDenoiser:
    def __init__(self,model):
        self.model = model
        self._language = None

    def solve(self,obs,steps,action=None,generator=None):
        if steps < 1:
            raise ValueError("Euler integration needs at least one step")
        cfg = self.model.cfg
        b,v,_,c,h,w = obs.vis_latent.shape
        dev = obs.proprio.device
        def noise(*dims):
            return torch.randn(dims,device=dev,generator=generator)
        x = Streams(noise(b,v,1,c,h,w),noise(b,cfg.codec.action_dim+58),noise(*obs.rtc_prefix.shape) if action is None else action,
                    None if action is None else noise(b,v,cfg.grid.future_frames//4,c,h,w))
        cache = KVCache()
        if self._language is not None:
            emb,mask,kv = self._language
            if torch.equal(emb,obs.instruction_emb) and torch.equal(mask,obs.instruction_mask):
                cache.text = kv
        zero = torch.zeros(b,device=dev)
        for i in range(steps):
            s = zero + (1-i/steps)
            if action is None:
                x.action = torch.where(obs.rtc_mask[...,None],obs.rtc_prefix,x.action)
                sa = s[:,None].expand_as(obs.rtc_mask).masked_fill(obs.rtc_mask,0)
            else:
                sa = torch.zeros_like(obs.rtc_mask,dtype=torch.float32)
            with torch.autocast(dev.type,dtype=torch.bfloat16,enabled=cfg.train.bf16):
                y = self.model(obs,x,FlowTimes(zero,s,sa,s),cache)
            vel = y.velocity
            x = Streams(x.kf_vis-vel.kf_vis.float()/steps,x.kf_mot-vel.kf_mot.float()/steps,
                        x.action-vel.action.float()/steps if action is None else action,
                        None if x.fut_vis is None else x.fut_vis-vel.fut_vis.float()/steps)
        if action is None:
            x.action = torch.where(obs.rtc_mask[...,None],obs.rtc_prefix,x.action)
        self._language = obs.instruction_emb.detach().clone(),obs.instruction_mask.detach().clone(),cache.text
        return x,y


class WAMPredictor:
    def __init__(self,model,video,bridge,stats):
        self.model,self.video,self.bridge,self.stats = model.eval(),video,bridge,stats
        self.denoiser = WAMDenoiser(self.model)

    def _observe(self,obs):
        obs.validate(self.model.cfg)
        if obs.vis_latent is None:
            obs = replace(obs,vis_latent=self.video.encode(obs.images))
        return obs.to(next(self.model.parameters()).device)

    def _keyframe(self,x):
        d = self.bridge.dim
        return torch.cat((x.kf_mot[:,:d],self.stats.denormalize("robot_motion",x.kf_mot[:,d:])),-1)

    @torch.inference_mode()
    def predict_policy(self,obs,num_steps=2,decode_keyframe_rgb=False,*,generator=None):
        obs = self._observe(obs)
        x,y = self.denoiser.solve(obs,num_steps,generator=generator)
        packet = self.bridge.to_s0_packet(x.action)
        packet.subtask_progress,packet.episode_progress,packet.subtask_done,packet.task_done = y.prog_logits.float().sigmoid().unbind(-1)
        return PolicyOutput(packet,x.action,x.kf_vis,self._keyframe(x),self.video.decode(x.kf_vis) if decode_keyframe_rgb else None)

    @torch.inference_mode()
    def predict_world(self,obs,sonic_action_trunk,num_steps=4,*,generator=None):
        obs = self._observe(obs)
        action = self.bridge.convert(sonic_action_trunk.to(obs.proprio))
        if action.shape != obs.rtc_prefix.shape:
            raise ValueError("World rollout requires a full action trunk on the control grid")
        x,y = self.denoiser.solve(obs,num_steps,action,generator)
        frames = self.video.decode(torch.cat((obs.vis_latent,x.fut_vis),2))[:,:,self.model.cfg.grid.history:]
        robot = None if y.robot_motion is None else self.stats.denormalize("robot_motion",y.robot_motion.float())
        smpl = None if y.smpl_motion is None else self.stats.denormalize("smpl_motion",y.smpl_motion.float())
        return WorldRolloutOutput(x.fut_vis,frames,robot,smpl,self.video.decode(x.kf_vis),self._keyframe(x))

