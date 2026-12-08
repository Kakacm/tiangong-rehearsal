from dataclasses import dataclass, replace
import torch
from torch import Tensor

from ..losses.motion_fk import orthogonalize, physical_motion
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
    def __init__(self, model):
        self.model = model
        self._language = None
        self._policy_graph = None

    def solve(self, obs, steps, action=None, generator=None):
        if steps < 1:
            raise ValueError("Euler integration needs at least one step")
        cfg = self.model.cfg
        b, v, _, c, h, w = obs.vis_latent.shape
        dev = obs.proprio.device

        def noise(*dims):
            return torch.randn(dims, device=dev, generator=generator)

        x = Streams(
            noise(b, v, 1, c, h, w),
            noise(b, cfg.codec.action_dim + 58),
            noise(*obs.rtc_prefix.shape) if action is None else action,
            None if action is None else noise(b, v, cfg.grid.future_frames // 4, c, h, w),
        )
        same_text = (
            self._language is not None
            and torch.equal(self._language[0], obs.instruction_emb)
            and torch.equal(self._language[1], obs.instruction_mask)
        )
        if not same_text:
            self._policy_graph = None
        cache = KVCache(text=self._language[2] if same_text else [])
        if action is None and cfg.rtc.cuda_graph and dev.type == "cuda" and same_text:
            return self._replay_policy(obs, x, steps, cache)
        result = self._integrate(obs, x, steps, action, cache)
        if not same_text:
            self._language = obs.instruction_emb.detach().clone(), obs.instruction_mask.detach().clone(), cache.text
        return result

    def _replay_policy(self, obs, x, steps, cache):
        # Capture the ordinary Euler loop once per language/shape. New requests copy their
        # observation, committed prefix and independent noise into the fixed graph addresses.
        names = ("vis_latent", "view_mask", "proprio", "rtc_mask", "rtc_prefix")
        inputs = [getattr(obs, name) for name in names] + [x.kf_vis, x.kf_mot, x.action]
        signature = (steps, tuple((t.shape, t.dtype, t.device) for t in inputs))
        if self._policy_graph is None or self._policy_graph[0] != signature:
            static = [t.clone() for t in inputs]
            fixed = replace(obs, **dict(zip(names, static[: len(names)], strict=True)))
            noise = Streams(*static[len(names) :])
            if self.model.cfg.rtc.compile_inference:
                # Compile the full-query/cached-text variant before entering a CUDA capture.
                self._integrate(fixed, Streams(*static[len(names) :]), steps, None, KVCache(text=cache.text))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.device(obs.proprio.device), torch.cuda.graph(graph):
                out, prediction = self._integrate(fixed, noise, steps, None, cache)
            self._policy_graph = signature, static, graph, out, prediction
        _, static, graph, out, prediction = self._policy_graph
        for target, source in zip(static, inputs, strict=True):
            target.copy_(source)
        graph.replay()
        return Streams(out.kf_vis.clone(), out.kf_mot.clone(), out.action.clone()), replace(
            prediction, prog_logits=prediction.prog_logits.clone()
        )

    def _integrate(self, obs, x, steps, action, cache):
        cfg = self.model.cfg
        dev = obs.proprio.device
        zero = torch.zeros(len(obs.proprio), device=dev)
        for i in range(steps):
            s = zero + (1 - i / steps)
            cache.active_sigma = s[0]
            if action is None:
                x.action = torch.where(obs.rtc_mask[..., None], obs.rtc_prefix, x.action)
                sa = s[:, None].expand_as(obs.rtc_mask).masked_fill(obs.rtc_mask, 0)
            else:
                sa = torch.zeros_like(obs.rtc_mask, dtype=torch.float32)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cfg.train.bf16):
                y = self.model(obs, x, FlowTimes(zero, s, sa, s), cache)
            vel = y.velocity
            x = Streams(
                x.kf_vis - vel.kf_vis.float() / steps,
                x.kf_mot - vel.kf_mot.float() / steps,
                x.action - vel.action.float() / steps if action is None else action,
                None if x.fut_vis is None else x.fut_vis - vel.fut_vis.float() / steps,
            )
        if action is None:
            x.action = torch.where(obs.rtc_mask[..., None], obs.rtc_prefix, x.action.clamp(-1, 1))
        return x, y


class WAMPredictor:
    def __init__(self, model, video, bridge, stats):
        self.model, self.video, self.bridge, self.stats = model.eval(), video, bridge, stats
        self.denoiser = WAMDenoiser(self.model)

    def prepare_for_serving(self):
        # The deployment copy can retain the same bf16 GEMM weights across requests.
        if self.model.cfg.train.bf16 and next(self.model.parameters()).device.type == "cuda":
            for layer in self.model.modules():
                if isinstance(layer, torch.nn.Linear):
                    layer.to(dtype=torch.bfloat16)
            if self.model.cfg.rtc.compile_inference:
                for block in self.model.dit.blocks:
                    if self.model.cfg.model.init != "cosmos_predict2_5":
                        block.attn1.fuse_projections()
                    block.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
                self.video.prepare_for_serving()
                self.bridge.tokenizer.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})

    def _observe(self, obs):
        obs.validate(self.model.cfg)
        if obs.vis_latent is None:
            obs = replace(obs, vis_latent=self.video.encode(obs.images))
        return obs.to(next(self.model.parameters()).device)

    def _keyframe(self, x):
        d = self.bridge.dim
        return torch.cat(
            (
                x.kf_mot[:, :d].clamp(-1, 1),
                x.kf_mot[:, d : d + 43],
                orthogonalize(x.kf_mot[:, d + 43 : d + 49]),
                x.kf_mot[:, d + 49 :],
            ),
            -1,
        )

    @torch.inference_mode()
    def predict_policy(self, obs, num_steps=2, decode_keyframe_rgb=False, *, generator=None):
        obs = self._observe(obs)
        x, y = self.denoiser.solve(obs, num_steps, generator=generator)
        packet = self.bridge.to_s0_packet(x.action)
        packet.subtask_progress, packet.episode_progress, packet.subtask_done, packet.task_done = (
            y.prog_logits.float().sigmoid().unbind(-1)
        )
        return PolicyOutput(
            packet, x.action, x.kf_vis, self._keyframe(x), self.video.decode(x.kf_vis) if decode_keyframe_rgb else None
        )

    @torch.inference_mode()
    def predict_world(self, obs, sonic_action_trunk, num_steps=4, *, generator=None):
        obs = self._observe(obs)
        action = self.bridge.convert(sonic_action_trunk.to(obs.proprio))
        if action.shape != obs.rtc_prefix.shape:
            raise ValueError("World rollout requires a full action trunk on the control grid")
        x, y = self.denoiser.solve(obs, num_steps, action, generator)
        frames = self.video.decode(torch.cat((obs.vis_latent, x.fut_vis), 2))[:, :, self.model.cfg.grid.history :]
        robot = None if y.robot_motion is None else physical_motion(self.stats, "robot_motion", y.robot_motion)
        smpl = None if y.smpl_motion is None else physical_motion(self.stats, "smpl_motion", y.smpl_motion)
        return WorldRolloutOutput(x.fut_vis, frames, robot, smpl, self.video.decode(x.kf_vis), self._keyframe(x))
