"""Closed-loop S1/S0 evaluation on the repository's 4 x 5 ms Tiangong Newton plant."""

import argparse
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
from threading import Event, Thread
from uuid import uuid4

import mujoco as mj
import numpy as np
import torch
import warp as wp

from ... import paths
from ...sonic.config import load_sonic_config
from ...sonic.unified_policy import build_policy
from ...tracking.config.load import load_run_config
from ...tracking.env import TrackingEnv, physics_config
from ...tracking.tasks.tiangong import TrackingTask
from ..configs.schema import load_wam_config
from ..contracts.tensors import WAMObservationBatch
from ..deployment.server import WAMServer
from ..deployment.sonic_client import SonicClient
from ..tokenizers.language_vlm import CosmosLanguageEncoder


@dataclass
class ClosedLoopResult:
    steps: int
    replans: int
    status: str
    hold_since_ns: int | None
    command_rad: torch.Tensor
    effort_nm: torch.Tensor
    effort_limits: torch.Tensor
    position_lo: torch.Tensor
    position_hi: torch.Tensor
    keyframe_rgb: torch.Tensor
    future_rgb: torch.Tensor


class CameraHistory:
    def __init__(self, env, task, cfg):
        self.env, self.task, self.cfg = env, task, cfg
        self.samples = deque(maxlen=2 + cfg.grid.history * cfg.grid.dt_vis_ms // 20)
        self.data = mj.MjData(env.mj)
        self.renderer = mj.Renderer(env.mj, cfg.grid.height, cfg.grid.width)
        self.camera = env.mj.body("camera_head_link").id
        calibration = json.loads(paths.HEAD_CAMERA.read_text())["color"]["intrinsics"]
        env.mj.vis.global_.fovy = np.rad2deg(2 * np.arctan(calibration["height"] / (2 * calibration["fy"])))

    def capture(self, ns, prev):
        self.data.qpos[:] = self.env.mj_qpos()[0].cpu().numpy()
        mj.mj_forward(self.env.mj, self.data)
        self.renderer.update_scene(self.data)
        opt = self.data.xmat[self.camera].reshape(3, 3)
        for camera in self.renderer.scene.camera:
            camera.pos[:] = self.data.xpos[self.camera]
            camera.forward[:] = opt[:, 2]
            camera.up[:] = -opt[:, 1]
        rgb = torch.from_numpy(self.renderer.render().copy()).permute(2, 0, 1)
        state = self.task.read()
        frame = self.task.proprio(state, prev)[0]
        self.samples.append((ns, rgb, frame))

    def observation(self, emb, mask):
        g = self.cfg.grid
        series = list(self.samples)
        times = torch.tensor([s[0] for s in series])
        ns = times[-1]
        ix = (
            torch.searchsorted(
                times, ns + (torch.arange(g.history) + 1 - g.history) * g.dt_vis_ms * 1_000_000, right=True
            )
            - 1
        )
        if ix.min() < 0 or len(series) < 10:
            raise ValueError("Insufficient actual sensor history")
        rgb = torch.stack([series[i][1] for i in ix])[None, None]
        obs = WAMObservationBatch(
            ns[None],
            times[ix][None],
            times[-10:][None],
            torch.stack([s[2] for s in series[-10:]])[None],
            torch.ones(1, 1, dtype=torch.bool),
            emb,
            mask,
            torch.zeros(1, g.horizon, self.cfg.codec.action_dim),
            torch.zeros(1, g.horizon, dtype=torch.bool),
            rgb,
        )
        obs.validate(self.cfg)
        return obs


@torch.inference_mode()
def closed_loop(cfg, server, sonic, language, initial_qpos, stats_path, steps=100):
    from isaaclab.app import launch_simulation

    dev = next(sonic.parameters()).device
    sim = physics_config(str(dev))
    run_cfg = load_run_config(Path(sonic.cfg.body_checkpoint).with_name("setup.json"))
    run_cfg.task.action.head_hand_checkpoint = Path(sonic.cfg.head_hand_checkpoint)
    run_cfg.task.action.head_hand_checkpoint_sha256 = sonic.cfg.head_hand_sha256
    endpoint = "inproc://wam-" + uuid4().hex
    stop, ready = Event(), Event()
    thread = Thread(target=server.serve, args=(endpoint,), kwargs={"stop": stop, "ready": ready})
    thread.start()
    try:
        if not ready.wait(10):
            raise TimeoutError("WAM server failed to bind")
        with launch_simulation(sim, {"device": str(dev)}):
            env = TrackingEnv(sim, 1, servo=run_cfg.task.servo)
            task = TrackingTask(env, run_cfg.task)
            env.reset(torch.tensor([0], device=dev), initial_qpos.to(dev).reshape(1, -1))
            client = SonicClient(cfg, sonic, stats_path, env, endpoint)
            history = CameraHistory(env, task, cfg)
            try:
                baseline = env.coordinates()[0][:, env.drive_q].clone().clamp(env.lo, env.hi)
                previous = (baseline[:, :29] - client.action.neutral[:29]) / client.action.scale[:29]
                warmup = max(9, (cfg.grid.history - 1) * cfg.grid.dt_vis_ms // 20)
                for tick in range(-warmup, 0):
                    history.capture((warmup + tick) * cfg.grid.dt_ns, previous)
                    env.step(baseline)
                client.last_action = previous
                cmd_series, efforts = [], []
                plant_model = env.solver.mj_model
                dofs = []
                for name in env.drives:
                    (joint,) = [j for j in range(plant_model.njnt) if plant_model.joint(j).name.endswith("_" + name)]
                    dofs.append(int(plant_model.jnt_dofadr[joint]))
                limits = torch.tensor([env.meta["parameters"][n]["effort_limit_sim"] for n in env.drives], device=dev)
                for tick in range(steps):
                    ns = (warmup + tick) * cfg.grid.dt_ns
                    history.capture(ns, client.last_action)
                    if tick % cfg.rtc.replan_ticks == 0:
                        obs = history.observation(*language)
                        if tick == 0 and (cfg.rtc.cuda_graph or cfg.rtc.compile_inference):
                            client.warmup(obs)
                        client.replan(obs, cfg.rtc.latency_ticks if tick else 0)
                    if (
                        client.pending is not None
                        and ns == client.pending.anchor_ns + client.pending.delay * cfg.grid.dt_ns
                    ):
                        # The simulated clock advances independently of host rendering/inference speed.
                        client.finish(ns, wait=True)
                    hist = torch.stack([s[2] for s in list(history.samples)[-10:]])[None]
                    cmd = client.command(ns, hist)
                    applied, _ = env.step(cmd)
                    torque = wp.to_torch(env.solver.mjw_data.qfrc_actuator)[0, dofs].clone()
                    if (
                        not torch.isfinite(torque).all()
                        or (torque.abs() > limits + 1e-3).any()
                        or not torch.isfinite(applied).all()
                        or (applied < env.lo - 1e-5).any()
                        or (applied > env.hi + 1e-5).any()
                    ):
                        raise ValueError("Newton effort or applied target exceeds its drive limits")
                    cmd_series.append(cmd[0].cpu())
                    efforts.append(torque.cpu())
                obs = history.observation(*language)
                wire = client.buffer.plan.tokens.cpu()
                zero = torch.zeros_like(wire)
                payload = {k: v for k, v in vars(obs).items() if k != "rtc_prefix"}
                world = client.rpc("world", observation=payload, prefix_104=zero, action_104=wire)
                return ClosedLoopResult(
                    steps,
                    client.replans,
                    client.buffer.status.value,
                    client.buffer.hold_since,
                    torch.stack(cmd_series),
                    torch.stack(efforts),
                    limits.cpu(),
                    env.lo.cpu(),
                    env.hi.cpu(),
                    world["keyframe_rgb"],
                    world["future_rgb"],
                )
            finally:
                client.close()
                history.renderer.close()
    finally:
        stop.set()
        thread.join()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--initial-qpos", required=True, type=Path, help="MuJoCo-order initial pose .npy")
    p.add_argument("--instruction", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--set", action="append", default=[])
    args = p.parse_args()
    cfg = load_wam_config(args.config, args.set)
    sonic = build_policy(load_sonic_config(cfg.sonic_config)).to(args.device)
    language = CosmosLanguageEncoder(
        cfg.codec.language_path,
        Path(cfg.data.manifest).parent / "language_cache",
        args.device,
        cfg.codec.language_layer,
    )
    emb, mask = language.encode(args.instruction)
    server = WAMServer.from_checkpoint(cfg, args.checkpoint, args.device)
    q = torch.from_numpy(np.load(args.initial_qpos, allow_pickle=False)).float()
    result = closed_loop(cfg, server, sonic, (emb, mask), q, cfg.data.norm_stats, args.steps)
    print(
        json.dumps(
            dict(
                steps=result.steps,
                replans=result.replans,
                status=result.status,
                peak_effort_nm=result.effort_nm.abs().max().item(),
            )
        )
    )


if __name__ == "__main__":
    main()
