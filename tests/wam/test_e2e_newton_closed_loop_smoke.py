from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
import torch

from tiangong_rehearsal.wam.contracts.deploy_contract import DeployContract, ContractMismatchError
from tiangong_rehearsal.wam.deployment.server import WAMServer
from tiangong_rehearsal.wam.evaluation.sim_eval import closed_loop
from tiangong_rehearsal.wam.inference.predictor import WAMPredictor
from tiangong_rehearsal.wam.inference.rtc_buffer import RealTimeChunkBuffer, WirePlan
from tiangong_rehearsal.wam.losses.flow_matching import training_inputs
from tiangong_rehearsal.wam.losses.progress import progress_loss
from tiangong_rehearsal.wam.models.wam_model import WAMModel


@pytest.mark.parametrize("episode", ["physical"], indirect=True)
def test_newton_100_control_ticks(episode, device, record_property):
    torch.manual_seed(43)
    cfg = episode.cfg
    cfg.model = replace(cfg.model, hidden_size=96, heads=4, layers=2, ffn_dim=192)
    model = WAMModel(cfg).to(device)
    # Calibrate the *real* completion head with terminal supervision from the captured pilot.
    # This tests a completed instruction, not the task-success accuracy of a pretrained policy.
    rec, _ = episode.index[-1]
    episode.index.append((rec, 3_980_000_000))
    terminal = episode[-1].to(device)
    assert terminal.done.all() and (terminal.progress == 1).all()
    model.requires_grad_(False)
    model.progress.requires_grad_(True)
    opt = torch.optim.AdamW(model.progress.parameters(), lr=0.01)
    for _ in range(48):
        flow = training_inputs(terminal, cfg)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            pred = model(flow.obs, replace(flow.noisy, fut_vis=None), flow.times)
        opt.zero_grad(set_to_none=True)
        progress_loss(pred.prog_logits, terminal).backward()
        opt.step()
    predictor = WAMPredictor(model, episode.video, episode.bridge, episode.stats)
    sonic = episode.sonic
    contract = DeployContract.from_files(sonic.cfg.body_checkpoint, cfg.data.norm_stats)
    server = WAMServer(predictor, contract, contract)
    with pytest.raises(ContractMismatchError):
        WAMServer(predictor, contract, replace(contract, norm_stats_sha256="b" * 64))
    pose = Path(sonic.cfg.body_checkpoint).parent / "visual_020000/rollouts.npz"
    with np.load(pose) as capture:
        initial = torch.tensor(capture["qpos"][0, 1, 0], dtype=torch.float)
    result = closed_loop(
        cfg, server, sonic, (terminal.obs.instruction_emb, terminal.obs.instruction_mask), initial, cfg.data.norm_stats
    )
    record_property("ticks", result.steps)
    record_property("replans", result.replans)
    record_property("status", result.status)
    assert (result.steps, result.replans) == (100, 5)
    assert result.status == "COMPLETED" and result.hold_since_ns is not None
    assert result.command_rad.shape == result.effort_nm.shape == (100, 43)
    assert torch.isfinite(result.command_rad).all() and torch.isfinite(result.effort_nm).all()
    assert (result.command_rad >= result.position_lo).all() and (result.command_rad <= result.position_hi).all()
    assert (result.effort_nm.abs() <= result.effort_limits + 1e-3).all() and result.effort_nm.abs().max() > 0
    for data, frames in ((result.keyframe_rgb, 1), (result.future_rgb, 8)):
        assert data.shape == (1, 1, frames, 3, 224, 320) and data.dtype == torch.uint8 and data.unique().numel() > 1


def test_rtc_contiguous_handoff_and_hysteresis(episode, device):
    cfg = episode.cfg
    buf = RealTimeChunkBuffer(cfg.grid, cfg.rtc, device)
    plan = episode.bridge.to_s0_packet(episode[0].action_trunk.to(device))
    wire = WirePlan(
        plan.wire,
        plan.wire[:, 0],
        torch.ones(1, 2, device=device),
        torch.tensor([[1.0, 0.8]], device=device),
    )
    dt = cfg.grid.dt_ns
    req = buf.request(0, 0)
    buf.commit(req, wire, 0)
    for tick in range(20):
        body, hh = buf.take(tick * dt)
        assert torch.equal(body, plan.body_fsq[:, tick])
        assert torch.equal(hh[:, :2], plan.head_hand_cmd_rad[:, tick + 3, :2])
        assert torch.equal(hh[:, 2:], plan.head_hand_cmd_rad[:, tick + 1, 2:])
    req = buf.request(20 * dt, 4)
    assert torch.equal(req.prefix[:, :4], wire.actions[:, 20:24]) and req.mask.sum() == 4
    candidate = replace(wire, actions=wire.actions.roll(3, 1), done=torch.ones_like(wire.done))
    buf.commit(req, candidate, 20 * dt)
    for i in range(4):
        body, hh = buf.take((20 + i) * dt)
        assert torch.equal(body, plan.body_fsq[:, 20 + i])
        assert torch.equal(hh[:, :2], plan.head_hand_cmd_rad[:, 23 + i, :2])
        assert torch.equal(hh[:, 2:], plan.head_hand_cmd_rad[:, 21 + i, 2:])
    assert buf.status == "RUNNING"
    req = buf.request(40 * dt, 4)
    with pytest.raises(ValueError, match="deadline"):
        buf.commit(req, candidate, 45 * dt)
