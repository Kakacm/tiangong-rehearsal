from dataclasses import replace
from itertools import repeat
import pytest
import torch

from tiangong_rehearsal.sonic.train_align import train_align
from tiangong_rehearsal.tracking.models.sonic import BodySonic
from tiangong_rehearsal.wam.contracts.deploy_contract import DeployContract, ContractMismatchError
from tiangong_rehearsal.wam.configs.schema import load_wam_config
from tiangong_rehearsal.wam.tokenizers.sonic_bridge import SonicBridge


def test_real_radix_sweep(s0, device, record_property):
    bridge = s0.bridge
    lo, hi = bridge.tokenizer.bounds.T
    expected = lo + (hi - lo) * torch.arange(1024, device=device)[:, None] / 1023
    q = expected[:, None].expand(-1, 10, -1)
    body = torch.zeros(1024, 2, 32, device=device)
    smooth = bridge.from_reference(body, q, torch.zeros_like(q))
    packet = bridge.to_s0_packet(smooth)
    assert smooth.shape == (1024, 78) and packet.tokens.shape == (1024, 104)
    decoded = bridge.tokenizer.decode(packet.head_hand_fsq)[0]
    assert torch.equal(decoded, packet.head_hand_cmd_rad)
    max_deg = (decoded - expected).abs().rad2deg().max().item()
    record_property("max_error_deg", max_deg)
    assert max_deg < 0.2
    assert (decoded.diff(dim=0) - (hi - lo) / 1023).abs().rad2deg().max() < 0.2
    direct = SonicBridge(bridge.tokenizer, "direct_104d")
    assert torch.equal(direct.to_s0_packet(packet.tokens).tokens, packet.tokens)


def test_fifty_alignment_steps_and_controller_identity(s0, device, record_property):
    torch.manual_seed(33)
    b = 128
    # Paired windows span a low-dimensional continuous motion shared by all three sensors.
    latent = torch.randn(b, 8, device=device)

    def project(d):
        return (latent @ torch.randn(8, 10 * d, device=device) * 0.08).view(b, 10, d)

    batch = {
        k: project(d)
        for k, d in (("robot", 64), ("human_ego", 35), ("smpl", 159), ("human_ego_hand", 128), ("smpl_hand", 128))
    }
    # Use kinematically realizable robot targets from the frozen decoder.
    target_code = s0.code((latent @ torch.randn(8, 64, device=device) * 0.25).view(b, 2, 32))
    batch["robot"] = s0.anchor.kin(target_code.contiguous()).detach()
    batch.update(
        motion_ok=torch.ones(b, 10, dtype=torch.bool, device=device),
        hand_visible=torch.ones(b, 2, dtype=torch.bool, device=device),
        hh_target=project(14)[:, 0],
    )
    cfg = replace(s0.cfg, lr=2e-5, min_lr=1e-5, bf16=False)
    s0.cfg = cfg
    curve = list(train_align(s0, repeat(batch), 50))
    for name in ("align", "cycle", "recon"):
        values = [row[name] for row in curve]
        assert values[-1] < values[0]
        assert all(y <= x for x, y in zip(values, values[1:])), (name, values)
    raw = BodySonic(quantized=True, head_hand_conditioning=True).to(device)
    raw.load_state_dict(torch.load(cfg.body_checkpoint, weights_only=True, map_location=device)["policy"])
    q = project(43)
    rot = torch.eye(3, device=device).expand(b, 10, 3, 3)
    ref = dict(q=q, qd=project(43), root_R=rot)
    ref["head_hand_tokens"] = s0.bridge.tokenizer(q[..., 29:], ref["qd"][..., 29:])[0]
    history = project(121)
    wire = s0.encode_reference(ref, rot[:, 0])
    action = s0.step_controller_50hz(wire, history)
    assert action.shape == (b, 29)
    expected = raw.commands(ref, rot[:, 0], history)[0]
    record_property("controller_max_abs_diff", (action - expected).abs().max().item())
    torch.testing.assert_close(action, expected, rtol=0, atol=1e-6)


def test_immutable_contract_and_mismatches(s0, tmp_path):
    stats = tmp_path / "stats.json"
    stats.write_text("{}")
    c = DeployContract.from_files(s0.cfg.body_checkpoint, s0.cfg.head_hand_checkpoint, stats)
    c.write(tmp_path)
    c.verify(DeployContract.read(tmp_path / "deploy_contract.json"))
    for change in ({"drive_names": c.drive_names[::-1]}, {"dt_ns": 1}, {"head_hand_checkpoint_sha256": "a" * 64}):
        with pytest.raises(ContractMismatchError):
            replace(c, **change).write(tmp_path)


def test_config_inheritance_and_rejection(tmp_path):
    cfg = load_wam_config("configs/wam/stage3_rtc.yaml", ["rtc.max_ticks=16"])
    assert cfg.rtc.train_prefix and cfg.rtc.max_ticks == 16 and cfg.train.lr == 1e-5
    with pytest.raises(ValueError):
        load_wam_config("configs/wam/base_turbo.yaml", ["model.unknown=2"])
    file = tmp_path / "a.yaml"
    file.write_text("base_config: a.yaml")
    with pytest.raises(ValueError, match="Cyclic"):
        load_wam_config(file)


def test_supermimic_mixed_lanes(s0, device):
    from tiangong_rehearsal.sonic.supermimic import SuperMimicPolicy

    policy = SuperMimicPolicy(s0)
    b = 3
    ref = dict(
        q=torch.randn(b, 10, 43, device=device),
        qd=torch.randn(b, 10, 43, device=device),
        root_R=torch.eye(3, device=device).expand(b, 10, 3, 3),
    )
    ref["head_hand_tokens"] = s0.bridge.tokenizer(ref["q"][..., 29:], ref["qd"][..., 29:])[0]
    for name, dim in (("human_ego", 35), ("smpl", 159)):
        ref[name] = torch.randn(b, 10, dim, device=device)
    actions, _, losses = policy.commands(
        ref,
        ref["root_R"][:, 0],
        torch.randn(b, 10, 121, device=device),
        torch.arange(b, device=device),
        auxiliary=True,
        per_sample=True,
    )
    (actions.square().mean() + sum(v.mean() for v in losses.values())).backward()
    assert all(w.grad.norm() > 0 for w in policy.gradient_inputs().values())
    assert s0.anchor.robot.module[0].weight.grad is None


def test_sensor_windows_use_their_anchor_yaw_frame():
    from tiangong_rehearsal.sonic.encoders import sensor_features

    t = 10
    root = torch.eye(4).repeat(2, t, 1, 1)
    root[:, :, 0, 3] = torch.arange(t) * 0.04
    wrists = root.unsqueeze(-3).repeat(1, 1, 2, 1, 1)
    wrists[..., 1, 3] += 0.15
    points = wrists[..., :3, 3].unsqueeze(-2).expand(-1, -1, -1, 21, -1).clone()
    raw = dict(
        head_world=root,
        wrists_world_pose=wrists,
        world_twist=torch.randn(2, t, 6),
        hand_points_world=points,
        head_angles=torch.zeros(2, t, 2),
        hand_visible=torch.ones(2, t, 2, dtype=torch.bool),
    )
    raw["hand_visible"][0, 3, 1] = False
    body, hand = sensor_features("human_ego", raw)
    assert body.shape == (2, t, 35) and hand.shape == (2, t, 128)
    turn = torch.tensor([[0.0, -1.0, 0.0, 2.0], [1.0, 0.0, 0.0, 3.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    moved = raw | {
        "head_world": turn @ root,
        "wrists_world_pose": turn @ wrists,
        "world_twist": (raw["world_twist"].view(2, t, 2, 3) @ turn[:3, :3].T).flatten(-2),
        "hand_points_world": points @ turn[:3, :3].T + turn[:3, 3],
    }
    for got, want in zip(sensor_features("human_ego", moved), (body, hand), strict=True):
        torch.testing.assert_close(got, want)
    smpl = dict(pelvis_world=root, world_twist=raw["world_twist"], joint_rotations=torch.eye(3).repeat(2, t, 24, 1, 1))
    features, optional = sensor_features("smpl", smpl)
    assert features.shape == (2, t, 159) and optional is None
    teleop = dict(
        hmd_world=root, controllers_world=wrists, head_angles=raw["head_angles"], finger_curls=torch.rand(2, t, 12)
    )
    assert [x.shape[-1] for x in sensor_features("teleop", teleop)] == [39, 14]


def test_aligned_ema_exports_for_wam_and_supermimic(s0, tmp_path, device):
    from tiangong_rehearsal.sonic.train_align import AlignmentTrainer, PairedWindows, export_tracking
    from tiangong_rehearsal.sonic.supermimic import SuperMimicPolicy
    from tiangong_rehearsal.sonic.unified_policy import build_policy
    from tiangong_rehearsal.wam.trainer.distributed import Runtime
    from tiangong_rehearsal.tracking.asset import sha
    from tiangong_rehearsal.tracking.runners.checkpoints import warm_start

    rt = Runtime(device, 0, 1)
    cfg = replace(s0.cfg, batch_size=2, modalities=("human_ego",), rollout_mixture={"robot": 0.5, "human_ego": 0.5})
    policy = build_policy(cfg)
    pairs = dict(
        robot=torch.randn(4, 10, 64), human_ego=torch.randn(4, 10, 35), motion_ok=torch.ones(4, 10, dtype=torch.bool)
    )
    run = AlignmentTrainer(policy, PairedWindows(pairs, cfg, rt), rt, 2)
    run.update()
    out = tmp_path / "final.pt"
    export_tracking(run, out)
    aligned = build_policy(replace(cfg, unified_checkpoint=str(out), unified_sha256=sha(out)))
    for k, v in run.ema.policy.state_dict().items():
        torch.testing.assert_close(aligned.state_dict()[k], v.cpu(), rtol=0, atol=0)
    weights, _, receipt = warm_start(out, sha(out))
    SuperMimicPolicy(aligned).load_state_dict(weights["policy"])
    assert receipt["iteration"] == 20_000 and weights["critic"] and weights["dynamics"]
