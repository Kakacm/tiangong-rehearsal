from dataclasses import replace
from itertools import repeat
import pytest
import torch

from tiangong_rehearsal.sonic.train_align import train_align
from tiangong_rehearsal.tracking.models.sonic import BodySonic
from tiangong_rehearsal.wam.contracts.deploy_contract import DeployContract, ContractMismatchError
from tiangong_rehearsal.wam.configs.schema import load_wam_config
from tiangong_rehearsal.wam.tokenizers.sonic_bridge import SonicBridge


def test_real_radix_sweep(s0, device):
    bridge = s0.bridge
    lo, hi = bridge.tokenizer.bounds.T
    expected = lo + (hi-lo) * torch.arange(1024, device=device)[:, None] / 1023
    q = expected[:, None].expand(-1, 10, -1)
    body = torch.zeros(1024, 2, 32, device=device)
    smooth = bridge.from_reference(body, q, torch.zeros_like(q))
    packet = bridge.to_s0_packet(smooth)
    assert smooth.shape == (1024, 78) and packet.tokens.shape == (1024, 104)
    decoded = bridge.tokenizer.decode(packet.head_hand_fsq)[0]
    assert torch.equal(decoded, packet.head_hand_cmd_rad)
    assert (decoded - expected).abs().rad2deg().max() < .2
    assert (decoded.diff(dim=0)-(hi-lo)/1023).abs().rad2deg().max() < .2
    direct = SonicBridge(bridge.tokenizer, "direct_104d")
    assert torch.equal(direct.to_s0_packet(packet.tokens).tokens, packet.tokens)


def test_fifty_alignment_steps_and_controller_identity(s0, device):
    torch.manual_seed(33)
    b = 128
    # Paired windows span a low-dimensional continuous motion shared by all three sensors.
    latent = torch.randn(b, 8, device=device)
    def project(d):
        return (latent @ torch.randn(8, 10*d, device=device) * .08).view(b, 10, d)
    batch = {k: project(d) for k, d in (("robot",64), ("human_ego",35), ("smpl",159),
                                          ("human_ego_hand",128), ("smpl_hand",128))}
    # Use kinematically realizable robot targets from the frozen decoder.
    target_code = s0.code((latent @ torch.randn(8, 64, device=device) * .25).view(b, 2, 32))
    batch["robot"] = s0.anchor.kin(target_code.contiguous()).detach()
    batch.update(motion_ok=torch.ones(b,10,dtype=torch.bool,device=device),
                 hand_visible=torch.ones(b,2,dtype=torch.bool,device=device), hh_target=project(14)[:,0])
    cfg = replace(s0.cfg, lr=2e-5, min_lr=1e-5)
    s0.cfg = cfg
    curve = list(train_align(s0, repeat(batch), 50))
    for name in ("align","cycle","recon"):
        values = [row[name] for row in curve]
        assert values[-1] < values[0]
        assert all(y <= x for x, y in zip(values, values[1:])), (name, values)
    raw = BodySonic(quantized=True, head_hand_conditioning=True).to(device)
    raw.load_state_dict(torch.load(cfg.body_checkpoint, weights_only=True, map_location=device)["policy"])
    q = project(43)
    rot = torch.eye(3, device=device).expand(b, 10, 3, 3)
    ref = dict(q=q, qd=project(43), root_R=rot)
    ref["head_hand_tokens"] = s0.bridge.tokenizer(q[...,29:],ref["qd"][...,29:])[0]
    history = project(121)
    wire = s0.encode_reference(ref, rot[:,0])
    action = s0.step_controller_50hz(wire, history)
    assert action.shape == (b,29)
    torch.testing.assert_close(action, raw.commands(ref, rot[:,0], history)[0], rtol=0, atol=1e-6)


def test_immutable_contract_and_mismatches(s0, tmp_path):
    stats = tmp_path/"stats.json"
    stats.write_text("{}")
    c = DeployContract.from_files(s0.cfg.body_checkpoint,s0.cfg.head_hand_checkpoint,stats)
    c.write(tmp_path)
    c.verify(DeployContract.read(tmp_path/"deploy_contract.json"))
    for change in ({"drive_names": c.drive_names[::-1]}, {"dt_ns": 1}, {"head_hand_checkpoint_sha256": "a"*64}):
        with pytest.raises(ContractMismatchError):
            replace(c, **change).write(tmp_path)


def test_config_inheritance_and_rejection(tmp_path):
    cfg = load_wam_config("configs/wam/stage3_rtc.yaml", ["rtc.max_ticks=16"])
    assert cfg.rtc.train_prefix and cfg.rtc.max_ticks == 16 and cfg.train.lr == 1e-5
    with pytest.raises(ValueError):
        load_wam_config("configs/wam/base_turbo.yaml", ["model.unknown=2"])
    file = tmp_path/"a.yaml"
    file.write_text("base_config: a.yaml")
    with pytest.raises(ValueError, match="Cyclic"):
        load_wam_config(file)



def test_supermimic_mixed_lanes(s0, device):
    from tiangong_rehearsal.sonic.supermimic import SuperMimicPolicy
    policy = SuperMimicPolicy(s0)
    b = 3
    ref = dict(q=torch.randn(b,10,43,device=device), qd=torch.randn(b,10,43,device=device),
               root_R=torch.eye(3,device=device).expand(b,10,3,3))
    ref["head_hand_tokens"] = s0.bridge.tokenizer(ref["q"][...,29:], ref["qd"][...,29:])[0]
    for name, dim in (("human_ego",35),("smpl",159)):
        ref[name] = torch.randn(b,10,dim,device=device)
    actions, _, losses = policy.commands(ref,ref["root_R"][:,0],torch.randn(b,10,121,device=device),
                                          torch.arange(b,device=device),auxiliary=True,per_sample=True)
    (actions.square().mean()+sum(v.mean() for v in losses.values())).backward()
    assert all(w.grad.norm() > 0 for w in policy.gradient_inputs().values())
    assert s0.anchor.robot.module[0].weight.grad is None
