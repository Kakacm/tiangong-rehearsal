from dataclasses import replace
import pytest
import torch

from tiangong_rehearsal.wam.models.attention_mask import attention_mask
from tiangong_rehearsal.wam.models.wam_model import WAMModel
from tiangong_rehearsal.wam.models.dit_backbone import KVCache
from tiangong_rehearsal.wam.losses.flow_matching import training_inputs
from tiangong_rehearsal.wam.inference.predictor import WAMPredictor


def test_full_vs_truncated_vs_cached(episode, device, record_property):
    torch.manual_seed(5)
    cfg = episode.cfg
    cfg.model = replace(cfg.model, hidden_size=96, heads=4, layers=2, ffn_dim=192)
    cfg.train.bf16 = False
    model = WAMModel(cfg).to(device).eval()
    b = episode[0].to(device)
    flow = training_inputs(b, cfg)
    mask = attention_mask(torch.arange(4), torch.ones(1, 4, dtype=torch.bool))[0, 0]
    assert torch.equal(mask, torch.ones(4, 4, dtype=torch.bool).tril())
    with torch.no_grad():
        f = model(flow.obs, flow.noisy, flow.times)
        noisy = replace(flow.noisy, fut_vis=flow.noisy.fut_vis * 70)
        changed = model(flow.obs, noisy, flow.times)
        cut = replace(flow.noisy, fut_vis=None)
        cache = KVCache()
        short = model(flow.obs, cut, flow.times, cache)
        cached = model(flow.obs, cut, flow.times, cache)
    max_error = 0.0
    for other in (short, changed, cached):
        for a, e in (
            (f.velocity.kf_vis, other.velocity.kf_vis),
            (f.velocity.kf_mot, other.velocity.kf_mot),
            (f.velocity.action, other.velocity.action),
            (f.prog_logits, other.prog_logits),
        ):
            max_error = max(max_error, (a - e).abs().max().item())
            torch.testing.assert_close(a, e, rtol=0, atol=1e-5)
    record_property("max_truncation_diff", max_error)
    assert len(cache.observation) == len(cache.text) == cfg.model.layers
    assert short.velocity.fut_vis is None and short.robot_motion is None


def test_action_conditioned_world_and_clean_prefix(episode, device):
    cfg = episode.cfg
    cfg.model = replace(cfg.model, hidden_size=96, heads=4, layers=2, ffn_dim=192)
    model = WAMModel(cfg).to(device)
    predictor = WAMPredictor(model, episode.video, episode.bridge, episode.stats)
    b = episode[0].to(device)

    def rng():
        return torch.Generator(device=device).manual_seed(19)

    action = b.action_trunk
    one = predictor.predict_world(b.obs, action, generator=rng())
    two = predictor.predict_world(b.obs, -action, generator=rng())
    assert (one.future_video_latent - two.future_video_latent).norm() > 0.01
    assert (one.future_robot_motion - two.future_robot_motion).norm() > 0.01
    assert one.future_rgb.shape == (1, 1, 8, 3, 224, 320)
    assert one.keyframe_rgb.shape == (1, 1, 1, 3, 224, 320)
    mask = torch.arange(50, device=device)[None] < 9
    obs = replace(b.obs, rtc_prefix=action, rtc_mask=mask)
    policy = predictor.predict_policy(obs, decode_keyframe_rgb=True, generator=rng())
    assert torch.equal(policy.action_trunk[mask], action[mask])
    assert policy.packet.body_fsq.shape == (1, 50, 64) and policy.packet.head_hand_cmd_rad.shape == (1, 50, 14)


def test_noisy_rtc_training_supervises_only_uncommitted_ticks(episode, device):
    cfg = episode.cfg
    cfg.loss.teacher_action = 0.0
    cfg.rtc.train_prefix = True
    b = episode[0].to(device)
    flow = training_inputs(b, cfg)
    mask = flow.obs.rtc_mask
    assert cfg.rtc.min_ticks <= mask.sum() <= cfg.rtc.max_ticks
    assert torch.equal(flow.noisy.action[mask], flow.obs.rtc_prefix[mask])
    assert (flow.times.action[mask] == 0).all()
    assert not torch.equal(flow.obs.rtc_prefix[mask], b.action_trunk[mask])
    assert torch.equal(flow.action_mask, b.action_mask & ~mask)


def test_policy_replay_refreshes_observations_and_prefix(episode, device):
    cfg = episode.cfg
    cfg.model = replace(cfg.model, hidden_size=96, heads=4, layers=2, ffn_dim=192)
    model = WAMModel(cfg).to(device)
    predictor = WAMPredictor(model, episode.video, episode.bridge, episode.stats)
    batch = episode[0].to(device)

    def rng():
        return torch.Generator(device=device).manual_seed(37)

    out = predictor.predict_policy(batch.obs, generator=rng())
    changed = replace(
        batch.obs,
        proprio=batch.obs.proprio + 0.5,
        rtc_prefix=batch.action_trunk,
        rtc_mask=torch.arange(50, device=device)[None] < 6,
    )
    eager = predictor.predict_policy(changed, generator=rng())
    cfg.rtc.cuda_graph = True
    first = predictor.predict_policy(batch.obs, generator=rng())
    second = predictor.predict_policy(changed, generator=rng())
    if device.type == "cuda":
        assert predictor.denoiser._policy_graph is not None
    torch.testing.assert_close(out.action_trunk, first.action_trunk)
    torch.testing.assert_close(eager.action_trunk, second.action_trunk)
    assert torch.equal(second.action_trunk[:, :6], batch.action_trunk[:, :6])
    assert not torch.equal(first.action_trunk, second.action_trunk)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA serving kernels")
@pytest.mark.parametrize("episode", ["physical"], indirect=True)
def test_compiled_camera_prefix_and_sonic_wire(episode, device, record_property):
    torch.manual_seed(71)
    cfg = episode.cfg
    cfg.model = replace(cfg.model, hidden_size=96, heads=4, layers=2, ffn_dim=192)
    cfg.rtc.cuda_graph = cfg.rtc.compile_inference = True
    predictor = WAMPredictor(WAMModel(cfg).to(device), episode.video, episode.bridge, episode.stats)
    obs = episode[0].obs.to(device)
    raw = replace(obs, vis_latent=None)
    rgb = torch.cat((raw.images, raw.images[:, :, [3, 2, 1, 0, 1, 2, 3, 4]]), 2)
    lo, hi = predictor.bridge.bounds.T
    pose = torch.linspace(-1, 1, 1024, device=device)[:, None].expand(-1, 14)
    sweep = torch.cat((torch.zeros(1024, 64, device=device), pose), -1)
    wire = predictor.bridge.to_s0_packet(sweep)

    def rng():
        return torch.Generator(device=device).manual_seed(125)

    eager = predictor.predict_policy(raw, generator=rng())
    predictor.prepare_for_serving()
    z = predictor.video.encode(rgb)
    prefix = predictor.video.encode(raw.images)
    assert (z[:, :, :2] - prefix).abs().max().item() < 1e-4
    optimized = predictor.predict_policy(raw, generator=rng())
    delta = (optimized.action_trunk - eager.action_trunk).abs().mean().item()
    record_property("serving_mean_action_delta", delta)
    assert delta < 0.02
    compiled = predictor.bridge.to_s0_packet(sweep)
    torch.testing.assert_close(compiled.head_hand_cmd_rad, wire.head_hand_cmd_rad, atol=2e-6, rtol=0)
    assert torch.equal(compiled.wire, wire.wire)
    assert (compiled.head_hand_cmd_rad - (lo + (pose + 1) / 2 * (hi - lo))).abs().rad2deg().max() < 0.2
