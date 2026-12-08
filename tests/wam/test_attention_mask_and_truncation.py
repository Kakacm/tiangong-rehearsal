from dataclasses import replace
import torch

from tiangong_rehearsal.wam.models.attention_mask import attention_mask
from tiangong_rehearsal.wam.models.wam_model import WAMModel
from tiangong_rehearsal.wam.models.dit_backbone import KVCache
from tiangong_rehearsal.wam.losses.flow_matching import training_inputs
from tiangong_rehearsal.wam.inference.predictor import WAMPredictor


def test_full_vs_truncated_vs_cached(episode, device):
    torch.manual_seed(5)
    cfg = episode.cfg
    cfg.model = replace(cfg.model,hidden_size=96,heads=4,layers=2,ffn_dim=192)
    cfg.train.bf16 = False
    model = WAMModel(cfg).to(device).eval()
    b = episode[0].to(device)
    flow = training_inputs(b,cfg)
    mask = attention_mask(torch.arange(4),torch.ones(1,4,dtype=torch.bool))[0,0]
    assert torch.equal(mask,torch.ones(4,4,dtype=torch.bool).tril())
    with torch.no_grad():
        f = model(flow.obs,flow.noisy,flow.times)
        noisy = replace(flow.noisy,fut_vis=flow.noisy.fut_vis*70)
        changed = model(flow.obs,noisy,flow.times)
        cut = replace(flow.noisy,fut_vis=None)
        cache = KVCache()
        short = model(flow.obs,cut,flow.times,cache)
        cached = model(flow.obs,cut,flow.times,cache)
    for other in (short,changed,cached):
        for a,e in ((f.velocity.kf_vis,other.velocity.kf_vis),(f.velocity.kf_mot,other.velocity.kf_mot),
                    (f.velocity.action,other.velocity.action),(f.prog_logits,other.prog_logits)):
            torch.testing.assert_close(a,e,rtol=0,atol=1e-5)
    assert len(cache.observation)==len(cache.text)==cfg.model.layers
    assert short.velocity.fut_vis is None and short.robot_motion is None


def test_action_conditioned_world_and_clean_prefix(episode, device):
    cfg = episode.cfg
    cfg.model = replace(cfg.model,hidden_size=96,heads=4,layers=2,ffn_dim=192)
    model = WAMModel(cfg).to(device)
    predictor = WAMPredictor(model,episode.video,episode.bridge,episode.stats)
    b = episode[0].to(device)
    def rng():
        return torch.Generator(device=device).manual_seed(19)
    action = b.action_trunk
    one = predictor.predict_world(b.obs,action,generator=rng())
    two = predictor.predict_world(b.obs,episode.bridge.to_s0_packet(-action).tokens,generator=rng())
    assert (one.future_video_latent-two.future_video_latent).norm()>.01
    assert (one.future_robot_motion-two.future_robot_motion).norm()>.01
    assert one.future_rgb.shape==(1,1,8,3,224,320)
    assert one.keyframe_rgb.shape==(1,1,1,3,224,320)
    mask = torch.arange(50,device=device)[None]<9
    obs = replace(b.obs,rtc_prefix=action,rtc_mask=mask)
    policy = predictor.predict_policy(obs,decode_keyframe_rgb=True,generator=rng())
    assert torch.equal(policy.action_trunk[mask],action[mask])
    assert policy.packet.tokens.shape==(1,50,104)

