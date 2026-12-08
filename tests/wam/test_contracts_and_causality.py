from dataclasses import fields, replace
import os
from pathlib import Path
import pytest
import torch

from tiangong_rehearsal.wam.datasets.cache_latents import write_cache, publish, open_cache
from tiangong_rehearsal.wam.datasets.episode_dataset import flatten_batch, WAMEpisodeDataset
from tiangong_rehearsal.wam.tokenizers.video_wan import WanVideoVAE


def test_causal_data_and_strict_supervision(episode):
    before = episode[0]
    rec,ns,raw = episode._episode(0)
    future = raw["state_ns"]>ns
    raw["images"][:,raw["image_ns"]>ns] = 217
    raw["state"][future,18:61] += .13
    after = episode[0]
    for f in fields(before.obs):
        assert torch.equal(getattr(before.obs,f.name),getattr(after.obs,f.name)), f.name
    assert not torch.equal(before.action_trunk,after.action_trunk)
    assert not torch.equal(before.fut_vis_latent,after.fut_vis_latent)
    raw["state"][future,18:61] = torch.nan
    raw["state_ns"][future] = raw["state_ns"][future].flip(0)
    raw["image_ns"][raw["image_ns"]>ns] = -1
    obs = episode.observation(0)
    for f in fields(obs):
        assert torch.equal(getattr(obs,f.name),getattr(before.obs,f.name))
    with pytest.raises(ValueError):
        episode[0]
    corrupted = replace(obs,proprio_ns=obs.proprio_ns.flip(-1))
    with pytest.raises(ValueError,match="Noncausal"):
        corrupted.validate(episode.cfg)


def test_packed_cache_and_replay(episode,tmp_path):
    identity = {"dataset":episode.snapshot.sha256,"sonic":episode.sonic.cfg.body_sha256,"vae":"patch_debug",
                "norm":episode.stats.sha256}
    windows = write_cache(episode,tmp_path,identity,shard_size=2)
    publish(tmp_path,identity,[windows])
    cached = WAMEpisodeDataset(episode.cfg,episode.snapshot,episode.stats,"train",cache=open_cache(tmp_path,identity))
    for i in range(len(episode)):
        expected,got = flatten_batch(episode[i]),flatten_batch(cached[i])
        expected.pop("obs.images")
        assert expected.keys()==got.keys() and all(torch.equal(x,got[k]) for k,x in expected.items())
    with pytest.raises(FileNotFoundError):
        open_cache(tmp_path,identity | {"norm":"wrong"})


def test_wan22_real_causal_posterior(device):
    path = os.environ.get("WAM_WAN_VAE",Path.home()/"models/wam_checkpoints/DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors")
    vae = WanVideoVAE(path,device)
    torch.manual_seed(17)
    x = torch.randint(256,(1,1,13,3,224,320),device=device,dtype=torch.uint8)
    z = vae.encode(x)
    assert z.shape==(1,1,4,48,14,20)
    assert (z[:,:,:2]-vae.encode(x[:,:,:5])).abs().max()<1e-4
    assert vae.decode(z).shape==x.shape
    assert vae.decode(vae.encode(x[:,:,:1])).shape==x[:,:,:1].shape
    with pytest.raises(ValueError):
        vae.encode(x[:,:,:8])

