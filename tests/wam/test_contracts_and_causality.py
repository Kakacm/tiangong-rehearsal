from dataclasses import asdict, fields, replace
import os
from pathlib import Path
import pytest
import torch

from tiangong_rehearsal.wam.configs.schema import load_wam_config
from tiangong_rehearsal.wam.datasets.cache_latents import cache_identity, write_cache, publish, open_cache
from tiangong_rehearsal.wam.datasets.episode_dataset import collate_windows, flatten_batch, WAMEpisodeDataset
from tiangong_rehearsal.wam.tokenizers.video_wan import WanVideoVAE


def test_history_and_future_capture_times(episode):
    rec, _, raw = episode._episode(0)
    # The camera captures every 40 ms, with the control anchor between exposures.
    source_rows = torch.arange(len(raw["image_ns"]), dtype=torch.uint8)
    raw["images"][:] = source_rows[None, :, None, None, None]
    episode.index.append((rec, 820_000_000))
    batch = episode[-1]
    obs = batch.obs
    assert obs.image_ns.tolist() == [[0, 200_000_000, 400_000_000, 600_000_000, 800_000_000]]
    assert obs.images[0, 0, :, 0, 0, 0].tolist() == [0, 5, 10, 15, 20]
    assert obs.proprio_ns[0, -1].item() == 820_000_000
    decoded = episode.video.decode(torch.cat((obs.vis_latent, batch.fut_vis_latent), dim=2))
    assert decoded[0, 0, 5:, 0, 0, 0].tolist() == [23, 26, 29, 33, 36, 39, 42, 45]
    assert batch.action_trunk.shape[1] == 50


def test_mixed_camera_slots(episode):
    single = episode[0]
    _, _, raw = episode._episode(1)
    raw["images"] = torch.cat([raw["images"] + index for index in range(4)])
    raw["view_mask"] = torch.tensor([True, False, True, True])
    multi = episode[1]
    batch = collate_windows([single, multi])
    batch.validate(episode.cfg)
    expected_mask = torch.tensor([[True, False, False, False], [True, False, True, True]])
    assert torch.equal(batch.obs.view_mask, expected_mask)
    assert torch.equal(batch.has_kf_vis, expected_mask) and torch.equal(batch.has_fut_vis, expected_mask)
    for key in ("obs.images", "obs.vis_latent", "kf_vis_latent", "fut_vis_latent"):
        data = flatten_batch(batch)[key]
        assert data[0, 1:].count_nonzero() == 0 and torch.equal(data[1:], flatten_batch(multi)[key])
    with pytest.raises(ValueError, match="camera slots"):
        replace(batch.obs, view_mask=torch.ones(2, 5, dtype=torch.bool)).validate(episode.cfg)


def test_causal_data_and_strict_supervision(episode):
    before = episode[0]
    rec, ns, raw = episode._episode(0)
    future = raw["state_ns"] > ns
    raw["images"][:, raw["image_ns"] > ns] = 217
    raw["state"][future, 18:61] += 0.13
    after = episode[0]
    for f in fields(before.obs):
        assert torch.equal(getattr(before.obs, f.name), getattr(after.obs, f.name)), f.name
    assert not torch.equal(before.action_trunk, after.action_trunk)
    assert not torch.equal(before.fut_vis_latent, after.fut_vis_latent)
    raw["state"][future, 18:61] = torch.nan
    raw["state_ns"][future] = raw["state_ns"][future].flip(0)
    raw["image_ns"][raw["image_ns"] > ns] = -1
    obs = episode.observation(0)
    for f in fields(obs):
        assert torch.equal(getattr(obs, f.name), getattr(before.obs, f.name))
    with pytest.raises(ValueError):
        episode[0]
    corrupted = replace(obs, proprio_ns=obs.proprio_ns.flip(-1))
    with pytest.raises(ValueError, match="Noncausal"):
        corrupted.validate(episode.cfg)


def test_packed_cache_and_replay(episode, tmp_path):
    identity = {
        "dataset": episode.snapshot.sha256,
        "sonic": episode.sonic.cfg.body_sha256,
        "vae": "patch_debug",
        "norm": episode.stats.sha256,
    }
    windows = write_cache(episode, tmp_path, identity, shard_size=2)
    publish(tmp_path, identity, [windows])
    cached = WAMEpisodeDataset(
        episode.cfg, episode.snapshot, episode.stats, "train", cache=open_cache(tmp_path, identity)
    )
    for i in range(len(episode)):
        expected, got = flatten_batch(episode[i]), flatten_batch(cached[i])
        expected.pop("obs.images")
        assert expected.keys() == got.keys() and all(torch.equal(x, got[k]) for k, x in expected.items())
    with pytest.raises(FileNotFoundError):
        open_cache(tmp_path, identity | {"norm": "wrong"})


def test_visual_grid_cache_compatibility(episode, tmp_path):
    cfg = episode.cfg
    cfg.codec.language_path = cfg.data.norm_stats  # local artifact for fingerprinting
    old = tmp_path / "uniform.yaml"
    mixed = cache_identity(cfg, episode.sonic.cfg)
    for step in (125, 200):
        old.write_text(f"grid: {{dt_vis_ms: {step}}}")
        legacy = load_wam_config(old)
        assert legacy.model.max_views == 3 and cfg.model.max_views == 4
        uniform = legacy.grid
        assert uniform.dt_vis_ms == uniform.dt_future_vis_ms == step
        identity = cache_identity(replace(cfg, grid=uniform), episode.sonic.cfg)
        legacy_grid = asdict(uniform)
        del legacy_grid["dt_future_vis_ms"]
        assert identity["grid"] == legacy_grid and identity != mixed


def test_wan22_real_causal_posterior(device, record_property):
    path = os.environ.get(
        "WAM_WAN_VAE",
        Path.home() / "models/wam_checkpoints/DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors",
    )
    vae = WanVideoVAE(path, device)
    torch.manual_seed(17)
    x = torch.randint(256, (1, 1, 13, 3, 224, 320), device=device, dtype=torch.uint8)
    z = vae.encode(x)
    assert z.shape == (1, 1, 4, 48, 14, 20)
    error = (z[:, :, :2] - vae.encode(x[:, :, :5])).abs().max().item()
    record_property("wan_prefix_max_abs_diff", error)
    assert error < 1e-4
    assert vae.decode(z).shape == x.shape
    assert vae.decode(vae.encode(x[:, :, :1])).shape == x[:, :, :1].shape
    with pytest.raises(ValueError):
        vae.encode(x[:, :, :8])


def test_debug_codec_exact_uint8_roundtrip():
    from tiangong_rehearsal.wam.tokenizers.video_patch_debug import PatchVideoCodec

    codec = PatchVideoCodec()
    rgb = torch.randint(256, (2, 2, 13, 3, 32, 64), dtype=torch.uint8)
    latent = codec.encode(rgb)
    assert torch.equal(latent[:, :, :2], codec.encode(rgb[:, :, :5]))
    assert torch.equal(rgb, codec.decode(latent))


def test_manifest_builds_qc_index(episode, tmp_path):
    import json
    from tiangong_rehearsal.wam.datasets.manifest import Snapshot, build_manifest

    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"episodes": episode.snapshot.episodes}))
    path = tmp_path / "qc.json"
    digest = build_manifest(catalog, path, episode.cfg.grid, stride_ticks=4)
    (record,) = Snapshot(path, digest).episodes
    assert min(record["anchors_ns"]) == 820_000_000  # first indexed tick with a full 0.8 s history
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="SHA-256"):
        Snapshot(path, digest)


def test_keyframe_pose_units_order_and_rotation(episode):
    from tiangong_rehearsal.wam.losses.motion_fk import rotation6d
    from tiangong_rehearsal.wam.inference.predictor import WAMPredictor
    from types import SimpleNamespace

    rec, ns, raw = episode._episode(0)
    anchor = torch.searchsorted(raw["state_ns"], ns)
    end = rec["occurrences"][0]["end_frame_exclusive"] - 1
    raw["state"][:, :3] = torch.arange(len(raw["state"]))[:, None] * torch.tensor([0.01, -0.02, 0.03])
    episode.stats.mean["robot_motion"].fill_(2)
    episode.stats.std["robot_motion"].fill_(3)
    batch = episode[0]
    d = episode.cfg.codec.action_dim
    pose = batch.kf_mot_target[0, d:]
    torch.testing.assert_close(pose[:43], raw["state"][end, 18:61])
    torch.testing.assert_close(pose[43:49], torch.tensor([1.0, 0, 0, 0, 1, 0]))
    torch.testing.assert_close(pose[49:52], raw["state"][end, :3] - raw["state"][anchor, :3])
    torch.testing.assert_close(pose[52:], -raw["state"][anchor, :3].repeat(2))
    torch.testing.assert_close(batch.robot_motion[0, 0, :43], (raw["state"][anchor, 18:61] - 2) / 3)
    result = WAMPredictor._keyframe(SimpleNamespace(bridge=episode.bridge), SimpleNamespace(kf_mot=batch.kf_mot_target))
    torch.testing.assert_close(result, batch.kf_mot_target)
    torch.testing.assert_close(rotation6d(torch.zeros(6)).det(), torch.tensor(1.0))
