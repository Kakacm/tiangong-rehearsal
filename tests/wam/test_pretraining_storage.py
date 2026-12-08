import json

import av
import numpy as np
import torch

from tiangong_rehearsal.wam.datasets.episode_dataset import WAMEpisodeDataset, MixtureCursor
from tiangong_rehearsal.wam.datasets.lance_store import write_store
from tiangong_rehearsal.wam.datasets.manifest import open_snapshot
from tiangong_rehearsal.wam.datasets.retarget import causal_states, _body_action
from tiangong_rehearsal.wam.reference import control_joints


def test_retarget_uses_only_available_capture_and_previous_target():
    n = 18
    dt = 20_000_000
    time = np.arange(n, dtype=np.int64) * 31_000_000
    pose = np.zeros((n, 50))
    pose[:, 3] = 1
    pose[:, 7:] = np.arange(n)[:, None] / 50
    data = dict(
        qpos=pose,
        timestamp_ns=time,
        joint_names=np.array(["floating_base", *control_joints()]),
        robot_action_ok=np.ones(n, bool),
    )
    before = causal_states(data, dt)
    pose[9:, 7:] += 0.2
    after = causal_states(data, dt)
    early = before["state_ns"] < time[9]
    for key in ("state", "prev_action"):
        torch.testing.assert_close(before[key][early], after[key][early], rtol=0, atol=0)
    action = _body_action()
    q = after["state"][:, 18:47]
    reconstructed = action.neutral[:29] + after["prev_action"][1:] * action.scale[:29]
    torch.testing.assert_close(reconstructed, q[:-1].clamp(action.env.lo[:29], action.env.hi[:29]))
    changed = torch.where((before["state"] != after["state"]).any(-1))[0][0]
    torch.testing.assert_close(before["prev_action"][changed], after["prev_action"][changed])
    assert not torch.equal(before["prev_action"][changed + 1], after["prev_action"][changed + 1])
    assert not before["motion_ok"][0]


def test_versioned_compressed_windows_match_rgb_and_prior_snapshot(episode, tmp_path, monkeypatch):
    rec, _, source = episode._episode(0)
    raw = dict(source)
    rgb = raw.pop("images")[0]
    video = tmp_path / "head.mp4"
    with av.open(str(video), "w") as out:
        encoder = out.add_stream("libx264", rate=25)
        encoder.width, encoder.height = rgb.shape[-1], rgb.shape[-2]
        encoder.pix_fmt = "yuv420p"
        for x in rgb:
            frame = av.VideoFrame.from_ndarray(x.permute(1, 2, 0).contiguous().numpy(), format="rgb24")
            for packet in encoder.encode(frame):
                out.mux(packet)
        for packet in encoder.encode():
            out.mux(packet)
    with av.open(str(video)) as f:
        frames = list(f.decode(video=0))
    raw["image_pts"] = torch.tensor([[f.pts for f in frames]])
    source["images"] = torch.stack([torch.from_numpy(f.to_ndarray(format="rgb24")).permute(2, 0, 1) for f in frames])[
        None
    ]
    raw["robot_motion_ok"] = raw["motion_ok"]
    rec = {k: v for k, v in rec.items() if k not in ("path", "anchors_ns")}
    rec["source_id"] = rec["episode_id"]
    stats = episode.cfg.data.norm_stats
    target = tmp_path / "corpus"
    p1, d1 = write_store([(rec, raw, [video])], target, stats, episode.cfg.grid)
    p2, d2 = write_store([(dict(rec, episode_id="second"), raw, [video])], target, stats, episode.cfg.grid)
    assert d1 != d2 and p1.exists()
    assert json.loads(p2.read_text())["tables"]["media"] == 1
    second_video = tmp_path / "second.mp4"
    second_video.write_bytes(video.read_bytes() + bytes.fromhex("0000000866726565"))
    p3, d3 = write_store(
        [(rec, raw, [video]), (dict(rec, episode_id="other"), raw, [second_video])], target, stats, episode.cfg.grid
    )
    monkeypatch.setenv("WAM_MEDIA_CACHE", str(tmp_path / "local"))
    monkeypatch.setenv("WAM_MEDIA_CACHE_BYTES", str(second_video.stat().st_size))
    third = open_snapshot(p3, d3)
    assert third.commit["tables"]["media"] == 2
    assert [r["cameras"][0]["row"] for r in third.episodes] == [0, 1]
    assert third.tables["media"].take([1])["encoded_bytes"][0].as_py() == second_video.read_bytes()
    with third.open_media(third.episodes[0]["cameras"][0]) as first_file:
        with third.open_media(third.episodes[1]["cameras"][0]) as second_file:
            assert len(list(third.cache.glob("*.mp4"))) == 1
            assert second_file.read() == second_video.read_bytes()
        assert first_file.read() == video.read_bytes()
    snap = open_snapshot(p1, d1)
    assert snap.episodes[0]["episode_id"] != open_snapshot(p2, d2).episodes[0]["episode_id"]
    assert json.loads(p1.read_text())["tables"] == {"episodes": 1, "steps": 1, "media": 1}
    assert snap.tables["media"].take([0])["encoded_bytes"][0].as_py() == video.read_bytes()
    ds = WAMEpisodeDataset(episode.cfg, snap, episode.stats, "train", episode.video, None, episode.sonic)
    i = next(i for i in range(len(ds)) if ds.index[i][1] == episode.index[0][1])
    candidate, expected = ds[i], episode[0]
    for a, b in (
        (candidate.obs.images, expected.obs.images),
        (candidate.obs.proprio, expected.obs.proprio),
        (candidate.action_trunk, expected.action_trunk),
        (candidate.fut_vis_latent, expected.fut_vis_latent),
        (candidate.kf_vis_latent, expected.kf_vis_latent),
    ):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    sampler = MixtureCursor(ds, {"robot": 1}, 125)
    first = sampler.next()
    cursor = sampler.state_dict()
    following = sampler.next()
    sampler.load_state_dict(cursor)
    assert first < len(ds) and sampler.next() == following


def test_native_instruction_is_shared_by_latent_windows(episode, tmp_path):
    from tiangong_rehearsal.wam.datasets.cache_latents import write_cache, publish, open_cache

    episode.cfg.model.init = "cosmos_predict2_5"
    target = tmp_path / "cache"
    identity = {"dataset": episode.snapshot.sha256}
    entries = write_cache(episode, target, identity, shard_size=1)
    assert len(entries) == 2 and len({entry[3] for entry in entries.values()}) == 1
    publish(target, identity, [entries])
    cached = WAMEpisodeDataset(
        episode.cfg, episode.snapshot, episode.stats, "train", cache=open_cache(target, identity)
    )
    for i in range(len(cached)):
        torch.testing.assert_close(cached[i].obs.instruction_emb, episode[i].obs.instruction_emb)
