from pathlib import Path
import pytest
import torch

from tiangong_rehearsal.sonic.config import load_sonic_config
from tiangong_rehearsal.sonic.unified_policy import build_policy

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def s0(device):
    torch.manual_seed(180)
    cfg = load_sonic_config(ROOT / "configs/sonic/unified_v6_align.yaml")
    return build_policy(cfg).to(device)


@pytest.fixture
def episode(s0, tmp_path, device, request):
    import hashlib
    import json
    from safetensors.torch import save_file
    from tiangong_rehearsal.tracking.asset import sha
    from tiangong_rehearsal.wam.configs.schema import load_wam_config
    from tiangong_rehearsal.wam.datasets.manifest import Snapshot, Normalization
    from tiangong_rehearsal.wam.datasets.episode_dataset import WAMEpisodeDataset
    from tiangong_rehearsal.wam.tokenizers.base import build_video
    from tiangong_rehearsal.wam.reference import control_joints

    cfg = load_wam_config(ROOT / "configs/wam/smoke_tiny.yaml")
    n = 200
    clock = torch.arange(n) * cfg.grid.dt_ns
    state = torch.zeros(n, 104)
    state[:, 3:12] = torch.eye(3).flatten()
    phase = torch.arange(n).float()[:, None] * 0.03 + torch.arange(43) * 0.05
    state[:, 18:61], state[:, 61:] = 0.1 * phase.sin(), 0.15 * phase.cos()
    bounds = [(0, 60), (60, 140), (140, n)]
    task = "Pick up the object and put it down."
    raw = dict(
        state_ns=clock,
        state=state,
        frame_ns=clock.clone(),
        image_ns=clock[::2].clone(),
        images=torch.randint(
            256, (1, n // 2, 3, 40, 60), generator=torch.Generator().manual_seed(13), dtype=torch.uint8
        ),
        neutral=torch.zeros(43),
        prev_action=torch.zeros(n, 29),
        wrists_world=torch.zeros(n, 2, 3),
        motion_ok=torch.ones(n, dtype=torch.bool),
        view_mask=torch.ones(1, dtype=torch.bool),
        instruction_emb=torch.randn(5, cfg.codec.language_dim).bfloat16(),
        instruction_mask=torch.ones(5, dtype=torch.bool),
    )
    if getattr(request, "param", None) == "physical":
        task, measured = physical_pilot(s0, cfg, device, tmp_path)
        raw.update(measured)
        import os

        cfg.codec.vae_path = os.environ.get(
            "WAM_WAN_VAE",
            str(
                Path.home()
                / "models/wam_checkpoints/DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors"
            ),
        )
    else:
        cfg.codec.video, cfg.codec.latent_channels = "patch_debug", 3072
    file = tmp_path / "episode.safetensors"
    save_file({k: v.contiguous() for k, v in raw.items()}, str(file))
    rec = dict(
        episode_id="pilot",
        path=file.name,
        sha256=sha(file),
        task=task,
        modality="robot",
        split="train",
        instruction_sha256=hashlib.sha256(task.encode()).hexdigest(),
        anchors_ns=[800_000_000, 1_600_000_000],
        occurrences=[
            dict(kind="subtask", start_frame=a, end_frame_exclusive=b, boundary_frame=b - 1) for a, b in bounds
        ],
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(schema_version=1, drive_names=control_joints(), episodes=[rec])))
    stats = tmp_path / "norm.json"
    stats.write_text(
        json.dumps(
            {key: dict(mean=[0.0] * d, std=[1.0] * d) for key, d in (("robot_motion", 58), ("smpl_motion", 153))}
        )
    )
    cfg.data.norm_stats, cfg.data.norm_stats_sha256 = str(stats), sha(stats)
    cfg.data.manifest, cfg.data.manifest_sha256 = str(manifest), sha(manifest)
    cfg.data.mixture = {"robot": 1.0}
    return WAMEpisodeDataset(
        cfg,
        Snapshot(manifest, sha(manifest)),
        Normalization.read(stats, sha(stats)),
        "train",
        build_video(cfg.codec, device),
        None,
        s0,
    )


def physical_pilot(s0, cfg, device, tmp_path):
    """Capture actual RGB, joint state and the previously issued servo command for two pilot windows."""
    import json
    import os
    from types import SimpleNamespace
    import mujoco as mj
    import numpy as np
    from tiangong_rehearsal.tracking.asset import ASSET, sha
    from tiangong_rehearsal.tracking.mdp.actions import BodyAction
    from tiangong_rehearsal.wam.tokenizers.language_vlm import CosmosLanguageEncoder

    model = mj.MjModel.from_xml_path(str(ASSET / "robot.xml"))
    md = mj.MjData(model)
    meta = json.loads((ASSET / "asset.json").read_text())
    drives = meta["drives"]
    qi = [model.joint(n).qposadr[0] for n in drives]
    vi = [model.joint(n).dofadr[0] for n in drives]
    profile = BodyAction(
        SimpleNamespace(
            device="cpu",
            drives=drives,
            meta=meta,
            lo=torch.tensor(model.actuator_ctrlrange[:, 0], dtype=torch.float),
            hi=torch.tensor(model.actuator_ctrlrange[:, 1], dtype=torch.float),
        )
    )
    window = Path(s0.cfg.body_checkpoint).parent / "visual_020000/rollouts.npz"
    with np.load(window) as z:
        assert json.loads(z["metadata"].item())["checkpoint_sha256"] == sha(window.parents[1] / "checkpoint-020000.pt")
        md.qpos[:] = z["qpos"][0, 1, 0]
    mj.mj_forward(model, md)
    pose = md.qpos[qi].copy()
    cam = mj.MjvCamera()
    cam.lookat[:] = [0, 0, 1.0]
    cam.distance, cam.azimuth, cam.elevation = 3.0, 145.0, -10.0
    pelvis = model.body("pelvis").id
    wrists = [model.body(f"wrist_roll_{side}_link").id for side in ("l", "r")]
    rows, images, prev, wr = [], [], [], []
    previous = torch.zeros(29)
    with mj.Renderer(model, 224, 320) as renderer:
        for i in range(200):
            vel = np.empty(6)
            mj.mj_objectVelocity(model, md, mj.mjtObj.mjOBJ_BODY, pelvis, vel, 0)
            rows.append(np.r_[md.qpos[:3], md.xmat[pelvis], vel[3:], vel[:3], md.qpos[qi], md.qvel[vi]])
            wr.append(md.xpos[wrists].copy())
            prev.append(previous)
            if i % 2 == 0:
                renderer.update_scene(md, camera=cam)
                images.append(renderer.render().copy())
            target = pose.copy()
            target[drives.index("wrist_roll_r_joint")] += 0.15 * np.sin(i * 0.04)
            md.ctrl[:] = np.clip(target, *model.actuator_ctrlrange.T)
            previous = (torch.from_numpy(md.ctrl[:29].copy()).float() - profile.neutral[:29]) / profile.scale[:29]
            mj.mj_step(model, md, nstep=4)
    task = "Hold the pose and move the right wrist."
    path = os.environ.get("WAM_LANGUAGE_MODEL", str(Path.home() / "models/Cosmos-Reason2-2B"))
    language = CosmosLanguageEncoder(path, tmp_path / "language", device)
    emb, mask = language.encode(task)
    cfg.codec.language_dim = emb.shape[-1]
    return task, dict(
        state=torch.tensor(np.stack(rows), dtype=torch.float32),
        images=torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)[None].contiguous(),
        prev_action=torch.stack(prev),
        neutral=profile.neutral,
        wrists_world=torch.tensor(np.stack(wr), dtype=torch.float32),
        instruction_emb=emb[0].cpu(),
        instruction_mask=mask[0].cpu(),
    )
