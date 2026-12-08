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
    cfg = load_sonic_config(ROOT/"configs/sonic/unified_v6_align.yaml")
    return build_policy(cfg).to(device)



@pytest.fixture
def episode(s0, tmp_path, device):
    import hashlib
    import json
    from safetensors.torch import save_file
    from tiangong_rehearsal.tracking.asset import sha
    from tiangong_rehearsal.wam.configs.schema import load_wam_config
    from tiangong_rehearsal.wam.datasets.manifest import Snapshot, Normalization
    from tiangong_rehearsal.wam.datasets.episode_dataset import WAMEpisodeDataset
    from tiangong_rehearsal.wam.tokenizers.base import build_video
    from tiangong_rehearsal.wam.reference import control_joints
    cfg = load_wam_config(ROOT/"configs/wam/smoke_tiny.yaml")
    n = 200
    clock = torch.arange(n)*cfg.grid.dt_ns
    state = torch.zeros(n,104)
    state[:,3:12] = torch.eye(3).flatten()
    phase = torch.arange(n).float()[:,None]*.03+torch.arange(43)*.05
    state[:,18:61],state[:,61:] = .1*phase.sin(),.15*phase.cos()
    bounds = [(0,60),(60,140),(140,n)]
    task = "Pick up the object and put it down."
    raw = dict(state_ns=clock,state=state,frame_ns=clock.clone(),image_ns=clock[::2].clone(),
        images=torch.randint(256,(1,n//2,3,40,60),generator=torch.Generator().manual_seed(13),dtype=torch.uint8),
        neutral=torch.zeros(43),prev_action=torch.zeros(n,29),wrists_world=torch.zeros(n,2,3),
        motion_ok=torch.ones(n,dtype=torch.bool),view_mask=torch.ones(1,dtype=torch.bool),
        instruction_emb=torch.randn(5,cfg.codec.language_dim).bfloat16(),instruction_mask=torch.ones(5,dtype=torch.bool))
    file=tmp_path/"episode.safetensors"
    save_file({k:v.contiguous() for k,v in raw.items()},str(file))
    rec=dict(episode_id="pilot",path=file.name,sha256=sha(file),task=task,modality="robot",split="train",
        instruction_sha256=hashlib.sha256(task.encode()).hexdigest(),anchors_ns=[800_000_000,1_600_000_000],
        occurrences=[dict(kind="subtask",start_frame=a,end_frame_exclusive=b,boundary_frame=b-1) for a,b in bounds])
    manifest=tmp_path/"manifest.json"
    manifest.write_text(json.dumps(dict(schema_version=1,drive_names=control_joints(),episodes=[rec])))
    stats=tmp_path/"norm.json"
    stats.write_text(json.dumps({key:dict(mean=[0.]*d,std=[1.]*d) for key,d in (("robot_motion",58),("smpl_motion",153))}))
    cfg.data.norm_stats,cfg.data.norm_stats_sha256=str(stats),sha(stats)
    cfg.data.manifest,cfg.data.manifest_sha256=str(manifest),sha(manifest)
    cfg.data.mixture={"robot":1.}
    return WAMEpisodeDataset(cfg, Snapshot(manifest,sha(manifest)), Normalization.read(stats,sha(stats)),
                             "train", build_video(cfg.codec,device), None, s0)
