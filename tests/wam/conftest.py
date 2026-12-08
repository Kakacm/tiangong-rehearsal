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

