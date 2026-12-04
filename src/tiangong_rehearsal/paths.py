"""Filesystem layout. Code and configs live in git; robot assets (``ASSETS``) and datasets (``DATA``) do not."""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ASSETS = Path(os.environ.get("TIANGONG_ASSETS", REPO / "assets")).expanduser()
CONFIGS = REPO / "configs"
DATA = Path(os.environ.get("TIANGONG_DATA", REPO / "data")).expanduser()

TIANGONG_REVO2 = ASSETS / "robots/tiangong3_revo2_pro_silver"
TIANGONG_NECK_URDF = ASSETS / "robots/tiangong3/urdf/tiangong3.urdf"
DEX_BODY = ASSETS / "robots/dex"
HEAD_CAMERA = ASSETS / "cameras/head_factory.json"

DEX_RETARGET = Path(os.environ.get("DEX_RETARGET_ROOT", "~/Desktop/DEX_RETARGET/whole_body_ik")).expanduser()
