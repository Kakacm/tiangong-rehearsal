"""Codec interfaces and local snapshot resolution. Training never silently substitutes a model."""

import hashlib
from pathlib import Path
from typing import Protocol

from huggingface_hub import snapshot_download
from torch import Tensor

from ...tracking.asset import sha


class VideoTokenizer(Protocol):
    def encode(self, rgb: Tensor) -> Tensor: ...
    def decode(self, latent: Tensor) -> Tensor: ...


class LanguageEncoder(Protocol):
    def encode(self, text: str) -> tuple[Tensor, Tensor]: ...


def snapshot(path):
    local = Path(path).expanduser()
    if local.exists():
        return local.resolve()
    repo, _, revision = str(path).partition("@")
    return Path(snapshot_download(repo, revision=revision or None, local_files_only=True))


def fingerprint(path):
    path = snapshot(path)
    if path.is_file():
        return sha(path)
    files = sorted(
        f
        for f in path.rglob("*")
        if f.is_file()
        and not any(part.startswith(".") for part in f.relative_to(path).parts)
        and f.suffix in (".safetensors", ".json", ".bin", ".txt", ".model")
    )
    if not files:
        raise ValueError(f"No model artifacts in {path}")
    h = hashlib.sha256()
    for f in files:
        h.update(str(f.relative_to(path)).encode() + b"\0" + bytes.fromhex(sha(f)))
    return h.hexdigest()


def build_video(cfg, device):
    if cfg.video in ("wan", "wan21"):
        from .video_wan import WanVideoVAE

        return WanVideoVAE(cfg.vae_path, device, channels=cfg.latent_channels)
    if cfg.video == "patch_debug":
        from .video_patch_debug import PatchVideoCodec

        return PatchVideoCodec(cfg.latent_channels).to(device)
    raise ValueError(f"Unknown video codec {cfg.video}")
