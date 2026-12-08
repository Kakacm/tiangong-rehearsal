"""Frozen Wan causal posterior mode using the statistics of the selected VAE."""

import json
from pathlib import Path
import re

import torch
from torch import nn
from safetensors.torch import load_file

from .base import snapshot


def _original_weights(path):
    from diffusers import AutoencoderKLWan
    from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers

    config = json.loads(Path(__file__).with_name("wan22_vae.json").read_text())
    if config.pop("clip_output") is not False:
        raise ValueError("Expected the unclipped Wan posterior and decoder")
    with torch.device("meta"):
        model = AutoencoderKLWan.from_config(config)
    raw = load_file(str(path))
    common, blocks = {}, {}
    for key, value in raw.items():
        match = re.fullmatch(r"(encoder|decoder)\.(down|up)samples\.(\d+)\.\2samples\.(\d+)\.(.+)", key)
        if not match:
            common[key] = value
            continue
        module, direction, block, index, tail = match.groups()
        prefix = f"{module}.{direction}_blocks.{block}."
        if tail.startswith(("resample.", "time_conv.")):
            name = prefix + f"{direction}sampler." + tail
        else:
            parts = tail.split(".")
            if parts[0] == "residual":
                layer = {"0": "norm1", "2": "conv1", "3": "norm2", "6": "conv2"}[parts[1]]
                tail = layer + "." + parts[2]
            else:
                tail = tail.replace("shortcut.", "conv_shortcut.")
            name = prefix + f"resnets.{index}." + tail
        blocks[name] = value
    model.load_state_dict(convert_wan_vae_to_diffusers(common) | blocks, assign=True, strict=True)
    return model


class WanVideoVAE(nn.Module):
    def __init__(self, path, device="cpu", *, channels=48):
        super().__init__()
        from diffusers import AutoencoderKLWan

        path = snapshot(path)
        if path.is_file():
            model = _original_weights(path)
        else:
            folder = path / "vae" if (path / "vae").is_dir() else path
            model = AutoencoderKLWan.from_pretrained(folder, local_files_only=True)
        c = model.config
        self.stride = {16: 8, 48: 16}[channels]
        if (c.z_dim, c.scale_factor_temporal, c.scale_factor_spatial) != (channels, 4, self.stride):
            raise ValueError("Wan checkpoint and configured latent geometry differ")
        dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
        self.model = model.eval().requires_grad_(False).to(device=device, dtype=dtype)
        for key in ("latents_mean", "latents_std"):
            self.register_buffer(key, torch.tensor(getattr(c, key), device=device).view(1, channels, 1, 1, 1))

    def prepare_for_serving(self):
        torch.nn.utils.convert_conv3d_weight_memory_format(self.model.encoder, torch.channels_last_3d)
        torch.nn.utils.convert_conv2d_weight_memory_format(self.model.encoder, torch.channels_last)
        self.model.encoder.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        self._graph = None
        self._compiled = True

    @torch.no_grad()
    def encode(self, rgb):
        if not getattr(self, "_compiled", False):
            return self._encode(rgb)
        if rgb.shape[2] != 5:
            with torch.backends.cudnn.flags(enabled=True, benchmark=True, benchmark_limit=12):
                return self._encode(rgb)
        rgb = rgb.to(self.latents_mean.device)
        if self._graph is None or self._graph[0].shape != rgb.shape:
            static = rgb.clone()
            graph = torch.cuda.CUDAGraph()
            with torch.backends.cudnn.flags(enabled=True, benchmark=True, benchmark_limit=12):
                self._encode(static)
                with torch.cuda.device(static.device), torch.cuda.graph(graph):
                    encoded = self._encode(static)
            self._graph = static, graph, encoded
        static, graph, encoded = self._graph
        if rgb.dtype != torch.uint8:
            raise ValueError("Wan expects uint8 camera frames")
        static.copy_(rgb)
        graph.replay()
        return encoded.clone()

    def _encode(self, rgb):
        b, v, t, c, h, w = rgb.shape
        if rgb.dtype != torch.uint8 or t % 4 != 1 or c != 3 or h % self.stride or w % self.stride:
            raise ValueError("Wan expects uint8 RGB frames on its causal and spatial lattice")
        x = rgb.flatten(0, 1).transpose(1, 2).to(self.latents_mean.device)
        x = (x.float() / 127.5 - 1).to(self.model.dtype)
        latent = self.model.encode(x).latent_dist.mode().float()
        z = (latent - self.latents_mean) / self.latents_std
        return z.transpose(1, 2).unflatten(0, (b, v)).to(torch.bfloat16).contiguous()

    @torch.no_grad()
    def decode(self, latent):
        b, v, t, c, _, _ = latent.shape
        if c != self.latents_mean.shape[1] or t < 1 or not torch.isfinite(latent).all():
            raise ValueError("Invalid Wan video latent")
        z = latent.flatten(0, 1).transpose(1, 2).to(self.latents_std)
        x = self.model.decode((z * self.latents_std + self.latents_mean).to(self.model.dtype)).sample
        return ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte().transpose(1, 2).unflatten(0, (b, v)).contiguous()
