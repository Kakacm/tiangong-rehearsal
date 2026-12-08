"""Reversible CPU smoke codec. Four RGB 16x16 patches occupy 3072 channels at each latent cell."""

import torch
from torch import nn
from torch.nn import functional as F


class PatchVideoCodec(nn.Module):
    def __init__(self, channels=3072):
        super().__init__()
        if channels != 4 * 3 * 16 * 16:
            raise ValueError("A lossless debug latent requires 3072 channels")
        self.register_buffer("device_marker", torch.empty(0), persistent=False)

    def encode(self, rgb):
        b, v, t, c, h, w = rgb.shape
        if t % 4 != 1 or c != 3 or h % 16 or w % 16 or rgb.dtype != torch.uint8:
            raise ValueError("Expected uint8 causal 1+4k RGB frames")
        # Dyadic scale represents every uint8 input exactly in bfloat16.
        pixels = (rgb.to(self.device_marker.device).flatten(0, 2).float() - 128) / 128
        z = F.pixel_unshuffle(pixels, 16).unflatten(0, (b, v, t))
        z = torch.cat((z[:, :, :1].expand(-1, -1, 3, -1, -1, -1), z), 2)
        return z.reshape(b, v, 1 + t // 4, 3072, h // 16, w // 16).bfloat16()

    def decode(self, z):
        b, v, t, c, h, w = z.shape
        if c != 3072 or not torch.isfinite(z).all():
            raise ValueError("Invalid lossless debug latent")
        pixels = F.pixel_shuffle(z.float().reshape(b * v * t * 4, c // 4, h, w), 16)
        return (pixels * 128 + 128).round().clamp(0, 255).byte().reshape(b, v, t * 4, 3, 16 * h, 16 * w)[:, :, 3:]
