"""Parameter-free space/time patch rearrangement for smoke tests, reversible on its sampling grid."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class PatchVideoCodec(nn.Module):
    def __init__(self, channels=48):
        super().__init__()
        self.cell = math.isqrt(channels//12)
        if self.cell**2 * 12 != channels or 16 % self.cell:
            raise ValueError("Debug channels must encode four RGB patches per latent")
        self.stride = 16//self.cell
        self.register_buffer("device_marker", torch.empty(0), persistent=False)

    def encode(self, rgb):
        b,v,t,c,h,w = rgb.shape
        if t%4 != 1 or c != 3 or h%16 or w%16 or rgb.dtype != torch.uint8:
            raise ValueError("Expected uint8 causal 1+4k RGB frames")
        pixels = rgb.to(self.device_marker.device).float().flatten(0,2)/127.5-1
        pixels = F.avg_pool2d(pixels,self.stride) if self.stride > 1 else pixels
        z = F.pixel_unshuffle(pixels,self.cell).unflatten(0,(b,v,t))
        z = torch.cat((z[:,:,:1].expand(-1,-1,3,-1,-1,-1),z),2)
        return z.reshape(b,v,1+t//4,-1,h//16,w//16).bfloat16()

    def decode(self, z):
        b,v,t,c,h,w = z.shape
        x = z.float().reshape(b*v*t*4,c//4,h,w)
        pixels = F.interpolate(F.pixel_shuffle(x,self.cell), scale_factor=self.stride, mode="nearest")
        return ((pixels.clamp(-1,1)+1)*127.5).round().byte().reshape(b,v,t*4,3,16*h,16*w)[:,:,3:]

