"""Wan transformer weights with block-causal SDPA and explicit per-layer observation/text caches."""

from dataclasses import dataclass, field
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from diffusers.models.transformers.transformer_wan import (
    WanTransformer3DModel,
    _get_qkv_projections,
    WanTransformerBlock,
    WanTimeTextImageEmbedding,
)

from ..tokenizers.base import snapshot
from .attention_mask import attention_mask, rotate, rotary_angles
from .heads import patchify, unpatch


@dataclass
class KVCache:
    text: list = field(default_factory=list)
    observation: list = field(default_factory=list)
    active_sigma: torch.Tensor | None = None


class StreamBlock(WanTransformerBlock):
    @staticmethod
    def _split(x, heads):
        return x.unflatten(-1, (heads, -1)).transpose(1, 2)

    @staticmethod
    def _normalized(projection, norm, x):
        projected = projection(x)
        return norm(projected.float()).to(projected.dtype)

    def forward(self, x, modulation, text, mask, text_mask, angles, obs_kv=None, text_kv=None):
        shift, scale, gate, fshift, fscale, fgate = (self.scale_shift_table + modulation).unbind(-2)
        h = (self.norm1(x.float()) * (1 + scale) + shift).to(x.dtype)
        a = self.attn1
        q, k, v = _get_qkv_projections(a, h, None)
        q = rotate(self._split(a.norm_q(q.float()).to(q.dtype), a.heads), angles)
        k = rotate(self._split(a.norm_k(k.float()).to(k.dtype), a.heads), angles)
        v = self._split(v, a.heads)
        if obs_kv is not None:
            k = torch.cat((obs_kv[0], k), -2)
            v = torch.cat((obs_kv[1], v), -2)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = (x.float() + a.to_out[0](attended.transpose(1, 2).flatten(-2)) * gate).to(x.dtype)
        a = self.attn2
        q = self._split(self._normalized(a.to_q, a.norm_q, self.norm2(x.float()).to(x.dtype)), a.heads)
        if text_kv is None:
            text_kv = self._split(self._normalized(a.to_k, a.norm_k, text), a.heads), self._split(a.to_v(text), a.heads)
        cross = F.scaled_dot_product_attention(q, *text_kv, attn_mask=text_mask[:, None, None, :])
        x = x + a.to_out[0](cross.transpose(1, 2).flatten(-2))
        h = (self.norm3(x.float()) * (1 + fscale) + fshift).to(x.dtype)
        return (x.float() + self.ffn(h) * fgate).to(x.dtype), (k, v), text_kv


class MultiStreamDiT(nn.Module):
    def encode_pixels(self, z, p, observed):
        return self.pixel_in(patchify(z, p))

    def decode_pixels(self, x, shape, p):
        return unpatch(self.pixel_out(x), shape, p)

    def __init__(self, cfg, load_pretrained=True):
        super().__init__()
        m, c = cfg.model, cfg.codec
        d = m.hidden_size
        self.head_dim = d // m.heads
        self.checkpointing = m.activation_checkpointing
        self.blocks = nn.ModuleList()
        self.condition = WanTimeTextImageEmbedding(d, m.time_dim, 6 * d, c.language_dim)
        self.text_adapter = nn.Identity()
        self.pixel_in = nn.Linear(c.latent_channels * c.patch**2, d)
        self.pixel_out = nn.Linear(d, c.latent_channels * c.patch**2)
        self.output_modulation = nn.Parameter(torch.zeros(1, 2, d))
        if m.init == "pretrained_1_3b" and load_pretrained:
            path = snapshot(m.pretrained_path)
            source = WanTransformer3DModel.from_pretrained(
                path / "transformer" if (path / "transformer").is_dir() else path, local_files_only=True
            )
            s = source.config
            if (s.num_layers, s.num_attention_heads, s.attention_head_dim, s.ffn_dim, s.freq_dim) != (
                m.layers,
                m.heads,
                self.head_dim,
                m.ffn_dim,
                m.time_dim,
            ):
                raise ValueError("Backbone dimensions differ from the pretrained Wan transformer")
            self.condition = source.condition_embedder
            self.text_adapter = nn.Linear(c.language_dim, s.text_dim) if c.language_dim != s.text_dim else nn.Identity()
            with torch.no_grad():
                self.output_modulation.copy_(source.scale_shift_table)
                repeat = c.latent_channels // s.in_channels
                if (
                    not repeat
                    or repeat * s.in_channels != c.latent_channels
                    or tuple(s.patch_size) != (1, c.patch, c.patch)
                ):
                    raise ValueError("Incompatible pretrained patch projection")
                self.pixel_in.weight.copy_(source.patch_embedding.weight.flatten(1).repeat(1, repeat) / repeat)
                self.pixel_in.bias.copy_(source.patch_embedding.bias)
                w = source.proj_out.weight.view(c.patch**2, s.out_channels, d).transpose(0, 1).reshape(-1, d)
                b = source.proj_out.bias.view(c.patch**2, s.out_channels).T.reshape(-1)
                self.pixel_out.weight.copy_(w.repeat(repeat, 1))
                self.pixel_out.bias.copy_(b.repeat(repeat))
        elif m.init == "pretrained_1_3b":
            self.condition = WanTimeTextImageEmbedding(d, m.time_dim, 6 * d, m.pretrained_text_dim)
            self.text_adapter = (
                nn.Linear(c.language_dim, m.pretrained_text_dim)
                if c.language_dim != m.pretrained_text_dim
                else nn.Identity()
            )
        elif m.init != "tiny_150m":
            raise ValueError(f"Unknown DiT initialization {m.init}")
        for i in range(m.layers):
            if m.init == "pretrained_1_3b" and load_pretrained:
                with torch.device("meta"):
                    block = StreamBlock(d, m.ffn_dim, m.heads, cross_attn_norm=True)
                block.load_state_dict(source.blocks[i].state_dict(), assign=True, strict=True)
            else:
                block = StreamBlock(d, m.ffn_dim, m.heads, cross_attn_norm=True)
            self.blocks.append(block)

    def forward(self, x, sigma, positions, groups, valid, text, text_mask, obs_len, cache=None):
        skip = obs_len if cache is not None and cache.observation else 0
        angles = rotary_angles(positions, self.head_dim)
        mask = attention_mask(groups, valid, skip)
        if cache is not None and cache.active_sigma is not None:
            # Inference has exactly two clocks: clean/committed tokens and the Euler level.
            levels = torch.stack((sigma.new_zeros(()), cache.active_sigma))
            indices = (sigma != 0).long()
        else:
            levels, indices = torch.unique(sigma, return_inverse=True)
        time = self.condition.timesteps_proj(levels * 1000)
        embedded = self.condition.time_embedder(time.to(x.dtype))
        modulation = self.condition.time_proj(self.condition.act_fn(embedded)).unflatten(-1, (6, -1))[indices]
        temb = embedded[indices]
        cached_text = cache is not None and bool(cache.text)
        if not cached_text:
            text = self.condition.text_embedder(self.text_adapter(text.to(x.dtype)))
        for i, block in enumerate(self.blocks):
            args = (x, modulation, text, mask, text_mask, angles)
            if self.checkpointing and self.training and cache is None:
                x = checkpoint(block, *args, use_reentrant=False)[0]
            else:
                x, kv, tkv = block(
                    *args, cache.observation[i] if skip else None, cache.text[i] if cached_text else None
                )
                if cache is not None:
                    if not skip:
                        cache.observation.append(tuple(t[:, :, :obs_len].contiguous() for t in kv))
                    if not cached_text:
                        cache.text.append(tkv)
        shift, scale = (self.output_modulation + temb.unsqueeze(-2)).unbind(-2)
        return (F.layer_norm(x.float(), (x.shape[-1],)) * (1 + scale) + shift).to(x.dtype)
