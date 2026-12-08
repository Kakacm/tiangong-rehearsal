"""Cosmos-Predict2.5 base weights with Tiangong stream masks and observation/text KV reuse."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from diffusers import CosmosTransformer3DModel
from diffusers.models.embeddings import apply_rotary_emb

from ..tokenizers.base import snapshot
from .attention_mask import attention_mask
from .heads import patchify, unpatch


# NVIDIA's BF16 EMA of the base/pre-trained model on the pinned main revision.
BASE_EMA = "base/pre-trained/308eb96c-c4c0-4a06-9cc1-103a43beff28/model_ema_bf16.pt"


def cosmos_config(cfg):
    m, c = cfg.model, cfg.codec
    return dict(
        in_channels=c.latent_channels + 1,
        out_channels=c.latent_channels,
        num_attention_heads=m.heads,
        attention_head_dim=m.hidden_size // m.heads,
        num_layers=m.layers,
        mlp_ratio=m.ffn_dim / m.hidden_size,
        patch_size=(1, c.patch, c.patch),
        adaln_lora_dim=256,
        rope_scale=(1.0, 3.0, 3.0),
        extra_pos_embed_type=None,
        concat_padding_mask=True,
        use_crossattn_projection=True,
        crossattn_proj_in_channels=c.language_dim,
        text_embed_dim=m.pretrained_text_dim,
        encoder_hidden_states_channels=m.pretrained_text_dim,
    )


def load_cosmos(cfg, pretrained):
    args = cosmos_config(cfg)
    if not pretrained:
        return CosmosTransformer3DModel(**args)
    path = snapshot(cfg.model.pretrained_path)
    if (path / BASE_EMA).is_file():
        path = path / BASE_EMA
    if path.is_file():
        from diffusers.loaders.single_file_utils import convert_cosmos_transformer_checkpoint_to_diffusers

        with torch.device("meta"):
            model = CosmosTransformer3DModel(**args)
        weights = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        model.load_state_dict(convert_cosmos_transformer_checkpoint_to_diffusers(weights), strict=True, assign=True)
        return model.float()
    folder = path / "transformer" if (path / "transformer").is_dir() else path
    model, info = CosmosTransformer3DModel.from_pretrained(folder, local_files_only=True, output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Incomplete native Cosmos transformer checkpoint")
    for name, value in args.items():
        actual = getattr(model.config, name)
        if (tuple(actual) if isinstance(actual, list) else actual) != value:
            raise ValueError(f"Cosmos checkpoint differs at {name}: {actual} versus {value}")
    return model


def _rotary(positions, rope):
    phases = []
    for axis, width, scale in (
        (0, rope.dim_t, rope.t_ntk_factor),
        (1, rope.dim_h, rope.h_ntk_factor),
        (2, rope.dim_w, rope.w_ntk_factor),
    ):
        exponent = torch.arange(0, width, 2, device=positions.device, dtype=torch.float32) / width
        phases.append(positions[:, axis : axis + 1].clamp_min(0).float() * (10000.0 * scale) ** (-exponent))
    theta = torch.cat(phases * 2, -1)
    return theta.cos(), theta.sin()


def _heads(x, a):
    return x.unflatten(-1, (a.heads, -1)).transpose(1, 2)


def _attend(a, q, kv, mask):
    y = F.scaled_dot_product_attention(q, *kv, attn_mask=mask)
    return a.to_out[1](a.to_out[0](y.transpose(1, 2).flatten(-2)))


class CosmosStreamBlock(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.native = block

    def forward(self, x, embedded, temb, text, mask, text_mask, rotary, obs_kv=None, text_kv=None):
        b = self.native
        y, gate = b.norm1(x, embedded, temb)
        a = b.attn1
        q = apply_rotary_emb(a.norm_q(_heads(a.to_q(y), a)), rotary, use_real_unbind_dim=-2)
        k = apply_rotary_emb(a.norm_k(_heads(a.to_k(y), a)), rotary, use_real_unbind_dim=-2)
        v = _heads(a.to_v(y), a)
        if obs_kv is not None:
            k, v = torch.cat((obs_kv[0], k), 2), torch.cat((obs_kv[1], v), 2)
        x = x + gate * _attend(a, q, (k, v), mask)
        y, gate = b.norm2(x, embedded, temb)
        a = b.attn2
        q = a.norm_q(_heads(a.to_q(y), a))
        if text_kv is None:
            text_kv = a.norm_k(_heads(a.to_k(text), a)), _heads(a.to_v(text), a)
        x = x + gate * _attend(a, q, text_kv, text_mask[:, None, None, :])
        y, gate = b.norm3(x, embedded, temb)
        return x + gate * b.ff(y), (k, v), text_kv


class CosmosStreamDiT(nn.Module):
    def __init__(self, cfg, pretrained=True):
        super().__init__()
        source = load_cosmos(cfg, pretrained)
        self.pixel_in = source.patch_embed.proj
        self.pixel_out = source.proj_out
        self.time_embed = source.time_embed
        self.text_adapter = source.crossattn_proj
        self.norm_out = source.norm_out
        self.rope = source.rope
        self.blocks = nn.ModuleList(CosmosStreamBlock(block) for block in source.transformer_blocks)
        self.checkpointing = cfg.model.activation_checkpointing

    def encode_pixels(self, z, p, observed):
        obs_mask = torch.full_like(z[:, :, :, :1], float(observed))
        padding = torch.zeros_like(obs_mask)
        return self.pixel_in(patchify(torch.cat((z, obs_mask, padding), dim=3), p))

    def decode_pixels(self, x, shape, p):
        # Native Cosmos uses [dy,dx,C] at the output and [C,dy,dx] at the input.
        packed = self.pixel_out(x).unflatten(-1, (p, p, shape[3])).permute(0, 1, 4, 2, 3).flatten(2)
        return unpatch(packed, shape, p)

    def forward(self, x, sigma, positions, groups, valid, text, text_mask, obs_len, cache=None):
        skip = obs_len if cache is not None and cache.observation else 0
        mask = attention_mask(groups, valid, skip)
        rotary = _rotary(positions, self.rope)
        if cache is not None and cache.active_sigma is not None:
            levels = torch.stack((sigma.new_zeros(()), cache.active_sigma))
            order = (sigma != 0).long()
        else:
            levels, order = torch.unique(sigma, return_inverse=True)
        temb, embedded = self.time_embed(x, levels)
        temb, embedded = temb[order], embedded[order]
        cached_text = cache is not None and bool(cache.text)
        if not cached_text:
            text = self.text_adapter(text.to(x.dtype))
        for i, b in enumerate(self.blocks):
            args = (x, embedded, temb, text, mask, text_mask, rotary)
            if self.training and self.checkpointing and cache is None:
                x = checkpoint(b, *args, use_reentrant=False)[0]
            else:
                x, kv, tkv = b(*args, cache.observation[i] if skip else None, cache.text[i] if cached_text else None)
                if cache is not None:
                    if not skip:
                        cache.observation.append(tuple(t[:, :, :obs_len].contiguous() for t in kv))
                    if not cached_text:
                        cache.text.append(tkv)
        return self.norm_out(x, embedded, temb)
