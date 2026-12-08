from pathlib import Path

import pytest
import torch
from diffusers import CosmosTransformer3DModel

from tiangong_rehearsal.wam.configs.schema import load_wam_config
from tiangong_rehearsal.wam.models.dit_backbone import KVCache
from tiangong_rehearsal.wam.models.dit_cosmos import CosmosStreamDiT, cosmos_config


ROOT = Path(__file__).resolve().parents[2]


def test_native_cosmos_video_parity_gradients_and_group_cache(tmp_path):
    cfg = load_wam_config(
        ROOT / "configs/wam/base_groot2.yaml",
        [
            "model.hidden_size=32",
            "model.heads=1",
            "model.layers=2",
            "model.ffn_dim=128",
            "model.pretrained_text_dim=12",
            "codec.language_dim=24",
        ],
    )
    torch.manual_seed(211)
    native = CosmosTransformer3DModel(**cosmos_config(cfg)).eval()
    native.save_pretrained(tmp_path / "transformer")
    cfg.model.pretrained_path = str(tmp_path)
    model = CosmosStreamDiT(cfg).eval()
    z = torch.randn(1, 1, 2, 16, 4, 6)
    text = torch.randn(1, 5, 24)
    tm = torch.tensor([[True, True, True, False, False]])
    level = torch.tensor([0.37])
    cond = torch.zeros(1, 1, 2, 4, 6)
    cond[:, :, :1] = 1
    expected = native(
        z[:, 0].transpose(1, 2),
        level,
        text,
        attention_mask=tm,
        condition_mask=cond,
        padding_mask=torch.zeros(1, 1, 4, 6),
    ).sample
    x = torch.cat([model.encode_pixels(z[:, :, :1], 2, True), model.encode_pixels(z[:, :, 1:], 2, False)], dim=1)
    n = x.shape[1]
    pos = torch.cartesian_prod(torch.arange(2), torch.arange(2), torch.arange(3))
    groups = torch.zeros(n, dtype=torch.long)
    valid = torch.ones(1, n, dtype=torch.bool)
    times = level.expand(1, n)
    y = model(x, times, pos, groups, valid, text, tm, 6)
    actual = model.decode_pixels(y, z.shape, 2)[:, 0].transpose(1, 2)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
    groups[6:] = 1
    cache = KVCache()
    full = model(x, times, pos, groups, valid, text, tm, 6, cache)
    cached = model(x[:, 6:], times[:, 6:], pos[6:], groups, valid, text, tm, 6, cache)
    torch.testing.assert_close(full[:, 6:], cached)
    model.train()
    model(x, times, pos, groups, valid, text, tm, 6).square().mean().backward()
    assert model.text_adapter[0].weight.grad.norm() > 0
    assert model.pixel_in.weight.grad.norm() > 0
    cfg.codec.language_dim = 22
    with pytest.raises(ValueError, match="checkpoint differs"):
        CosmosStreamDiT(cfg)
