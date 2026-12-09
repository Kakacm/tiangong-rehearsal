import pytest
import torch

from tiangong_rehearsal.tracking.models.sonic import BodySonic
from tiangong_rehearsal.tracking.runners.token_probe import BodyTokenProbe
from test_tracking_token_probe import Held


@pytest.mark.parametrize("quantized", [False, True])
def test_slot_norm_shapes_gradients_and_constant_reference(quantized):
    torch.manual_seed(7)
    model = BodySonic(quantized, True, token_norm="layernorm")
    h = torch.randn(5, 2, 32, requires_grad=True)
    normalized = model.quantizer_input(h)
    torch.testing.assert_close(normalized.mean(-1), torch.zeros(5, 2), atol=1e-6, rtol=0)
    torch.testing.assert_close(normalized.var(-1, unbiased=False), torch.ones(5, 2), atol=4e-5, rtol=0)
    offset = torch.randn(5, 2, 1)
    torch.testing.assert_close(model.code(h), model.code(h + offset), atol=1e-6, rtol=1e-5)
    gradient, = torch.autograd.grad((model.code(h) * torch.randn_like(h)).sum(), h)
    assert gradient.isfinite().all() and gradient.norm() > 0
    probe = BodyTokenProbe(Held(), model, torch.ones(29))
    with torch.no_grad():
        model.robot.module[-1].weight.zero_()
    stats = probe.measure(model, probe.reference, probe.root, probe.history)
    assert stats["distinct_tokens"] == 1 and stats["swap_action_rms"] == 0
    assert stats["shadow_fsq"] == int(not quantized)


def test_hinge_is_on_raw_logits_and_original_weights_still_load():
    model = BodySonic(True, True, token_hinge_weight=1.0)
    legacy = BodySonic(True, True)
    model.load_state_dict(legacy.state_dict(), strict=True)
    probe = BodyTokenProbe(Held(), model, torch.ones(29))
    ref, root, hist = probe.reference, probe.root, probe.history
    assert torch.equal(legacy.actor(ref, root, hist, False), model.actor(ref, root, hist, False))
    with torch.no_grad():
        model.robot.module[-1].weight.zero_()
        bias = model.robot.module[-1].bias
        bias[::2] = -2.5
        bias[1::2] = 1.0
    _, _, losses = model.commands(ref, root, hist, auxiliary=True, per_sample=True)
    torch.testing.assert_close(losses["token_hinge"], torch.full((len(root),), .5))
    losses["token_hinge"].mean().backward()
    assert (bias.grad[::2] < 0).all() and (bias.grad[1::2] == 0).all()


def test_setup_without_token_fields_and_regular_warnings(caplog):
    from tiangong_rehearsal.tracking.config.load import load_run_config, run_config_dict
    from tiangong_rehearsal.tracking.runners.config import parse_args

    cfg = parse_args(["--method", "sm", "--out", ".", "--preset", "body_v2", "--token-norm", "layernorm", "--token-hinge-weight", "1"])
    saved = run_config_dict(cfg)
    assert load_run_config(saved).algo == cfg.algo
    del saved["algo"]["token_norm"], saved["algo"]["token_hinge_weight"]
    old = load_run_config(saved).algo
    assert old.token_norm == "none" and old.token_hinge_weight == 0.0

    model = BodySonic(True, True)
    bank = Held()
    probe = BodyTokenProbe(bank, model, torch.ones(29))
    row = {"f": probe.frames[:5], "s": torch.zeros(5, 104), "hist": probe.history[:5]}
    with torch.no_grad():
        model.robot.module[-1].weight.zero_()
        model.robot.module[-1].bias.fill_(10.0)
    for _ in range(2):
        data = probe.record(model, bank, row)
        assert data["held"]["outer_warning"] == data["held"]["diversity_warning"] == 1
        assert data["physical"]["windows"] == 5
    assert caplog.text.count("Body token alert") == 1


def test_rmsnorm_preserves_slot_means_and_uses_the_same_fsq():
    model = BodySonic(quantized=True, small=True, token_norm="rmsnorm")
    legacy = BodySonic(quantized=True, small=True)
    model.load_state_dict(legacy.state_dict(), strict=True)
    h = torch.randn(3, 2, 32)
    h[:, 0] += 2.0
    h[:, 1] = 0.0
    h.requires_grad_()
    expected = h * (h.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
    torch.testing.assert_close(model.quantizer_input(h), expected)
    assert model.quantizer_input(h)[:, 0].mean() > 0.5
    torch.testing.assert_close(model.code(h), legacy.code(expected), rtol=0, atol=0)
    grad, = torch.autograd.grad((model.code(h) * torch.randn_like(h)).sum(), h)
    assert grad.isfinite().all() and grad[:, 0].norm() > 0
