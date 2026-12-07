import pytest
import torch

from tiangong_rehearsal.tracking.head_hand.train import palm_tips, save_model
from tiangong_rehearsal.tracking.models.head_hand import HeadHandTokenizer, joint_bounds, load_tokenizer
from tiangong_rehearsal.tracking.tasks.kinematics import Kinematics


@pytest.fixture(scope="module")
def tokenizer():
    return HeadHandTokenizer(joint_bounds(Kinematics()), width=32)


def test_tokens_drive_order_bounds_checkpoint_and_batch_dimensions(tokenizer, tmp_path):
    model = tokenizer
    bounds = model.bounds
    t = torch.rand(2, 3, 10, 14)
    q = bounds[:, 0] + (bounds[:, 1]-bounds[:, 0])*t
    tokens, commands = model(q, torch.zeros_like(q))
    assert tokens.shape == (2, 3, 40) and commands.shape == (2, 3, 14)
    torch.testing.assert_close(tokens*16, (tokens*16).round(), rtol=0, atol=0)
    assert (commands >= bounds[:, 0]).all() and (commands <= bounds[:, 1]).all()
    torch.testing.assert_close(model.decode(tokens)[0], commands, rtol=0, atol=0)
    change = q.clone()
    change[..., 8:] = 0
    other, cmd = model(change, torch.zeros_like(q))
    torch.testing.assert_close(tokens[..., :24], other[..., :24], rtol=0, atol=0)
    torch.testing.assert_close(commands[..., :8], cmd[..., :8], rtol=0, atol=0)
    file = tmp_path/"head_hand.pt"
    source = dict(index_sha256="example", selection_sha256="split")
    save_model(model, file, source, source)
    frozen = load_tokenizer(file)
    assert not any(p.requires_grad for p in frozen.parameters())
    for a,b in zip(frozen(q, torch.zeros_like(q)), (tokens, commands)):
        assert torch.equal(a,b)


def test_occluded_hand_loss_and_palm_geometry(tokenizer):
    torch.manual_seed(42)
    q = torch.rand(6, 10, 14)
    v = torch.zeros_like(q)
    visible = torch.ones(6, 10, 2, dtype=torch.bool)
    visible[..., 0] = False
    target = q[:, 0].clone().requires_grad_()
    next_visible = visible[:, 0]
    a, w = tokenizer.loss((q, v, visible, target, next_visible))
    modified = q.clone()
    modified[..., 2:8] += 2
    b, w1 = tokenizer.loss((modified, v, visible, target+torch.cat((v[:, 0, :2], v[:, 0, 2:8]+10, v[:, 0, 8:]), -1), next_visible))
    torch.testing.assert_close(a,b)
    torch.testing.assert_close(w,w1)
    grad, = torch.autograd.grad(a, target)
    assert (grad[:, 2:8] == 0).all() and grad[:, 8:].abs().sum() > 0
    tips = palm_tips(Kinematics(), q[:, 0])
    assert tips.shape == (6,2,2,3) and torch.isfinite(tips).all()
