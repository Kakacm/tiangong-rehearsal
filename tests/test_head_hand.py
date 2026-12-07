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


def test_servo_hold_rate_reset_and_longer_delays():
    from tiangong_rehearsal.tracking.config.servo import ServoCfg, ServosCfg
    from tiangong_rehearsal.tracking.env import DelayQueue, ServoFilter, draw_delays
    from tiangong_rehearsal.tracking.asset import HEAD, HAND
    from tiangong_rehearsal.tracking.learners.replay_buffer import scheduled_actions

    cfg = ServosCfg(ServoCfg(20, 1, rate_limit=2., command_period=2),
                    ServoCfg(8, .15, delay_substeps=(5, 9)))
    filt, default = ServoFilter(cfg, "cpu"), ServoFilter(ServosCfg(), "cpu")
    g = torch.Generator().manual_seed(23)
    delays = draw_delays(["hip_a"]*29 + HEAD+HAND, 5, g, "cpu", cfg)
    assert (delays[:, 29:31] == 0).all() and (delays[:,31:] >= 5).all() and (delays[:,31:] <= 9).all()
    pose = torch.zeros(5,43)
    queue = DelayQueue(pose, delays, cfg.max_delay)
    for i in range(6):
        wanted = torch.full_like(pose, 2.+i)
        previous = queue.history[0]
        age = torch.full((5,),i)
        assert default.apply(wanted, previous, age) is wanted
        now = filt.apply(wanted, previous, age)
        torch.testing.assert_close(now[:, 29:31], torch.full_like(now[:, 29:31], .04*(1+i//2)))
        assert torch.equal(now[:,31:], wanted[:,31:]) and torch.equal(now[:,:29], wanted[:,:29])
        older = torch.stack(queue.history[4:queue.depth-1:4], -2)
        forecast = scheduled_actions(previous, now, delays, older)
        actual = torch.stack([queue.push(now) for _ in range(4)], 1).flatten(1)
        assert torch.equal(forecast, actual)
    queue.reset(torch.tensor([0]), pose[:1])
    assert all(torch.equal(p[0], pose[0]) for p in queue.history)
    with pytest.raises(ValueError):
        ServoCfg(8, .15, delay_substeps=(3,2))


def test_decoder_shared_target_and_digest(tokenizer, tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace
    from fixtures.make_reward_golden import cpu_env
    from tiangong_rehearsal.tracking.asset import sha
    from tiangong_rehearsal.tracking.config.presets import BodyV3
    from tiangong_rehearsal.tracking.config.task import ActionCfg
    from tiangong_rehearsal.tracking.tasks.reference_bank import ReferenceMotionBank
    from tiangong_rehearsal.tracking.tasks.tiangong import TrackingTask

    path = tmp_path/"head_hand.pt"
    src = dict(index_sha256="0", selection_sha256="0")
    save_model(tokenizer, path, src, src)
    cfg = replace(BodyV3(), action=ActionCfg("body", "decoder", str(path), sha(path)))
    task = TrackingTask(cpu_env(), cfg)
    q = torch.rand(62, 43, requires_grad=True)
    bank = SimpleNamespace(arr=dict(q=q, qd=q*0, root_R=torch.eye(3).expand(62,3,3), human=torch.zeros(62,23)),
                           offset=5*torch.arange(10), passthrough=False, tokenizer=task.tokenizer)
    for shape in ((4,), (3, 4)):
        f = torch.zeros(shape, dtype=torch.long)
        window = ReferenceMotionBank.window(bank, f)
        a = torch.randn(*shape, 29, requires_grad=True)
        cmd = task.drive_command(a, 0., bank, f+1, window, None)
        assert torch.equal(cmd[..., 29:], window["head_hand_commands"])
        assert window["head_hand_tokens"].shape == (*shape, 40)
        assert not window["head_hand_commands"].requires_grad
        grad_a, grad_q = torch.autograd.grad(cmd.sum(), (a,q),allow_unused=True)
        assert grad_a.abs().sum() and grad_q is None
    with pytest.raises(ValueError, match="fingerprint"):
        TrackingTask(cpu_env(), replace(cfg, action=replace(cfg.action, head_hand_checkpoint_sha256="different")))


def test_measured_lag_and_counterfactual_identity():
    import numpy as np
    from tiangong_rehearsal.tracking.head_hand.measurement import lag_moments, lag_summary, tracking_terms
    from tiangong_rehearsal.tracking.tasks.kinematics import wrist_points

    g = np.random.default_rng(12)
    ref = g.normal(size=(200,14))
    delayed = np.roll(ref, 3, axis=0)
    assert all(v["ms"]==60 for v in lag_summary(lag_moments(delayed,ref)).values())
    assert all(v is None for v in lag_summary(lag_moments(ref*0,ref*0)).values())
    fk = Kinematics()
    q = torch.randn(3,43)*.15
    p,R = fk.forward(torch.zeros(3,3),torch.eye(3).expand(3,3,3),q)
    c,cr,t = fk.observations(p,R)
    bp,br=p[:,fk.body_indices],R[:,fk.body_indices]
    wrist = wrist_points(c, cr, t, p[:,fk.wrists], R[:,fk.wrists])
    bank = dict(q=q, bp=bp, br=br, c=c, cr=cr, tips=t, wrist=wrist)
    terms = tracking_terms(q,bp,br,c,cr,t,bank,torch.arange(3))
    assert max(float(x.abs().max()) for x in terms) < .001
