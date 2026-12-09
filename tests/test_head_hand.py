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


def test_v5_history_and_zero_padded_body_policy():
    from tiangong_rehearsal.tracking.models.sonic import BodySonic
    from tiangong_rehearsal.tracking.runners.checkpoints import pad_body_controller, strip_head_hand_tokens
    from tiangong_rehearsal.tracking.tasks.state import proprio, state

    torch.manual_seed(447)
    base = BodySonic(quantized=True, small=True)
    model = BodySonic(quantized=True, small=True, head_hand_conditioning=True)
    layer = model.control.module[0]
    assert model.action_dim == 29 and model.proprio_dim == 121 and model.head_hand_token_dim == 0
    assert layer.in_features == 1274
    assert torch.count_nonzero(layer.weight[:, model.base_inputs:]) == 0
    original = base.state_dict()
    padded = pad_body_controller(original, layer.in_features)
    model.load_state_dict(padded)
    assert torch.equal(layer.weight[:, :model.base_inputs], base.control.module[0].weight)
    assert torch.count_nonzero(layer.weight[:, model.base_inputs:]) == 0

    q, v = torch.randn(8,10,43), torch.randn(8,10,43)
    previous, neutral = torch.randn(8,10,29), torch.randn(43)
    R = torch.eye(3).expand(8,10,3,3)
    vec = torch.randn(8,10,3)
    s = state(vec, R, vec, vec, q, v)
    v3 = proprio(s, previous, neutral)
    history = proprio(s, previous, neutral, head_hand=True)
    assert torch.equal(history[..., :93], v3)
    assert torch.equal(history[..., 93:107], q[..., 29:]-neutral[29:])
    assert torch.equal(history[..., 107:], .1*v[..., 29:])
    ref = dict(q=q, qd=v, root_R=R)
    expected = base.actor(ref, R[:,0], v3, None)
    output = model.actor(ref, R[:,0], history, None)
    torch.testing.assert_close(output, expected, rtol=0, atol=1e-6)
    output.square().mean().backward()
    assert layer.weight.grad[:, model.base_inputs:].abs().sum() > 0

    legacy = BodySonic(quantized=True, small=True, head_hand_conditioning=True, head_hand_tokens=True)
    nn_gen = torch.Generator().manual_seed(99)
    with torch.no_grad():
        legacy.control.module[0].weight.normal_(generator=nn_gen)
    direct = BodySonic(quantized=True, small=True, head_hand_conditioning=True)
    direct.load_state_dict(legacy.state_dict())
    assert torch.equal(
        direct.control.module[0].weight,
        strip_head_hand_tokens(legacy.state_dict(), direct.base_inputs, 40)["control.module.0.weight"],
    )
    zero_tokens = dict(ref, head_hand_tokens=torch.zeros(8, 40))
    with torch.no_grad():
        torch.testing.assert_close(
            direct.actor(ref, R[:, 0], history, None),
            legacy.actor(zero_tokens, R[:, 0], history, None),
            rtol=0,
            atol=1e-5,
        )


def test_v5_body_fsq_matches_codes_and_retains_the_saturated_gradient():
    import math

    from tiangong_rehearsal.tracking.models.sonic import BodySonic

    model = BodySonic(quantized=True, small=True, head_hand_conditioning=True)
    logits = torch.tensor([-34., -20., -12., -3., 0., 3., 12., 20., 34.], requires_grad=True)
    codes = model.code(logits)
    assert torch.equal(codes, model.fsq.quantize(logits.detach()))
    grad, = torch.autograd.grad(codes.sum(), logits)
    half_range = 31 * 1.001 / 2
    center = logits.detach().double() + math.atanh(0.5 / half_range)
    expected = half_range / (16 * center.cosh().square())
    torch.testing.assert_close(grad, expected.float(), rtol=5e-6, atol=0)
    regular = logits.detach()[3:6].clone().requires_grad_()
    library_grad, = torch.autograd.grad(model.fsq.quantize(regular).sum(), regular)
    torch.testing.assert_close(grad[3:6], library_grad, rtol=5e-6, atol=0)


def test_v5_from_scratch_and_relative_preset_round_trip():
    from types import SimpleNamespace
    from fixtures.make_reward_golden import cpu_env
    from tiangong_rehearsal.tracking.config.load import load_run_config, run_config_dict
    from tiangong_rehearsal.tracking.config.presets import BodyV3, run_preset
    from tiangong_rehearsal.tracking.mdp.curriculum import Curriculum
    from tiangong_rehearsal.tracking.mdp.manager import RewardManager
    from tiangong_rehearsal.tracking.models.sonic import policy_from_config
    from tiangong_rehearsal.tracking.tasks.tiangong import TrackingTask

    cfg = run_preset("body_v5")
    assert load_run_config(run_config_dict(cfg)) == cfg
    assert cfg.algo.warm_start is None
    assert cfg.task.action.head_hand == "reference" and cfg.task.action.head_hand_checkpoint is None
    assert cfg.task.action.neck_preview_steps == 2
    assert cfg.task.observations.head_hand_conditioning
    inherited = BodyV3().rewards
    assert set(cfg.task.rewards) == set(inherited) | {"bilateral_stance"}
    assert all(cfg.task.rewards[name] == term for name, term in inherited.items())
    policy = policy_from_config(cfg)
    assert policy.control.module[0].in_features == 1022 and policy.head_hand_token_dim == 0

    env = cpu_env()
    env.lo = torch.full((43,), -20.0)
    env.hi = torch.full((43,), 20.0)
    task = TrackingTask(env, cfg.task)
    assert task.tokenizer is None and task.tokenizer_sha is None
    ends = torch.tensor([3, 9])
    bank = SimpleNamespace(
        arr={"q": torch.arange(12.0)[:, None].expand(-1, 43)},
        end_for_frame=torch.repeat_interleave(ends, torch.tensor([6, 6])),
    )
    a = torch.zeros(2, 29, requires_grad=True)
    cmd = task.drive_command(a, 0.0, bank, torch.tensor([2, 6]), None, None)
    assert cmd[:, 29].tolist() == [3.0, 8.0] and cmd[:, 30].tolist() == [3.0, 8.0]
    for j in range(31, 43):
        assert cmd[:, j].tolist() == [2.0, 6.0]
    assert torch.autograd.grad(cmd[:, :29].sum(), a)[0].abs().sum() > 0

    manager = RewardManager(cfg.task)
    for start in (0, 2000):
        curriculum = Curriculum(manager, start)
        assert curriculum.apply(start) == dict(drift_limit=1., push_scale=.5)
        assert curriculum.apply(start+1500) == dict(drift_limit=.75, push_scale=.75)
        assert curriculum.apply(start+3000) == dict(drift_limit=.5, push_scale=1.)
        assert manager.reward_max == 13.
        curriculum.restore()
