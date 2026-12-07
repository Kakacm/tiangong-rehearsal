from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tiangong_rehearsal.tracking.asset import ASSET
from tiangong_rehearsal.tracking.config.presets import common
from tiangong_rehearsal.tracking.config.terms import TerminationCfg
from tiangong_rehearsal.tracking.mdp.manager import RewardManager
from tiangong_rehearsal.tracking.env import DelayQueue
from tiangong_rehearsal.tracking.models.sonic import features
from tiangong_rehearsal.tracking.learners.replay_buffer import ReplayBuffer as Replay
from tiangong_rehearsal.tracking.learners.replay_buffer import scheduled_actions
from tiangong_rehearsal.tracking.models.dynamics import delta, integrate
from tiangong_rehearsal.tracking.tasks.kinematics import CollisionProxy, Kinematics, rotation
from tiangong_rehearsal.tracking.tasks.state import invariant, rot, state
from tiangong_rehearsal.tracking.tasks.tiangong import TiangongTrackingTask as Task


def test_imagined_delay_is_the_four_physical_substeps():
    delay = torch.tensor([[0, 1, 2, 3, 4], [4, 3, 2, 1, 0]])
    last = torch.zeros_like(delay, dtype=torch.float)
    queue = DelayQueue(last, delay)
    for i in range(1, 4):
        command = torch.full_like(last, float(i), requires_grad=True)
        actual = torch.stack([queue.push(command) for _ in range(4)], 1)
        predicted = scheduled_actions(last, command, delay).reshape_as(actual)
        torch.testing.assert_close(predicted, actual)
        grad, = torch.autograd.grad(predicted.sum(), command)
        torch.testing.assert_close(grad, (4-delay).float())
        last = command.detach()


def test_replay_wrap_and_terminal_step_keep_real_successors():
    replay = Replay(12)
    for t in range(26):
        replay.add(dict(f=torch.full((3,), t), done=torch.tensor([t%7 == k for k in (0, 2, 4)])))
    times, lanes = replay.sample(96, 5, torch.Generator().manual_seed(948))
    rows = replay.fields(times, lanes, ("f", "done"))
    assert rows["f"].min() >= 14
    assert (rows["f"].diff(dim=0) == 1).all()
    assert not rows["done"][:-1].any()
    assert rows["done"][-1].any()


def test_local_state_delta_and_both_encoder_inputs_follow_predicted_rotation():
    g = torch.Generator().manual_seed(573)
    v = torch.randn(4, 3, generator=g)
    q = torch.randn(4, 43, generator=g)
    R = rot.so3_exp(v*.3)
    s = state(v, R, v*2, v*.5, q, q*2)
    change = (.03*torch.randn(4, 98, generator=g)).requires_grad_()
    s1 = integrate(s, change)
    torch.testing.assert_close(delta(s, s1), change, atol=3e-6, rtol=1e-5)
    future = dict(q=q[:,None].expand(-1,10,-1), qd=q[:,None].expand(-1,10,-1),
                  root_R=R[:,None].expand(-1,10,-1,-1), human=torch.zeros(4,23))
    robot, human = features(future, s1[:,3:12].reshape(-1,3,3))
    for output in (robot[...,-6:], human[...,-6:]):
        grad, = torch.autograd.grad(output.square().mean()+output.sum(), change, retain_graph=True)
        assert grad.isfinite().all() and grad[:,3:6].abs().sum() > 0
    translated = s.clone()
    translated[:,:2] += torch.tensor([3.,-7.])
    torch.testing.assert_close(invariant(translated), invariant(s))


def test_standing_site_xy_changes_neither_shared_reward_nor_termination():
    task = object.__new__(Task)
    task.reward_manager = RewardManager(common(legacy=True), TerminationCfg(), 0.)
    task.env = SimpleNamespace(lo=torch.full((43,),-1.), hi=torch.ones(43))
    def pose(offset):
        p = torch.tensor(offset) + torch.tensor([0.,0.,1.])
        root = torch.eye(3)[None]
        z = torch.zeros(1,43)
        s = state(p[None],root,z[:,:3],z[:,:3],z,z)
        g = dict(bp=p.expand(1,14,3), br=root.expand(1,14,3,3), c=(p+.2)[None],
                 cr=root,tips=torch.ones(1,2,2,3),cost=torch.zeros(1))
        return s,g
    s,g = pose([0.,0.,0.])
    bank = {k:v.expand((2,)+v.shape[1:]) for k,v in g.items()}
    bank.update(root_p=s[:,:3].expand(2,3), root_R=torch.eye(3).expand(2,3,3))
    args = SimpleNamespace(arr=bank),torch.tensor([0]),torch.zeros(1,43),torch.zeros(1,43)
    reference = task.reward(s,g,g,*args)
    s1,g1 = pose([.6,-.4,0.])
    for x,y in zip(reference,task.reward(s1,g1,g1,*args)):
        torch.testing.assert_close(x,y)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="GPU kernel regression")
def test_cuda_proxy_matches_dense_distances_and_joint_gradients():
    with np.load(ASSET.parent/"proxy_poses.npz") as z:
        chosen = np.r_[np.flatnonzero(z["mesh_m"]>0)[:4],np.flatnonzero(z["mesh_m"]<0)[:4]]
        poses = z["qpos"][chosen]
    results = []
    for device in ("cpu","cuda"):
        fk = Kinematics(device=device)
        q = fk.tensor(poses[:,fk.qids]).requires_grad_()
        p,R = fk.forward(fk.tensor(poses[:,:3]),fk.tensor(rotation(poses[:,3:7])),q)
        gaps = CollisionProxy(fk).distance(p,R)
        grad, = torch.autograd.grad(gaps.sum(),q)
        results.append((gaps.detach().cpu(),grad.cpu()))
    for a,b in zip(*results):
        torch.testing.assert_close(a,b,atol=2e-5,rtol=1e-4)
