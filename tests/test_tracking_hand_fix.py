import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tiangong_rehearsal.tracking.asset import ASSET, HAND, HEAD
from tiangong_rehearsal.tracking.tools.hand_eval import layout, span_groups
from tiangong_rehearsal.tracking.tools.hand_stats import motion_after_reset, quant
from tiangong_rehearsal.tracking.tasks.kinematics import Kinematics, wrist_points
from tiangong_rehearsal.tracking.tasks.state import DT, state
from tiangong_rehearsal.tracking.tasks.tiangong import TiangongTrackingTask as Task


@pytest.fixture(scope="module")
def tasks():
    fk=Kinematics()
    m=fk.model
    meta=json.loads((ASSET/"asset.json").read_bytes())
    bounds=torch.tensor(np.array([m.jnt_range[m.joint(n).id] for n in fk.drives]),dtype=torch.float32)
    e=SimpleNamespace(device="cpu",drives=fk.drives,meta=meta,lo=bounds[:,0],hi=bounds[:,1],
                      rb_names=[m.body(i).name for i in range(1,m.nbody)])
    return [Task(e,v) for v in ("legacy","midpoint","residual")]


def test_command_modes_and_pd_ranges(tasks):
    old,mid,res=tasks
    m=mid.env
    extra=[m.drives.index(n) for n in (*HEAD,*HAND)]
    a=torch.linspace(-.7,.7,43).repeat(3,1).requires_grad_()
    ref=torch.lerp(m.lo,m.hi,torch.full_like(m.hi,.35)).repeat(3,1)
    for new in (mid,res):
        torch.testing.assert_close(new.scale[:29],old.scale[:29])
        torch.testing.assert_close(new.neutral[:29],old.neutral[:29])
        torch.testing.assert_close(new.command(a,0.,ref)[:,:29],old.command(a,0.)[:,:29])
    for sign,bound in ((-1,m.lo),(1,m.hi)):
        torch.testing.assert_close(mid.command(torch.full_like(a,sign),0.)[:,extra],bound[extra].expand(3,-1))
    torch.testing.assert_close(res.command(a*0,0.,ref)[:,extra],ref[:,extra])
    torch.testing.assert_close(mid.command(a*0,0.)[:,extra],mid.neutral[extra].expand(3,-1))
    with pytest.raises(ValueError):
        res.command(a,0.)
    grad,=torch.autograd.grad(res.command(a*0.1,0.,ref).sum(),a)
    assert (grad[:,extra]>0).all()


def test_wrist_points_invariant_under_independent_wrist_and_camera_transforms(tasks):
    fk=tasks[1].fk
    n=4
    z=torch.zeros(n,43)
    identity=torch.eye(3).expand(n,3,3)
    q=z.clone()
    q[:,15:31]=torch.randn(4,16,generator=torch.Generator().manual_seed(37))*.5
    local=[]
    for joint in (z,q):
        p,R=fk.forward(z[:,:3],identity,joint)
        c,cr,t=fk.observations(p,R)
        local.append(wrist_points(c,cr,t,p[:,fk.wrists],R[:,fk.wrists]))
    torch.testing.assert_close(*local,atol=3e-6,rtol=0)


def test_reward_joint_sum_radian_rate_soft_limits_and_four_points(tasks):
    old,t,_=tasks
    dev=t.env
    q=t.neutral[None].repeat(2,1)
    ref=q.clone()
    q[1,t.hand]=dev.lo[t.hand]
    ref[1]=q[1]
    ref[:,t.hand[0]]+=.1
    root=q.new_tensor([[0.,0.,1.]]).repeat(2,1)
    R=torch.eye(3).repeat(2,1,1)
    s=state(root,R,root*0,root*0,q,q*0)
    a=q*0
    a[:,t.hand[-1]]=.3
    bp=root[:,None].expand(2,14,3)
    br=R[:,None].expand(2,14,3,3)
    tips=q.new_zeros(2,2,2,3)
    geom=dict(c=root,cr=R,bp=bp,br=br,tips=tips,wrist=tips.clone(),cost=q.new_zeros(2))
    def three(x):
        return torch.cat((x[:1],x),0)
    bank={k:three(v) for k,v in geom.items()}
    bank.update(root_p=three(root),root_R=three(R),q=three(ref))
    geo=dict(geom)
    geo["tips"]=tips.clone()
    geo["tips"][:,0,0,1]=.025
    inputs=(s,geo,geom,SimpleNamespace(arr=bank),torch.arange(2),a,a*0)
    rw,_,_,terms=t.reward(*inputs,breakdown=True)
    assert t.reward_max==8 and old.reward_max==7
    torch.testing.assert_close(terms["hand_joints"]/DT,torch.full((2,),np.exp(-.25)))
    torch.testing.assert_close(terms["joint_limit"],q.new_zeros(2))
    torch.testing.assert_close(terms["action_rate"]/DT,-.1*(a*t.scale).square().sum(1))
    torch.testing.assert_close(terms["fingers_wrist"]/DT,q.new_full((2,),.5))
    torch.testing.assert_close(terms["fingers_camera"]/DT,q.new_full((2,),.5*(3+np.exp(-1))/4))
    torch.testing.assert_close(rw,sum(terms.values()))
    legacy=old.reward(*inputs,breakdown=True)[3]
    assert legacy["joint_limit"][1]<0 and "fingers" in legacy


def test_holdout_all_edges_once_and_short_tail():
    tiles=layout([(None,{"windows":128}),(None,{"windows":2})],125,False)
    assert tiles==[(0,0,125),(0,125,2),(1,0,1)]
    assert quant(np.array([1.]*100+[10.]),np.array([0]*100+[1]))==10.
    sizes=[3,700,32,11000,125,2,40,300,1200]
    groups=list(span_groups([(None,{"windows":s+1}) for s in sizes],4))
    assert sorted(t for g in groups for t in g)==[(i,0,s) for i,s in enumerate(sizes)]
    assert all(len(g)<=4 and len(g)*max(t[2] for t in g)<=16000 for g in groups)


def test_measure_hand_motion_after_reset_ignores_constant_pose_per_clip():
    steps=np.array([50,50])
    starts=np.array([0,50])
    q=np.arange(100.)[:,None]*np.ones((1,12))
    ids=np.repeat([0,1],steps)
    keep=np.ones(100,dtype=bool)
    static=motion_after_reset(ids[:,None]*np.ones((1,12)),q,keep,ids,starts,steps)
    perfect=motion_after_reset(q,q,keep,ids,starts,steps)
    assert static["frames"]==50 and static["mean_joint_sd_rad"]==0
    assert static["each_joint_within_window_correlation"]==[None]*12
    np.testing.assert_allclose(perfect["each_joint_within_window_correlation"],1.)
