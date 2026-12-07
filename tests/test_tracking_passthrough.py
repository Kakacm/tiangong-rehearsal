import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tiangong_rehearsal.tracking.asset import ASSET, HAND
from tiangong_rehearsal.tracking.runners.hand_metrics import visibility_metrics
from tiangong_rehearsal.tracking.reference import hand_features
from tiangong_rehearsal.tracking.tasks.revo2 import finger_positions, MODEL_LO, MODEL_HI
from tiangong_rehearsal.tracking.models.sonic import PassthroughSonic
from tiangong_rehearsal.tracking.tasks.kinematics import Kinematics
from tiangong_rehearsal.tracking.tasks.reference_bank import ReferenceMotionBank as Bank
from tiangong_rehearsal.tracking.tasks.rewards import standing_costs, wrist_camera
from tiangong_rehearsal.tracking.tasks.state import DT, proprio, rot, state
from tiangong_rehearsal.tracking.tasks.tiangong import TiangongTrackingTask as Task


def test_optical_hand_layout_and_placeholder_mask():
    p=np.random.default_rng(4).normal(size=(3,2,21,3))
    # Nonzero but degenerate, then a NaN placeholder. Both invalidate their interpolation intervals.
    p[1,1]=[2.,4.,6.]
    p[2,0,1,2]=np.nan
    mask=np.ones((3,2),bool)
    raw,vis=hand_features(p,mask,np.array([0,0,1]),np.array([0,1,2]),np.array([0.,.5,.25]))
    np.testing.assert_array_equal(vis,[[1,1],[1,0],[0,0]])
    side=raw.reshape(3,2,63)
    np.testing.assert_allclose(side[0,:,:60].reshape(2,20,3),p[0,:,1:]-p[0,:,:1])
    np.testing.assert_allclose(side[0,:,60:],p[0,:,0])
    assert not side[~vis].any()


def test_true_next_control_step_and_no_privileged_targets_at_inference():
    bank=object.__new__(Bank)
    bank.passthrough=True
    bank.tokenizer=None
    bank.offset=torch.arange(10)*5
    t=torch.arange(63,dtype=torch.float)
    bank.arr=dict(q=t[:,None].expand(-1,43),qd=t[:,None].expand(-1,43),root_R=torch.eye(3).expand(63,3,3),
                  human=torch.zeros(63,137))
    bank.arr["human"][3, -2:]=1
    bank.arr["human"][4,-1]=1
    f=torch.tensor([3])
    ref=bank.window(f,supervision=True)
    assert ref["q"][0,1,31]==8 and (ref["next_hand"]==4).all()
    assert ref["next_visible"].tolist()==[[False,True]]
    bank.arr["human"][:,-2:]=1
    obs=bank.window(f)
    policy=PassthroughSonic(small=True,hand_geometry="retarget")
    h=torch.randn(1,10,99)
    branch=torch.ones(1,dtype=torch.bool)
    with torch.no_grad():
        body,hand,_=policy.commands(obs,obs["root_R"][:,0],h,branch)
        _,_,zh=policy.paired(obs,obs["root_R"][:,0])
        b2,h2=policy.execute(policy.code(zh),h)
        alt=dict(obs,next_hand=torch.full((1,12),99.),q=obs["q"].clone(),qd=obs["qd"].clone())
        alt["q"][...,12:]=88
        alt["qd"][...,12:]=-88
        _,h3,_=policy.commands(alt,obs["root_R"][:,0],h+1,branch)
    assert body.shape==(1,31) and hand.shape==(1,12)
    torch.testing.assert_close(body,b2)
    torch.testing.assert_close(hand,h2)
    torch.testing.assert_close(hand,h3)


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("context_dim", [16, 32])
def test_only_hidden_hand_coordinates_lose_supervision(quantized, context_dim):
    torch.manual_seed(19)
    model = PassthroughSonic(quantized, small=True, hand_geometry="retarget", context_dim=context_dim)
    visible = torch.tensor([[True, False], [False, True], [False, False], [True, True]])
    ref = dict(human=torch.randn(4, 137), q=torch.randn(4, 10, 43), qd=torch.randn(4, 10, 43),
               root_R=torch.eye(3).expand(4, 10, 3, 3), next_hand=torch.randn(4, 12),
               next_visible=visible.clone(), window_visible=torch.ones(4, 10, 2, dtype=torch.bool))
    ref["human"][:, -2:] = visible.float()
    x, robot, human = model.paired(ref, ref["root_R"][:, 0])
    assert robot.shape == human.shape == (4, 2, context_dim + 16)
    assert model.token_dim == 2 * (context_dim + 16)
    actions, hands = model.execute(model.code(human), torch.zeros(4, 10, 99))
    assert (actions.shape, hands.shape) == ((4, 31), (4, 12))
    losses = model.auxiliary(ref, x, robot, human, model.code(robot), model.code(human))
    expected = []
    for i, visibility in enumerate(visible):
        observed = torch.cat((torch.ones(2, context_dim, dtype=torch.bool), visibility[:, None].expand(2, 16)), -1)
        expected.append((robot[i] - human[i])[observed].square().mean())
    torch.testing.assert_close(losses["align"], torch.stack(expected))
    for name in ("hand_next", "align", "cycle", "recon"):
        gr, gh = torch.autograd.grad(losses[name].sum(), (robot, human), retain_graph=True)
        context, hand = gh[..., :context_dim], gh[..., context_dim:]
        assert torch.isfinite(gr).all() and torch.isfinite(gh).all()
        assert not hand[~visible].any() and (hand[visible].abs().sum(-1) > 0).all()
        if name == "hand_next":
            assert not context.any() and (gr[..., context_dim:][~visible].abs().sum(-1) > 0).all()
        else:
            assert (context.abs().sum(-1) > 0).all()  # includes the pair with both hands hidden


@pytest.fixture(scope="module")
def task():
    fk=Kinematics()
    m=fk.model
    bounds=fk.tensor([m.jnt_range[m.joint(n).id] for n in fk.drives])
    meta=json.loads((ASSET/"asset.json").read_bytes())
    env=SimpleNamespace(device="cpu",drives=fk.drives,meta=meta,lo=bounds[:,0],hi=bounds[:,1],
                        rb_names=[m.body(i).name for i in range(1,m.nbody)])
    return Task(env,"passthrough")


def test_servo_history_and_deployment_order(task):
    e=task.env
    body=Task(e,"body")
    cmd=torch.zeros(3,31,requires_grad=True)
    hand=torch.tensor([-3.,3.]*6).expand(3,12).requires_grad_()
    target=task.command(cmd,0.,hand_angles=hand)
    torch.testing.assert_close(task.neutral[:29],body.neutral[:29])
    torch.testing.assert_close(task.scale[:29],body.scale[:29])
    torch.testing.assert_close(task.neutral[29:31],(e.lo[29:31]+e.hi[29:31])/2)
    torch.testing.assert_close(target[:,31:],hand.clamp(e.lo[31:],e.hi[31:]))
    torch.testing.assert_close(task.command(cmd+2.,1.,hand_angles=hand)[:,31:],target[:,31:])
    gc,gh=torch.autograd.grad(target.sum(),(cmd,hand),allow_unused=True)
    assert gc.abs().sum()>0 and gh is None
    p=torch.randn(3,3); R=torch.eye(3).expand(3,3,3)
    q=torch.randn(3,43); v=torch.randn_like(q)
    orig=proprio(state(p,R,p,p,q,v),cmd,task.neutral)
    q[:,31:]+=123; v[:,31:]-=77
    assert orig.shape==(3,99)
    torch.testing.assert_close(orig,proprio(state(p+12,R,p,p,q,v),cmd,task.neutral))
    np.testing.assert_allclose(e.hi[31:].numpy().reshape(2,6),MODEL_HI,rtol=1e-6)
    np.testing.assert_allclose(e.lo[31:].numpy().reshape(2,6),MODEL_LO)
    assert e.drives[31:]==HAND
    fractions=np.arange(12).reshape(2,6)/10
    expected=np.clip(np.rint(fractions[:,[1,0,2,3,4,5]]*1000),0,1000)
    np.testing.assert_array_equal(finger_positions((MODEL_HI*fractions).ravel()),expected)
    lo=MODEL_LO.copy(); hi=MODEL_HI.copy()
    lo[1,0],hi[1,0]=hi[1,0],.02
    np.testing.assert_array_equal(finger_positions(lo.ravel(),q_at_0=lo,q_at_1000=hi),np.zeros((2,6)))
    np.testing.assert_array_equal(finger_positions(hi.ravel(),q_at_0=lo,q_at_1000=hi),np.full((2,6),1000))
    with pytest.raises(ValueError):finger_positions(np.full(12,np.nan))


def test_reward_wrist_upper_and_support(task):
    q=task.neutral[None].clone()
    p=torch.tensor([[0.,0.,1.]])
    R=torch.eye(3)[None]
    s=state(p,R,p*0,p*0,q,q*0)
    g=task.imagined_geom(s)
    b={k:val.repeat(2,*([1]*(val.ndim-1))) for k,val in g.items()}
    b.update(root_p=p.repeat(2,1),root_R=R.repeat(2,1,1),q=q.repeat(2,1))
    a=torch.zeros(1,31)
    def terms(now):
        return task.reward(s,now,g,SimpleNamespace(arr=b),torch.tensor([0]),a,a,True,p[:,:2])[-1]
    out=terms(g)
    assert not {"hand_joints","fingers_wrist","fingers"} & out.keys()
    for k,v in (("upper_joints",1.),("wrist_position",1.),("wrist_orientation",1.),("fingers_camera",.5)):
        assert out[k].item()/DT==pytest.approx(v,abs=1e-5)
    for side in range(2):
        for finger in range(2):
            tips = g["tips"].clone()
            tips[:, side, finger, 1] += .025
            score = terms(dict(g, tips=tips))["fingers_camera"].item()/DT
            assert score == pytest.approx(.5*(3+np.exp(-1))/4, abs=1e-5)
    b["q"][1,31:]+=1
    assert terms(g)["upper_joints"].item()/DT==pytest.approx(1.)
    b["q"][1,12]+=.3
    assert terms(g)["upper_joints"].item()/DT==pytest.approx(np.exp(-1),rel=1e-5)
    shifted=dict(g,bp=g["bp"].clone(),br=g["br"].clone())
    shifted["bp"][:,10,1]+=.04
    shifted["br"][:,10]=rot.so3_exp(torch.tensor([[0.,.3,0.]]))@g["br"][:,10]
    for k in ("wrist_position","wrist_orientation"):
        assert terms(shifted)[k].item()/DT==pytest.approx(.5+.5*np.exp(-1),abs=1e-5)
    orig=wrist_camera(g["bp"],g["br"],g["c"],g["cr"])
    G=rot.so3_exp(torch.tensor([[.1,.24,-.18]])); t=torch.tensor([3.,1.,-.3])
    moved=wrist_camera(g["bp"]@G.mT+t,G[:,None]@g["br"],(g["c"][:,None]@G.mT).squeeze(1)+t,G@g["cr"])
    for x,y in zip(orig,moved):torch.testing.assert_close(x,y,rtol=0,atol=2e-6)
    sole=torch.zeros(1,2,4,3)
    moving=sole.clone(); moving[...,0]=.002
    slip,xy=standing_costs(moving,sole,torch.tensor([[.05,0.,1.]]),torch.zeros(1,2),0.)
    assert slip.item()<-.6 and xy.item()==pytest.approx(np.exp(-1)-1)
    high=torch.tensor([0.,0.,.1])
    assert abs(standing_costs(moving+high,sole+high,p,p[:,:2],0.)[0].item())<1e-8


def test_fixed_frame_link_rewards_and_first_fall_cost(task):
    tuned=Task(task.env,"passthrough",body_position_weight=1.,fall_penalty=1.)
    assert tuned.reward_max==task.reward_max+1
    q=tuned.neutral[None].clone()
    pose=torch.tensor([[0.,0.,1.]])
    R=torch.eye(3)[None]
    def robot(p):
        return state(p,R,p*0,p*0,q,q*0)
    ref=tuned.imagined_geom(robot(pose))
    arr={k:x.expand(2,*x.shape[1:]) for k,x in ref.items()}
    arr.update(root_p=pose.expand(2,3),root_R=R.expand(2,3,3),q=q.expand(2,-1))
    # The only transition in this bank also ends the reference.
    bank=SimpleNamespace(arr=arr,ends=torch.tensor([1]))
    a=torch.zeros(1,31)
    def measure(task,p,geometry):
        return task.reward(robot(p),geometry,ref,bank,torch.tensor([0]),a,a,True,pose[:,:2])
    base=measure(task,pose,ref)
    r,fall,alive,parts=measure(tuned,pose,ref)
    assert not fall.item() and parts["fall_event"].item()==0
    torch.testing.assert_close(r,base[0]+DT)
    torch.testing.assert_close(sum(parts.values()),r)
    for key in ("stance_body_position","arm_body_position"):
        assert parts[key].item()==pytest.approx(.5*DT)
    dx=torch.tensor([[.2,0.,0.]],requires_grad=True)
    shifted=tuned.imagined_geom(robot(pose+dx))
    _,_,_,changed=measure(tuned,pose+dx,shifted)
    for key in ("stance_body_position","arm_body_position"):
        assert changed[key].item()==pytest.approx(.25*DT)
    torch.testing.assert_close(parts["body_position"],changed["body_position"])
    grad,=torch.autograd.grad(changed["arm_body_position"],dx)
    assert grad[0,0]<0 and grad.isfinite().all()
    elbow=tuned.fk.body_indices.index(tuned.fk.model.body("elbow_pitch_l_link").id)
    arm=dict(ref,bp=ref["bp"].clone())
    arm["bp"][:,elbow,1]+=.20
    limited=measure(tuned,pose,arm)[-1]
    assert limited["arm_body_position"].item()==pytest.approx(.4375*DT)
    torch.testing.assert_close(limited["stance_body_position"],parts["stance_body_position"])
    dz=torch.tensor([[0.,0.,-.26]],requires_grad=True)
    low=pose+dz
    r,fail,alive,parts=measure(tuned,low,tuned.imagined_geom(robot(low)))
    assert fail.item() and parts["fall_event"].item()==-1.
    torch.testing.assert_close(sum(parts.values()),r)
    soft=tuned.imagined_actor_reward(r,fail,alive)
    torch.testing.assert_close(soft-(r+1),alive-1)
    assert torch.autograd.grad(alive.sum(),dz)[0][0,2]>0
    # Conditional event costs across a rollout count a single expected failure.
    survival=torch.tensor([.9,.6,.2])
    fail=survival<.5
    cost=tuned.imagined_actor_reward(-fail.float(),fail,survival)
    live=torch.cat((torch.ones(1),survival[:-1])).cumprod(0)
    torch.testing.assert_close((live*cost).sum(),-(1-survival.prod()))


def test_visibility_breakdown_excludes_hidden_from_human_gate():
    q=np.zeros((3,12)); robot=q.copy(); human=q.copy(); human[1,6:]=1.
    vis=np.array([[1,1],[1,0],[0,1]],bool)
    stats=visibility_metrics(robot,human,q,vis,vis,np.arange(3))
    assert stats["one"]["frames"]==2 and stats["both"]["frames"]==1
    assert stats["left_only"]["human"]["hidden_now"]["rmse_rad"]==1.
    assert stats["one"]["human"]["observed"]["rmse_rad"]==0.
    assert stats["left_only"]["difference"]["all_sides"]["rmse_rad"]==pytest.approx(2**-.5)
