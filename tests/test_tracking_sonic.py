import torch
from vector_quantize_pytorch import FSQ
from torch.nn import functional as F

from tiangong_rehearsal.tracking.models.sonic import HUMAN, ROBOT, PassthroughSonic, features


def fixture(n):
    q=torch.zeros((n,10,43))
    q[:,:,1]=torch.arange(10.)
    ref=dict(q=q,qd=q+2,root_R=torch.eye(3).expand(n,10,3,3),human=torch.zeros(n,137),
             next_hand=torch.zeros(n,12),window_visible=torch.ones(n,10,2,dtype=torch.bool),
             next_visible=torch.ones(n,2,dtype=torch.bool))
    ref["human"][:,-2:]=1
    return ref,torch.eye(3).repeat(n,1,1),torch.randn(n,10,PassthroughSonic.proprio_dim),torch.arange(n)%2==1


def test_temporal_layout_relative_root_and_both_decoders():
    torch.manual_seed(412)
    ref,r,h,branch=fixture(4)
    r.requires_grad_()
    x,y=features(ref,r)
    assert x.shape==(4,10,ROBOT) and y.shape==(4,HUMAN)
    torch.testing.assert_close(x[0,:,1],torch.arange(10.))
    torch.testing.assert_close(y[0,:240].reshape(10,24)[:,13],torch.arange(10.)+2)
    p=PassthroughSonic(quantized=True,small=True)
    z=p.robot(x.contiguous())
    assert z.shape==(4,2,32) and p.kin(z.contiguous()).shape==x.shape
    a,loss=p.actor(ref,r,h,branch,auxiliary=True)
    assert a.shape==(4,31)
    (a.square().mean()+sum(p.aux_weights[k]*v for k,v in loss.items())).backward()
    for params in (p.robot.parameters(),p.human.parameters(),p.control.parameters(),p.kin.parameters()):
        params=list(params)
        assert all(t.grad is not None and t.grad.isfinite().all() for t in params)
        assert sum(t.grad.abs().sum().item() for t in params)>0
    assert r.grad.isfinite().all() and r.grad.abs().sum()>0


def test_released_fsq_matches_each_vector_and_gradient():
    p=PassthroughSonic(quantized=True,small=True)
    x=torch.linspace(-5.,5.,4*2*32).reshape(4,2,32).requires_grad_()
    actual=p.code(x)
    # A four-dimensional group has a representable index; compare official FSQ.forward directly.
    fsq=FSQ([32]*4,return_indices=True,materialize_codebook=False)
    official=fsq(x.reshape(4,-1,4))[0].reshape_as(x)
    torch.testing.assert_close(actual,official,atol=0,rtol=0)
    g=torch.autograd.grad(actual.sum(),x,retain_graph=True)[0]
    ref=torch.autograd.grad(official.sum(),x)[0]
    torch.testing.assert_close(g,ref,atol=0,rtol=0)
    assert g.isfinite().all() and (g>0).all()
    assert p.levels(actual).unique().numel()==32


def test_official_mlp_forward_and_continuous_parameter_count():
    torch.manual_seed(512)
    policy=PassthroughSonic(quantized=True,small=True)
    continuous=PassthroughSonic(quantized=False,small=True)
    assert sum(p.numel() for p in policy.parameters())==sum(p.numel() for p in continuous.parameters())
    ref,r,h,_=fixture(3)
    x,_=features(ref,r)
    upstream=policy.robot(x.contiguous())
    flat=x.flatten(1)
    layers=[l for l in policy.robot.module if isinstance(l,torch.nn.Linear)]
    for l in layers[:-1]:
        flat=F.silu(F.linear(flat,l.weight,l.bias))
    independent=F.linear(flat,layers[-1].weight,layers[-1].bias).reshape_as(upstream)
    torch.testing.assert_close(upstream,independent,atol=0,rtol=0)
