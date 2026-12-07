import numpy as np
import torch

from tiangong_rehearsal.tracking.tools.hand_eval import layout, span_groups
from tiangong_rehearsal.tracking.tools.hand_stats import motion_after_reset, quant
from tiangong_rehearsal.tracking.tasks.kinematics import Kinematics, wrist_points


def test_wrist_points_invariant_under_independent_wrist_and_camera_transforms():
    fk=Kinematics()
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
