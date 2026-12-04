import numpy as np

from tiangong_rehearsal.tracking.reference import DT, LOOK, OFFSETS, read_span, support_ranges


def test_no_window_crosses_a_bad_frame_or_interpolation_boundary():
    t=np.arange(180,dtype=np.int64)*DT
    t[120:]+=4*DT
    f=np.arange(len(t))
    ok=np.ones(len(t),bool)
    ok[58]=False
    visible=np.ones((len(t),2),bool)
    visible[75,0]=False
    spans,c=support_ranges(t,f,ok,visible)
    assert [s['windows'] for s in spans]==[58-LOOK,61-LOOK,60-LOOK]
    assert c["candidates"]==sum(c[k] for k in ("windows","bad_frame","interpolation_boundary","segment_end"))
    assert c["interpolation_boundary"]>0 and 0<c["occluded_windows"]<c["windows"]
    assert [(s["start"],s["stop"]) for s in spans]==[(0,58),(59,120),(120,180)]


def test_timestamp_order_and_optical_tip_mask(tmp_path):
    t=np.arange(40,dtype=np.int64)*30_000_000+1_700_000_000_000_000_000
    sec=(t-t[0])*1e-9
    p=np.zeros((len(t),8))
    p[:,0]=2.; p[:,3]=1.; p[:,7]=2*sec+.4
    camera=np.tile(np.eye(4),(len(t),1,1));camera[:,0,3]=2.3
    hands=np.zeros((len(t),2,21,3))
    hands[:,:,4,0]=4;hands[:,:,8,0]=8
    valid=np.ones((len(t),2),bool);valid[8,0]=False
    np.savez(tmp_path/"a.npz",qpos=p,joint_names=["free","joint"],timestamp_ns=t,frame_index=np.arange(len(t)),
             robot_action_ok=valid[:,1],hands_valid=valid,hands_fit_valid=np.ones_like(valid),human_camera_world=camera,hands_human_camera=hands)
    spans,_=support_ranges(t,np.arange(len(t)),valid[:,1],valid)
    grid=read_span({"archive":"a.npz"},spans[0],["joint"],tmp_path)
    np.testing.assert_allclose(grid["q"][OFFSETS,0],.4+np.arange(10)*.2,atol=1e-6)
    np.testing.assert_allclose(grid["qd"],2.,atol=1e-6)
    np.testing.assert_allclose(grid["human"][:,0],.3,atol=1e-6)
    np.testing.assert_array_equal(grid["human"][0,9:21:3],[4,8,4,8])
    np.testing.assert_array_equal(grid["human"][12,[9,12,15,18,21,22]],[0,0,4,8,0,1])
