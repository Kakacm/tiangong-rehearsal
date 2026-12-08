from types import SimpleNamespace

import numpy as np
import pytest

from tiangong_rehearsal.retarget.motion_limits import PROFILE, bounded_motion
from tiangong_rehearsal.retarget.training import V01_REASONS, v01_gate


def test_actuator_projection_on_incommensurate_clocks():
    left = SimpleNamespace(arm_q=np.arange(7), motor_q=np.arange(14,20), followers=[(26, 1, .64)])
    right = SimpleNamespace(arm_q=np.arange(7,14), motor_q=np.arange(20,26), followers=[(27, 1, .64)])
    rig = SimpleNamespace(limbs=[left,right])
    stamps = 1_694_000_000_000_000_000 + np.array([0,31,67,99,135,168,200])*1_000_000
    t = (stamps-stamps[0]).astype(float)*1e-9
    target = np.array([0., .12, -.04, .08, -.11, .01, .15])
    q = np.zeros((len(t),29))
    q[:,0] = target
    q[:,15] = target+1.
    q[:,28] = np.arange(len(t))
    r, metrics, peak = bounded_motion(rig,q,stamps,np.full((2,7),12.),np.ones((2,6)),60.)
    arm_velocity = np.diff(r[:,0])/np.diff(t)
    control = np.interp(np.arange(11)*.02,t,r[:,0])
    assert np.max(np.abs(arm_velocity)) <= 6.+1e-7
    assert np.max(np.abs(np.diff(arm_velocity)/np.diff((t[:-1]+t[1:])*.5))) <= 60.+2e-6
    assert np.max(np.abs(np.diff(control,n=2)/.02**2)) == pytest.approx(peak,abs=2e-6)
    assert peak <= 60.+2e-6
    assert np.max(np.abs(np.diff(r[:,15])/np.diff(t))) <= 1.+2e-6
    assert metrics["finger_speed_ratio"].max() == pytest.approx(1.)
    np.testing.assert_equal(r[:,26],.64*r[:,15])
    np.testing.assert_equal(r[:,28],q[:,28])
    np.testing.assert_equal(q[:,0],target)


def test_bounded_gate_accepts_occasional_large_error_and_marks_collisions():
    valid = np.ones((4,2),dtype=bool)
    measured = np.full((4,2,2),2.)
    metrics = dict(tip_camera_mm=measured, orientation_deg=np.zeros(4), optical_center_drift_mm=np.zeros(4),
                   penetration_mm=np.array([0.,6.,0.,0.]), joint_violation_rad=np.zeros(4),
                   suspected_hand_swap=np.zeros(4,dtype=bool), finger_speed_ratio=np.zeros((4,2,6)))
    measured[0,0,0] = 55.
    _, mask, reasons, gate = v01_gate(valid,valid,np.ones(4,bool),metrics,motion_profile=PROFILE)
    assert gate["segment_quality_ok"] and gate["frames_with_tip_over_20mm"] == 1
    assert gate["tip_counts_within_mm"]["10"] == 15
    np.testing.assert_array_equal(reasons,[0,V01_REASONS["collision"],0,0])
    np.testing.assert_array_equal(mask,[True,False,True,True])
    measured[:2] = 40.
    _, mask, _, gate = v01_gate(valid,valid,np.ones(4,bool),metrics,motion_profile=PROFILE)
    assert not gate["segment_quality_ok"] and not mask.any()
