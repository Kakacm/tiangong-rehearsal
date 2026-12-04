import os
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from tiangong_rehearsal import paths
from tiangong_rehearsal.retarget.camera_chain import CameraChain, optical_angles, rule_pose, time_average
from tiangong_rehearsal.retarget.head import articulated_model
from tiangong_rehearsal.retarget.kinematics import DEFAULT_MODEL, DEFAULT_STANCE
from tiangong_rehearsal.retarget.pipeline import Rig
from tiangong_rehearsal.retarget.segments import gravity_check, motion_check, read_episode, stance_segments
from tiangong_rehearsal.retarget.training import V01_REASONS, v01_gate
from tiangong_rehearsal.retarget.v01_dataset import group_splits
from tiangong_rehearsal.retarget.v01_preview import projection


HEAD_UP15_URDF = paths.ASSETS/"robots/tiangong3/urdf/tiangong3_head_up15_down45.urdf"
A_SHARD = Path(os.environ.get("HUMAN1M_CHECKPOINT_A_SHARD", "/nonexistent"))


def test_camera_chain_reaches_independently_feasible_optical_orientations(tmp_path, record_property):
    base = Rig(DEFAULT_MODEL, DEFAULT_STANCE)
    urdf = HEAD_UP15_URDF
    rig, speed = articulated_model(base, urdf, tmp_path/"active.xml", root_lift_m=0.)
    chain = CameraChain(rig, speed)
    neutral, _ = chain.pose(np.zeros(5))
    neutral = neutral.copy()
    rng = np.random.default_rng(22031)
    angles = np.vstack(([[0,0,0], [85,0,0], [65,-24,85], [82,23,-72]],
                        rng.uniform([0,-25,-90],[85,25,90], size=(60,3))))
    errors = []
    for pitch, roll, yaw in angles:
        target = (Rotation.from_euler("z",yaw,degrees=True).as_matrix() @ Rotation.from_euler("y",pitch,degrees=True).as_matrix()
                  @ neutral @ Rotation.from_euler("z",-roll,degrees=True).as_matrix())
        # Establish reachability independently of the production objective and analytic Jacobian.
        def matrix_error(q):
            return (chain.pose(q)[0]-target).ravel()
        oracle = least_squares(matrix_error, np.zeros(5), bounds=chain.bounds.T, max_nfev=100, gtol=1e-12)
        if np.linalg.norm(oracle.fun) > 1e-5:
            continue
        center = chain.pose(oracle.x)[1].copy()
        initial = rule_pose(target, chain.bounds)
        q = chain.fit(target, center, initial, initial)
        actual = chain.pose(q)[0]
        errors.append(np.degrees(Rotation.from_matrix(actual.T@target).magnitude()))
    assert len(errors) >= 35
    record_property("independently_reachable", len(errors))
    record_property("max_static_residual_deg", max(errors))
    assert max(errors) <= .5

    for degrees in [-10.,10.]:
        r, _ = chain.pose(np.deg2rad([0.,degrees,0.,0.,0.]))
        assert np.rad2deg(optical_angles(r)[1]) == pytest.approx(-degrees, abs=1e-6)
        assert np.rad2deg(rule_pose(r,chain.bounds)[1]) == pytest.approx(degrees, abs=1e-6)


def test_camera_smoothing_preserves_speed_and_bounds_acceleration():
    rng = np.random.default_rng(90)
    t = np.r_[0.,np.cumsum(rng.uniform(.018,.05,80))]
    speed = np.array([.3,1.2])
    v = rng.uniform(-speed,speed,size=(80,2))
    raw = np.vstack((np.zeros(2), np.cumsum(v*np.diff(t)[:,None],axis=0)))
    smoothed = time_average(t,raw,.1)
    assert np.all(smoothed >= raw.min(axis=0)-1e-12) and np.all(smoothed <= raw.max(axis=0)+1e-12)
    rates = np.diff(smoothed,axis=0)/np.diff(t)[:,None]
    accel = np.diff(rates,axis=0)/((t[2:]-t[:-2])[:,None]/2)
    assert np.all(np.abs(rates) <= speed+1e-9)
    assert np.all(np.abs(accel) <= speed/.1+1e-9)


@pytest.mark.skipif(not (A_SHARD/"meta/info.json").is_file(), reason="complete checkpoint A shard is not mounted")
@pytest.mark.parametrize("ep, spans", [(102,[(0,515)]),(96,[(42,318)])])
def test_reference_stance_segments_and_motion_scope(ep, spans):
    rec = read_episode(A_SHARD,ep)
    assert gravity_check(rec) >= .2
    kept, reason = stance_segments(rec)
    assert kept == spans
    assert (reason == "").sum() == sum(b-a for a,b in spans)
    assert stance_segments(rec, True)[0] == (spans if ep == 102 else [])
    assert motion_check(rec,0,len(reason))["failed"] == ([] if ep == 102 else ["head_angular_deg_s"])
    assert not motion_check(rec,*spans[0])["failed"]
    assert rec.meta["collector_id"] and rec.meta["scene_id"]
    assert not np.any(rec.valid & (np.ptp(rec.hands,axis=2).max(axis=-1) <= 1e-7))


def test_before_mask_gate_and_separate_denominators():
    n = 100
    valid = np.ones((n,2), bool)
    tips = np.full((n,2,2),2.)
    metrics = dict(tip_camera_mm=tips,orientation_deg=np.zeros(n),optical_center_drift_mm=np.zeros(n),
                   penetration_mm=np.zeros(n),joint_violation_rad=np.zeros(n),suspected_hand_swap=np.zeros(n,bool))
    tips[0] = 21.
    metrics["orientation_deg"][1] = 5.1
    metrics["optical_center_drift_mm"][2] = 50.1
    valid[3] = False
    tips[3] = 9999.  # Placeholders never enter the raw observed distribution.
    human, usable, reasons, gate = v01_gate(valid,valid,np.ones(n,bool),metrics)
    assert gate["segment_p95_ok"] and gate["max_mm"] == 21. and gate["tip_mask_fraction"] == .01
    assert gate["valid_tip_observations"] == 396 and usable.sum() == 96 and human.sum() == 99
    assert reasons[:4].tolist() == [V01_REASONS[k] for k in ("fingertip","orientation","optical_center_drift","no_hand")]
    tips[10:19] = 24.
    _, usable, _, gate = v01_gate(valid,valid,np.ones(n,bool),metrics)
    assert gate["p95_mm"] == 24. and not usable.any() and gate["individually_usable_frames"] == 87


def test_collector_and_scene_components_do_not_leak_and_projection_uses_source_intrinsics():
    sources = [dict(episode_id=str(i), collector_id=c, scene_id=s) for i,(c,s) in
               enumerate([(["a"],["x"]),(["b"],["x"]),(["b"],["y"]),(["c"],["z"]),([],["q"])])]
    split = group_splits(sources,.4)
    assert split["0"] == split["1"] == split["2"]
    assert split["4"] == "unassigned" and split == group_splits(sources[::-1],.4)
    pts = np.array([[.2,-.1,.5],[0,0,-1]])
    uv = projection(pts,dict(intrinsics=[300.,200.,570.,355.,0,0,0,0]))
    np.testing.assert_allclose(uv[0], [690.,315.])
    assert np.isnan(uv[1]).all() and projection(pts,dict(intrinsics=None)) is None
