"""Regression cases for registration, held observations, coupled FK, and clock alignment."""
import os
import json
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from tiangong_rehearsal import paths
from tiangong_rehearsal.retarget.fingertips import FingertipIK
from tiangong_rehearsal.retarget.groot2 import clear_finger_pads, fit_hands, pinch_rotation, run_groot2
from tiangong_rehearsal.retarget.head import (DEFAULT_NECK_URDF, NECK, articulated_model, bounded_track, camera_path, copy_body_path, head_settings,
                           calibrated_head_pose, camera_alignment, desired_neck, head_forward, optical_errors, recorded_camera)
from tiangong_rehearsal.retarget.head_hands import CameraTask, fingertip_rays, fit_head_waist, workcell_translation
from tiangong_rehearsal.retarget.head_waist import bounded_neck_fit, coordinated_poses, downward_error_bound, preserve_hand_yaw
from tiangong_rehearsal.retarget.inputs import (Targets, aligned_qpos, body_heading, camera_registration, hands_in_world, load_points, place_workspace, rigid_matrix,
                             translate_recording, workcell_registration)
from scipy.spatial.transform import Rotation
from tiangong_rehearsal.retarget.kinematics import DEFAULT_MODEL, DEFAULT_STANCE, fk
from tiangong_rehearsal.retarget.pipeline import Rig, arm_prior, evaluate, run
from tiangong_rehearsal.retarget.posture import ArmHandIK
from tiangong_rehearsal.retarget.self_collision import resolve_self_contacts
from tiangong_rehearsal.retarget.support import FLOOR, model_lift, optimal_lift, sole_heights
from tiangong_rehearsal.retarget.temporal import smooth_arms, temporal_diagnostics, time_penalty
from tiangong_rehearsal.retarget.tip_projection import project_fingertips
from tiangong_rehearsal.retarget.training import build_training_set, file_digest, iter_training_episodes, tracking_gate
from tiangong_rehearsal.retarget.waist import waist_curve


@pytest.fixture(scope="module")
def rig():
    return Rig(Path(os.environ.get("TIANGONG_MJCF", DEFAULT_MODEL)), DEFAULT_STANCE)


def robot_landmarks(rig, d, limb):
    # Independently build a 21-point humanoid hand from the model's link origins and tip sites.
    p = np.zeros((21, 3))
    p[0] = d.xpos[limb.base]
    for k, digit in enumerate(("thumb", "index", "middle", "ring", "pinky")):
        base = d.body(f"{limb.side}_{digit}_proximal_link").xpos
        middle = d.body(f"{limb.side}_{digit}_distal_link").xpos
        tip = d.site_xpos[limb.tips[k]]
        if digit == "thumb":
            section = [d.body(f"{limb.side}_thumb_metacarpal_link").xpos, base, middle, tip]
        else:
            section = [base, middle, 0.5*(tip+middle), tip]
        p[1+4*k:5+4*k] = section
    return p


def source(rig):
    d = rig.data()
    for limb in rig.limbs:
        d.qpos[limb.arm_q[0]] -= 0.5
        d.qpos[limb.arm_q[3]] -= 0.55
        limb.set_motors(d, [0.45, 0.35, 0.6, 0.4, 0.3, 0.2])
    fk(rig.model, d)
    hands = np.stack([robot_landmarks(rig, d, limb) for limb in rig.limbs])
    points = np.repeat(hands[None, ...], 5, axis=0)
    return Targets(points, np.ones((5, 2), bool), np.arange(5)*33_333_333,
                   np.arange(5), "known-reachable", {}), d.qpos.copy()


def test_temporal_ik_preserves_geometry_while_smoothing_redundant_arm_motion(rig):
    target, pose = source(rig)
    data, limb = rig.data(), rig.limbs[0]
    data.qpos[:] = pose
    fk(rig.model, data)
    jp = np.zeros((3, rig.model.nv))
    jr = np.zeros_like(jp)
    mj.mj_jacSite(rig.model, data, jp, jr, limb.tips[1])
    _, _, vt = np.linalg.svd(np.vstack((jp[:, limb.arm_v], jr[:, limb.arm_v])))
    path = np.tile(pose, (5, 1))
    path[1::2, limb.arm_q] += 0.10*vt[-1]
    times = np.array([0., 0.033, 0.070, 0.105, 0.143])
    target.timestamp_ns = np.rint(times*1e9).astype(np.int64)
    np.testing.assert_allclose(time_penalty(times, 0., 0.01) @ (2.*times+3.), 0., atol=1e-9)
    new = smooth_arms(rig, target, path, times, 12.)
    old_metrics, _ = temporal_diagnostics(rig, target, path)
    metrics, _ = temporal_diagnostics(rig, target, new)
    assert metrics["arm"]["acceleration_rad_s2"]["max"] < 0.5*old_metrics["arm"]["acceleration_rad_s2"]["max"]
    arm_cols = np.concatenate([arm.arm_q for arm in rig.limbs])
    other = np.setdiff1d(np.arange(rig.model.nq), arm_cols)
    np.testing.assert_array_equal(new[:, other], path[:, other])
    assert evaluate(rig, target, new)["pooled"]["index_mm"]["max"] < 2.1


def test_camera_comparison_includes_translation_and_roll(rig, tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    target, _ = source(rig)
    placement = np.eye(4)
    placement[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    placement[:3, 3] = [0.3, -0.1, 1.1]
    target.metadata = dict(registration="recording_world_to_workcell", source_id=target.source_id,
                           shard="test", episode_index=3, robot_world_from_recording=placement.tolist())
    f = tmp_path/"camera.parquet"
    quat = [[0., 0., 0., 1.]]*4+[[0., 0., 0., 0.]]
    pos = [[1., 0., 0.]]*3+[[np.nan, 0., 0.], [2., 0., 0.]]
    pq.write_table(pa.table({"episode_index": [3]*5, "timestamp": target.timestamp_ns*1e-9,
                             "frame_index": target.frame_index, "observation.state.camera_rotation": quat,
                             "observation.state.camera_position": pos}), f)
    monkeypatch.setattr("tiangong_rehearsal.retarget.head.episode_files", lambda *_:
                        (None, {"episode_id": target.source_id, "length": 5}, f, []))
    source_pose, seen, pos_seen = recorded_camera(target)
    np.testing.assert_allclose(source_pose[0, :3, 3], [0.3, 0.9, 1.1])
    assert pos_seen.tolist() == [True, True, True, False, True]
    assert seen.tolist() == [True, True, True, True, False]
    robot = source_pose.copy()
    robot[:, :3, 3] += [0.1, 0, 0]
    robot[:, :3, :3] = robot[:, :3, :3] @ Rotation.from_euler("z", 30., degrees=True).as_matrix()
    metrics = camera_alignment(robot, source_pose, seen, pos_seen)
    assert metrics["center_error_mm"]["mean"] == pytest.approx(100.)
    assert metrics["center_bias_norm_mm"] == pytest.approx(100.)
    assert metrics["centered_motion_error_mm"]["max"] < 1e-8
    assert metrics["source_optical_axis_error_deg"]["max"] == pytest.approx(0.)
    assert metrics["full_rotation_error_deg"]["mean"] == pytest.approx(30.)
    mount = np.eye(4)
    mount[:3, :3] = Rotation.from_euler("x", 30., degrees=True).as_matrix()
    np.testing.assert_allclose(head_forward(source_pose, mount)[0], (placement[:3, :3] @ mount[:3, :3].T)[:, 2])
    mount[:3, 3] = [0.06,-0.03,0.1]
    np.testing.assert_allclose(calibrated_head_pose(source_pose, mount)[0] @ mount, source_pose[0], atol=1e-14)
    target.elbows = target.points[:,:,0].copy()
    delta = [0.12, -0.08, 0.25]
    shifted = translate_recording(target, delta)
    shifted_pose, _, _ = recorded_camera(shifted)
    np.testing.assert_allclose(shifted.elbows, target.elbows+delta)
    np.testing.assert_allclose(fingertip_rays(target.points, source_pose, target.valid),
                               fingertip_rays(shifted.points, shifted_pose, shifted.valid), equal_nan=True)


def test_precise_reprojection_changes_only_arms_on_original_clock(rig):
    target, pose = source(rig)
    path = np.repeat(pose[None,:], len(target.points), axis=0)
    for side, limb in enumerate(rig.limbs):
        path[:,limb.arm_q[0]] += (-1.)**side * 0.045
    target.valid[0,0] = False
    times = np.array([0.,0.025,0.062,0.103,0.145])
    target.timestamp_ns = np.rint(times*1e9).astype(np.int64)
    before = evaluate(rig,target,path)
    new = project_fingertips(rig,target,path,times,12.)
    measured = evaluate(rig,target,new)
    for side in ("left","right"):
        for tip in ("thumb_mm","index_mm"):
            assert measured["by_hand"][side][tip]["p95"] < 0.18*before["by_hand"][side][tip]["p95"]
    arms = np.concatenate([limb.arm_q for limb in rig.limbs])
    np.testing.assert_array_equal(new[:,np.setdiff1d(np.arange(rig.model.nq),arms)],
                                  path[:,np.setdiff1d(np.arange(rig.model.nq),arms)])
    np.testing.assert_array_equal(new[0,rig.limbs[0].arm_q],path[0,rig.limbs[0].arm_q])
    assert np.max(np.abs(np.diff(new[:,arms],axis=0))/np.diff(times)[:,None]) <= 12.+1e-8
    assert measured["arm_self_contacts"]["max_penetration_mm"] <= max(0.101,before["arm_self_contacts"]["max_penetration_mm"]+0.001)


def test_optical_center_translation_preserves_reachable_hand_rays(rig):
    target, pose = source(rig)
    body = np.repeat(pose[None,:],len(target.points),axis=0)
    robot = camera_path(rig,body)
    source_camera = robot.copy()
    offset = np.array([0.011,-0.016,0.005])
    source_camera[:,:3,3] -= offset
    points = target.points-offset
    data = rig.data()
    data.qpos[:] = pose
    fk(rig.model,data)
    wrists = np.stack([data.body(f"wrist_pitch_{l.side[0]}_link").xpos for l in rig.limbs])-offset
    wrists = np.broadcast_to(wrists,(len(body),2,3))
    rays = fingertip_rays(points,source_camera,target.valid)
    estimated = workcell_translation(rig,body,robot,source_camera,points,rays,wrists,target.valid)
    np.testing.assert_allclose(estimated,offset,atol=1e-9)


def test_support_height_is_nonnegative_and_ignores_missing_camera_frames():
    robot = np.tile(np.eye(4), (6, 1, 1))
    target = robot.copy()
    target[:, :3, 3] = [0.08, -0.02, 0.035]
    target[-1, 2, 3] = np.nan
    assert optimal_lift(robot, target) == pytest.approx(0.035, abs=1e-7)
    assert optimal_lift(target, robot) == 0.
    target[:, 2, 3] = np.nan
    assert optimal_lift(robot, target) == 0.


def test_raised_platform_replays_with_planted_feet_and_unchanged_targets(rig, tmp_path):
    from tiangong_rehearsal.retarget.preview import physical_xml

    target, _ = source(rig)
    lift = 0.035
    baseline, _ = articulated_model(rig, DEFAULT_NECK_URDF, tmp_path/"baseline.xml")
    report = run_groot2(rig, target, tmp_path, neck_urdf=DEFAULT_NECK_URDF, root_lift_m=lift)
    replay = Rig(report["model"], report["stance"])
    assert model_lift(replay.model) == lift
    assert physical_xml(baseline.path, relative_to_support=True) == physical_xml(replay.path, relative_to_support=True)
    root = replay.model.joint("floating_base").qposadr.item()
    np.testing.assert_allclose(replay.model.qpos0[root+2] - baseline.model.qpos0[root+2], lift)
    np.testing.assert_allclose(sole_heights(replay) - sole_heights(baseline), lift)
    support = report["root_support"]
    assert support["mode"] == "specified"
    assert support["root_z_m"] == pytest.approx(baseline.stance[root+2]+lift)
    np.testing.assert_allclose(sole_heights(replay), support["floor_z_m"], atol=1e-9)
    assert replay.model.geom(FLOOR).pos[2] == support["floor_z_m"]
    assert load_points(tmp_path/"targets.npz").fingerprint() == target.fingerprint()
    manifest = tmp_path/"training.json"
    assert build_training_set([tmp_path], manifest)["episodes"]
    item, = iter_training_episodes(manifest)
    assert item["root_lift_m"] == lift and item["support_plane_z_m"] == support["floor_z_m"]
    np.testing.assert_array_equal(item["standing_root_xyz_wxyz"], replay.stance[root:root+7])
    with np.load(tmp_path/"groot2.npz") as z:
        fields = dict(z)
    # Regenerating an already raised replay must apply the new absolute lift once.
    again, _ = articulated_model(replay, DEFAULT_NECK_URDF, tmp_path/"again.xml", root_lift_m=0.02)
    assert again.stance[root+2] == pytest.approx(baseline.stance[root+2]+0.02)
    np.testing.assert_allclose(sole_heights(again) - sole_heights(baseline), 0.02)
    fields["qpos"][1, root+2] += 0.01
    np.savez(tmp_path/"groot2.npz", **fields)
    with pytest.raises(ValueError, match="moving lower body"):
        build_training_set([tmp_path], manifest)


def test_camera_and_both_hands_track_a_known_robot_pose(rig, tmp_path):
    active, _ = articulated_model(rig, DEFAULT_NECK_URDF, tmp_path/"active.xml")
    target, pose = source(active)
    n = len(target.points)
    neck = [active.model.joint(name).qposadr.item() for name in NECK]
    reference = np.tile(pose, (n, 1))
    reference[:, neck] = [0.28,0.14]
    expected = camera_path(active, reference)
    initial = np.tile(pose, (n, 1))
    initial_camera = camera_path(active, initial)
    limits = np.array([[0.,0.],[0.,0.],[-0.9,0.9],[-0.5,0.25]])
    desired = CameraTask(expected, limits, np.ones(4), fingertip_rays(target.points, expected, target.valid))
    times = target.timestamp_ns*1e-9
    fit_head_waist(active, initial, desired, target.points[:,:,0], target, times)
    actual = smooth_arms(active, target, initial, times, 12., desired)
    tracked = camera_path(active, actual)
    assert np.max(np.linalg.norm(tracked[:,:3,3]-expected[:,:3,3],axis=1)) < 0.0005
    assert np.linalg.norm(initial_camera[0,:3,3]-expected[0,:3,3]) > 0.01
    stats = camera_alignment(tracked, expected, np.ones(n,bool), np.ones(n,bool))
    assert stats["full_rotation_error_deg"]["max"] < 0.15
    metrics = evaluate(active, target, actual, [False,False], head_enabled=True)
    assert metrics["frozen_qpos_max_abs"] == 0.
    for side in ("left","right"):
        assert max(metrics["by_hand"][side][tip]["max"] for tip in ("index_mm","thumb_mm")) < 2.


def test_saved_joint_registration_is_reused(rig, tmp_path, monkeypatch):
    from tiangong_rehearsal.retarget import groot2
    target, _ = source(rig)
    target.metadata = dict(registration="recording_world_to_workcell", robot_world_from_recording=np.eye(4).tolist(),
                           head_from_camera=np.eye(4).tolist())
    pose = np.tile(rig.world_from_head, (len(target.points),1,1))
    def camera_for(registered):
        camera = pose.copy()
        camera[:,:3,3] += np.asarray(registered.metadata["robot_world_from_recording"])[:3,3] + [0.02,-0.03,0.04]
        return camera, np.ones(len(pose),bool), np.ones(len(pose),bool)
    monkeypatch.setattr(groot2, "recorded_camera", camera_for)
    monkeypatch.setattr("tiangong_rehearsal.retarget.head.recorded_camera", camera_for)
    for folder, fixed in (("fixed", True), ("auto", False)):
        report = run_groot2(rig, target, tmp_path/folder, neck_urdf=DEFAULT_NECK_URDF, fixed_workcell=fixed)
        moved = load_points(tmp_path/folder/"targets.npz")
        assert report["input"]["head_hand_registration"] == ("fixed_workcell" if fixed else "shared_translation")
        if fixed:
            np.testing.assert_array_equal(moved.points, target.points)
            support = report["root_support"]
            assert support["lift_m"] > 0.
            assert support["trials"][-1]["center_mean_mm"] < support["trials"][0]["center_mean_mm"]
            rejected = build_training_set([tmp_path/folder], tmp_path/"strict.json", center_p95_mm=0.)
            assert not rejected["episodes"]
            assert any(r.get("metric") == "center_error_mm" for r in rejected["rejected"][0]["reasons"])
            assert build_training_set([tmp_path/folder], tmp_path/"permissive.json", view_p95_deg=180.)["episodes"]
        else:
            delta = np.array(report["input"]["head_hand_translation_m"])
            assert np.linalg.norm(delta) > 0.01
            np.testing.assert_allclose(moved.points, target.points+delta)
            repeated = run_groot2(rig, moved, tmp_path/"repeated", neck_urdf=DEFAULT_NECK_URDF)
            assert repeated["targets_sha256"] == report["targets_sha256"]


def test_hand_first_geometry_and_training_reader(rig, tmp_path):
    target, _ = source(rig)
    target.valid[2, 0] = False
    target.points[1, 1] = 0.  # a visible but degenerate palm
    report = run_groot2(rig, target, tmp_path, neck_urdf=DEFAULT_NECK_URDF, waist_range=(0., 0.))
    assert report["degenerate_hand_frames"] == 1
    assert report["training_gate"]["eligible"]
    active = Rig(report["model"], report["stance"])
    with np.load(tmp_path/"groot2.npz") as saved:
        cols = np.stack([limb.motor_q for limb in active.limbs])
        np.testing.assert_array_equal(saved["qpos"][:, cols], saved["hand_stage_motor_rad"])
        np.testing.assert_allclose(saved["hand_stage_motor_rad"][2, 0],
                                   saved["hand_stage_motor_rad"][[1, 3], 0].mean(axis=0), atol=1e-8)
        assert saved["fk_index_mm"].shape == (5, 2)
        assert np.isnan(saved["fk_index_mm"][1, 1])
        assert np.nanmax(saved["fk_index_mm"]) < 1.
        assert np.nanmax(saved["fk_thumb_mm"]) < 1.
    manifest = tmp_path/"admitted.json"
    build_training_set([tmp_path], manifest)
    episode, = iter_training_episodes(manifest)
    assert episode["action_qpos_rad"].shape == (5, 28)
    assert episode["head_joint_names"] == list(NECK)
    assert episode["head_qpos_rad"].shape == (5, 2)
    assert not episode["camera_valid"].any()
    # The training manifest recomputes even same-hand contacts during a missing observation.
    archive = tmp_path/"groot2.npz"
    with np.load(archive) as saved:
        fields = dict(saved)
    fields["fk_hand_internal_penetration_mm"][2] = 6.
    np.savez(archive, **fields)
    screened = build_training_set([tmp_path], manifest)
    assert not screened["episodes"]
    assert screened["rejected"][0]["reasons"][0]["metric"] == "hand_internal_penetration_mm"


def test_hand_shape_is_local_and_unreachable_observation_is_retained(rig, tmp_path):
    target, _ = source(rig)
    local = fit_hands(rig, replace(target, valid=target.valid.copy()))[0]
    rotation = Rotation.from_euler("xyz", [13., -29., 68.], degrees=True).as_matrix()
    transformed = replace(target, points=target.points @ rotation.T+[0.2, 1.4, -0.5],
                          metadata={"task": "another description"}, valid=target.valid.copy())
    transformed_hand = fit_hands(rig, transformed)[0]
    for limb in rig.limbs:
        np.testing.assert_allclose(local[:, limb.motor_q], transformed_hand[:, limb.motor_q], atol=1e-5)
    np.testing.assert_array_equal(pinch_rotation(rotation, np.zeros(3), np.ones(3)), rotation)
    target.points[-1, 1, :, 0] += 2.
    fingerprint = target.fingerprint()
    report = run_groot2(rig, target, tmp_path, neck_urdf=DEFAULT_NECK_URDF)
    assert report["targets_sha256"] == fingerprint
    assert report["valid_hand_frames"] == target.valid.size
    assert report["methods"]["groot2"]["by_hand"]["right"]["index_mm"]["max"] > 1000.
    assert not report["training_gate"]["eligible"]
    assert not build_training_set([tmp_path], tmp_path/"excluded.json")["episodes"]


def test_fingertip_sites_can_match_while_finger_pads_intersect(rig):
    limb, data = rig.limbs[0], rig.data()
    overlapping = np.array([1.1414, 0.7705, 0.7512, 0.8887, 0.8613, 0.9415])
    previous = data.qpos[limb.motor_q].copy()
    limb.set_motors(data, overlapping)
    mj.mj_forward(rig.model, data)
    rows = rig.clearance.hand_contact_rows(data, 0)
    assert -data.contact.dist[rows].min() > 0.010
    _, pinch, directions = limb.hand_target(robot_landmarks(rig, data, limb))
    fitted = clear_finger_pads(rig, 0, data, overlapping, previous, pinch, directions)
    np.testing.assert_array_equal(data.qpos[limb.motor_q], fitted)
    mj.mj_forward(rig.model, data)
    rows = rig.clearance.hand_contact_rows(data, 0)
    assert -data.contact.dist[rows].min(initial=0.) <= 0.00041


def test_reachable_dual_hand_and_failed_observation(rig, tmp_path):
    target, _ = source(rig)
    target.points[2, 0] = 0
    target.valid[0, 1] = False
    target.points[4, 1, :, 0] += 3.0  # unachievable target remains in the denominator
    report = run(rig, target, tmp_path)
    result = report["methods"]["index"]
    assert result["observed_hand_frames"] == 8
    assert report["degenerate_hand_frames"] == 1
    assert result["pooled"]["index_mm"]["max"] > 1000
    assert result["max_mimic_error_rad"] == 0
    assert result["max_joint_limit_violation_rad"] == 0
    with np.load(tmp_path/"index.npz") as z:
        q = z["qpos"]
    np.testing.assert_array_equal(q[2, rig.limbs[0].arm_q], q[1, rig.limbs[0].arm_q])
    np.testing.assert_array_equal(q[2, rig.limbs[0].hand_q], q[1, rig.limbs[0].hand_q])
    np.testing.assert_array_equal(q[:, rig.frozen], np.tile(rig.stance[rig.frozen], (5, 1)))
    assert result["arm_max_joint_speed_rad_s"]["max"] <= 12.00001
    d = rig.data()
    d.qpos[:] = q[0]
    mj.mj_forward(rig.model, d)
    assert np.linalg.norm(d.site_xpos[rig.limbs[0].tips[1]]-target.points[0, 0, 8]) < 0.001


def test_fk_oracle_and_candidate_clock(rig, tmp_path):
    target, q = source(rig)
    full = np.tile(q, (5, 1))
    metrics = evaluate(rig, target, full)
    assert metrics["pooled"]["index_mm"]["max"] < 1e-6
    assert metrics["pooled"]["pinch_vector_mm"]["max"] < 1e-6
    changed = full.copy()
    changed[:, rig.leg_q[0]] += 0.05
    assert evaluate(rig, target, changed)["leg_drift_max_rad"] == pytest.approx(0.05)
    path = tmp_path / "external.npz"
    np.savez(path, qpos=full, source_id=target.source_id, timestamp_ns=target.timestamp_ns+1)
    with pytest.raises(ValueError, match="clock"):
        aligned_qpos(path, target, rig.model)
    np.savez(path, qpos=full, source_id="other-episode", timestamp_ns=target.timestamp_ns)
    with pytest.raises(ValueError, match="different recording"):
        aligned_qpos(path, target, rig.model)


def test_prior_ignores_root_legs_and_keeps_named_arms(rig, tmp_path):
    target, q = source(rig)
    raw = np.tile(q, (len(target.points), 1))
    raw[:, 0] += np.arange(len(raw))
    raw[:, rig.leg_q[0]] += 0.13
    path = tmp_path / "body.npz"
    np.savez(path, qpos=raw, timestamp_ns=target.timestamp_ns, frame_index=target.frame_index)
    prior = arm_prior(path, rig.path, target, rig)
    report = run(rig, target, tmp_path/"out", prior)
    np.testing.assert_array_equal(prior[:, rig.frozen], np.tile(rig.stance[rig.frozen], (len(raw), 1)))
    for limb in rig.limbs:
        np.testing.assert_array_equal(prior[:, limb.arm_q], raw[:, limb.arm_q])
    assert report["methods"]["prior_arms"]["leg_drift_max_rad"] == 0


def test_invalid_calibration():
    with pytest.raises(ValueError, match="proper rotation"):
        rigid_matrix(np.diag([-1, 1, 1, 1]))


def test_stationary_hand_during_camera_nod(rig):
    head = rig.world_from_head
    R0 = head[:3, :3]
    R1 = R0 @ Rotation.from_euler("x", 35, degrees=True).as_matrix()
    quats = np.vstack((Rotation.from_matrix([R0, R1]).as_quat(), [0, 0, 0, 0]))
    rotations, offsets, valid, _ = camera_registration(head, np.eye(4), 3, quats)
    delta = np.array([0.33, 0.08, -0.45])
    for t, R in enumerate((R0, R1)):
        np.testing.assert_allclose(rotations[t] @ (R.T @ delta) + offsets[t], head[:3, 3]+delta, atol=1e-10)
    assert valid.tolist() == [True, True, False]


def test_neck_tracks_the_camera_after_waist_motion(rig, tmp_path):
    if not DEFAULT_NECK_URDF.is_file():
        pytest.skip("optional Tiangong movable-neck reference")
    target, pose = source(rig)
    active, _ = articulated_model(rig, DEFAULT_NECK_URDF, tmp_path/"with_head.xml")
    assert active.model.nq == rig.model.nq+2
    original = np.tile(pose, (5, 1))
    original[:, rig.waist_q] += np.deg2rad([[0, 0], [21, 4], [-8, 12], [40, 11], [12, -6]])
    expanded = copy_body_path(rig, active, original)
    angles = np.deg2rad([[15, 10], [-22, 4], [-31, -7], [36, 11], [-42, -3]])
    neck = [active.model.joint(j).qposadr.item() for j in NECK]
    articulated = expanded.copy()
    articulated[:, neck] = angles
    goals = []
    old, new = rig.data(), active.data()
    for earlier, later in zip(original, articulated):
        old.qpos[:], new.qpos[:] = earlier, later
        mj.mj_kinematics(rig.model, old)
        mj.mj_kinematics(active.model, new)
        np.testing.assert_allclose(old.site_xpos, new.site_xpos, atol=1e-12)
        goals.append(new.body("camera_head_link").xmat.reshape(3, 3)[:, 2].copy())
    assert goals[0][2] < 0.  # +pitch looks down in this URDF
    valid = np.array([True, False, True, True, True])
    fit = desired_neck(active, expanded, np.array(goals), valid)
    np.testing.assert_allclose(fit[valid], angles[valid], atol=1e-7)
    assert np.isnan(fit[~valid]).all()
    assert evaluate(active, target, articulated, (True, True), head_enabled=True)["frozen_qpos_max_abs"] == 0.


def test_head_motion_bounds_use_the_recording_clock():
    time = np.array([0., 0.01, 0.12, 0.2, 0.67, 0.8])
    ideal = np.deg2rad([[80, 41], [100, 45], [0, 90], [-75, -45], [12, 70], [60, -55]])
    observed = np.array([1, 1, 0, 1, 0, 1], dtype=bool)
    ideal[~observed] = np.nan
    speeds = np.deg2rad([90, 60])
    limits = np.deg2rad([[-60, 60], [-50, 15]])
    path = bounded_track(ideal, observed, time, limits, speeds)
    assert np.all((path >= limits[:, 0]) & (path <= limits[:, 1]))
    assert np.all(np.abs(np.diff(path, axis=0)) <= np.diff(time)[:, None]*speeds+1e-10)


def test_neck_limit_override_and_pitch_sign(rig, tmp_path):
    urdf, overrides, origins = head_settings()
    with pytest.warns(UserWarning, match="extends URDF"):
        active, _ = articulated_model(rig, urdf, tmp_path/"corrected.xml", neck_limits_rad=overrides)
    joints = [active.model.joint(name).id for name in NECK]
    np.testing.assert_allclose(np.rad2deg(active.model.jnt_range[joints]), [[-60, 60], [-15, 45]], atol=1e-9)
    pose = active.stance.copy()
    pose[active.model.jnt_qposadr[joints[1]]] = np.deg2rad(10.)
    neutral, down = camera_path(active, np.stack([active.stance, pose]))[:, 2, 2]
    assert down < 0.
    assert np.arcsin(down) - np.arcsin(neutral) == pytest.approx(-np.deg2rad(10.), abs=1e-6)
    assert origins[NECK[0]] == "urdf" and origins[NECK[1]].endswith("robot_head.json")
    corrected = paths.ASSETS/"robots/tiangong3/urdf/tiangong3_head_up15_down45.urdf"
    path, override, origins = head_settings(urdf=corrected, pitch_deg=(-8., 30.))
    assert path == corrected.resolve() and origins[NECK[1]] == "--head-pitch-range-deg"
    np.testing.assert_allclose(override[NECK[1]], np.deg2rad([-8., 30.]))
    for invalid in ([1., 0.], [0., np.nan], [1.]):
        with pytest.raises(ValueError, match="invalid neck limit"):
            articulated_model(rig, corrected, tmp_path/"invalid.xml", neck_limits_rad={NECK[1]: invalid})


def test_robot_optical_gravity_joint_signs_and_quaternion_conventions(rig):
    optical = rig.world_from_head
    np.testing.assert_allclose(optical[:3, :3], [[0, 0, 1], [-1, 0, 0], [0, -1, 0]], atol=0.0015)
    assert abs(optical[2, 2]) < 1e-5 and rig.model.opt.gravity[2] < 0
    data = rig.data()
    for name, direction, sign in (("waist_pitch_joint", 0, 1), ("waist_roll_joint", 1, -1)):
        data.qpos[:] = rig.stance
        data.qpos[rig.model.joint(name).qposadr.item()] += np.deg2rad(10.)
        mj.mj_kinematics(rig.model, data)
        assert sign*(data.body("camera_head_link").xpos[direction]-optical[direction, 3]) > 0.05
        if name == "waist_roll_joint":
            rotation = data.body("camera_head_link").xmat.reshape(3, 3)
            image_roll = np.arctan2(rotation[2, 0], -rotation[2, 1])
            assert np.rad2deg(image_roll) == pytest.approx(-10., abs=1e-5)
    data.qpos[:] = rig.stance
    for limb in rig.limbs:
        data.qpos[limb.arm_q] = 0.
    mj.mj_kinematics(rig.model, data)
    for side in ("l", "r"):
        shoulder, elbow, wrist = [data.body(f"{name}_{side}_link").xpos
                                  for name in ("shoulder_roll", "elbow_pitch", "wrist_pitch")]
        upper, lower = elbow-shoulder, wrist-elbow
        bend = np.rad2deg(np.arccos(upper @ lower / (np.linalg.norm(upper)*np.linalg.norm(lower))))
        assert bend == pytest.approx(10.2, abs=0.05)
    root = rig.model.joint("floating_base").qposadr.item()
    data.qpos[:] = rig.stance
    s = np.sqrt(0.5)
    data.qpos[root+3:root+7] = [s, 0., 0., s]  # MuJoCo world-from-base
    mj.mj_kinematics(rig.model, data)
    yaw90 = Rotation.from_quat([0., 0., s, s]).as_matrix()  # Human-1M xyzw
    np.testing.assert_allclose(data.body("camera_head_link").xmat.reshape(3, 3), yaw90 @ optical[:3, :3], atol=1e-10)
    pitched = Rotation.from_euler("y", 89., degrees=True).as_matrix() @ optical[:3, :3]
    assert body_heading(yaw90 @ pitched) == pytest.approx(body_heading(pitched)+np.pi/2, abs=1e-12)


def test_all_21_targets_anchor_to_achieved_camera(rig, tmp_path):
    urdf = paths.ASSETS/"robots/tiangong3/urdf/tiangong3_head_up15_down45.urdf"
    active, _ = articulated_model(rig, urdf, tmp_path/"head.xml")
    poses = np.tile(active.stance, (4, 1))
    joints = ("waist_roll_joint", "head_yaw_joint", "head_pitch_joint")
    cols = [active.model.joint(name).qposadr.item() for name in joints]
    poses[:, cols] = np.deg2rad([[12., -8., 35.], [-10., 19., -5.], [0., 7., 44.], [5., 14., 22.]])
    achieved = camera_path(active, poses)
    points = np.random.default_rng(27).uniform(-0.12, 0.12, (4, 2, 21, 3))
    points[..., 2] += 0.5
    world = hands_in_world(points, achieved[:, :3, :3], achieved[:, :3, 3])
    # Independent inverse using homogeneous coordinates, including a moving and rolled lens.
    homogeneous = np.concatenate((world, np.ones_like(world[..., :1])), axis=-1)
    restored = np.einsum("tij,thkj->thki", np.linalg.inv(achieved), homogeneous)
    np.testing.assert_allclose(restored[..., :3], points, rtol=0, atol=1e-9)


def test_workcell_yaw_and_translation_preserve_camera_frame_hands(rig):
    rng = np.random.default_rng(54)
    points = rng.normal(0., 0.1, (8, 2, 21, 3))
    points[..., 2] += 0.6
    rotations = Rotation.from_euler("zyx", rng.uniform(-1., 1., (8, 3)))
    centers = rng.uniform(-1., 1., (8, 3))
    poses = np.tile(np.eye(4), (8, 1, 1))
    poses[:, :3, :3], poses[:, :3, 3] = rotations.as_matrix(), centers
    placed, _, meta = workcell_registration(points, np.ones((8, 2), bool), rotations.as_quat(), centers,
                                            rig.world_from_head, np.eye(4), [0.42, -0.14, 1.09])
    transform = np.asarray(meta["robot_world_from_recording"])
    np.testing.assert_allclose(transform[:3, 2], [0., 0., 1.], rtol=0., atol=1e-12)
    registered = transform @ poses
    local = (placed-registered[:, None, None, :3, 3]) @ registered[:, None, :3, :3]
    np.testing.assert_allclose(local, points, rtol=0., atol=1e-9)


def test_three_axis_waist_cli_replay_and_training_layout(rig, tmp_path, monkeypatch):
    from tiangong_rehearsal.retarget import __main__ as cli
    from tiangong_rehearsal.retarget.pipeline import save

    target, pose = source(rig)
    data = rig.data()
    pose[rig.model.joint("waist_roll_joint").qposadr.item()] = np.deg2rad(9.)
    data.qpos[:] = pose
    fk(rig.model, data)
    target.points[:] = np.stack([robot_landmarks(rig, data, limb) for limb in rig.limbs])
    target.metadata = dict(registration="recording_world_to_workcell", robot_world_from_recording=np.eye(4).tolist(),
                           head_from_camera=np.eye(4).tolist())
    camera = camera_path(rig, np.tile(pose, (len(target.points), 1)))
    def camera_for(_):
        return camera.copy(), np.ones(len(camera), bool), np.ones(len(camera), bool)
    monkeypatch.setattr("tiangong_rehearsal.retarget.groot2.recorded_camera", camera_for)
    monkeypatch.setattr(cli, "recorded_camera", camera_for)
    source_file, folder = tmp_path/"source.npz", tmp_path/"replay"
    save(source_file, **target.archive())
    monkeypatch.setattr("sys.argv", ["retarget", "groot2", "--points", str(source_file), "--out", str(folder),
                                    "--fixed-workcell", "--root-lift-m", "0", "--waist-range-deg", "45", "25", "-10", "40",
                                    "--waist-speed-deg-s", "30", "16", "15", "--head-pitch-range-deg", "-15", "45"])
    cli.main()
    report = json.loads((folder/"report.json").read_text())
    assert report["waist_axes"] == ["yaw", "roll", "pitch"]
    np.testing.assert_allclose(report["waist_limits_deg"], [[-45, 45], [-25, 25], [-10, 40]])
    assert report["neck_limits_source"] == "config" and report["neck_limits_origin"][NECK[1]] == "--head-pitch-range-deg"
    assert report["methods"]["groot2"]["waist"]["roll"]["max_deg"] > 1.
    assert report["training_gate"]["eligible"]
    with np.load(folder/"groot2.npz") as z:
        assert z["head_pitch_positive"].item() == "optical_axis_down"
        assert z["action_joint_names"].tolist()[:3] == ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
        assert z["action_qpos_rad"].shape == (len(camera), 29)
    manifest = tmp_path/"train.json"
    build_training_set([folder], manifest)
    episode, = iter_training_episodes(manifest)
    assert episode["action_qpos_rad"].shape == (len(camera), 29)
    score = tmp_path/"score.json"
    monkeypatch.setattr("sys.argv", ["retarget", "score", "--targets", str(folder/"targets.npz"), "--trajectory",
                                    str(folder/"groot2.npz"), "--model", report["model"], "--camera", "--out", str(score)])
    cli.main()
    assert json.loads(score.read_text())["metrics"]["waist"] == report["methods"]["groot2"]["waist"]


@pytest.mark.parametrize("pitch_limits, human_pitch", [((-50., 15.), 45.), ((-15., 45.), 60.)])
def test_neck_fit_distinguishes_yaw_and_downward_limits(rig, tmp_path, pitch_limits, human_pitch):
    if not DEFAULT_NECK_URDF.is_file():
        pytest.skip("optional Tiangong movable-neck reference")
    active, _ = articulated_model(rig, DEFAULT_NECK_URDF, tmp_path/"head.xml",
                                  neck_limits_rad={NECK[1]: np.deg2rad(pitch_limits)})
    joints = [active.model.joint(name).id for name in NECK]
    neck = active.model.jnt_qposadr[joints]
    limits = active.model.jnt_range[joints]
    body = np.tile(active.stance, (4, 1))
    body[0, active.waist_q] += np.deg2rad([15., -2.])
    posed = body.copy()
    posed[:, neck] = np.deg2rad([[8.235, -5.], [0., human_pitch], [80., 0.], [10., 0.]])
    valid = np.array([True, True, True, False])
    goals = camera_path(active, posed)[:, :3, 2].copy()
    goals[~valid] = np.nan
    best, error, tolerance = bounded_neck_fit(active, body, goals, valid, limits)
    assert tolerance <= 0.020001 and error[0] <= tolerance+1e-6
    np.testing.assert_allclose(error[1:3], [human_pitch-pitch_limits[1], 20.], atol=0.01)
    np.testing.assert_allclose(best[1, 1], limits[1, 1], atol=1e-8)
    np.testing.assert_allclose(best[2, 0], limits[0, 1], atol=1e-8)
    assert np.isnan(best[~valid]).all() and np.isnan(error[~valid]).all()
    replay = body.copy()
    replay[np.ix_(valid, neck)] = best[valid]
    np.testing.assert_allclose(optical_errors(camera_path(active, replay), goals, valid), error, atol=2e-7)
    posed[1, neck[1]] = np.deg2rad(pitch_limits[1]+30.)
    steep = camera_path(active, posed[1:2])[:, :3, 2]
    bounds = downward_error_bound(active, steep, valid[1:2], limits, np.deg2rad([[-45, 45], [-15, 15]]))
    assert bounds["error_lower_bound_deg"]["mean"] == pytest.approx(15., abs=0.01)


def test_head_waist_keeps_hand_turns_reachable_on_irregular_clock():
    times = np.array([0., 0.11, 0.3, 0.31, 0.46, 0.65, 0.85, 1.0])
    original = np.array([0., 0., 0.12, 0.13, 0.15, 0., 0., 0.])
    proposed = np.full(len(times), -0.24)
    result = preserve_hand_yaw(proposed, original, 0., times, speed=1.)
    np.testing.assert_allclose(result[original != 0], original[original != 0], atol=1e-12)
    assert result[-1] == proposed[-1]
    assert np.all(np.abs(np.diff(result)) <= np.diff(times)+1e-10)


def test_head_waist_reaches_lower_ray_and_checks_the_complete_episode(rig, tmp_path):
    if not DEFAULT_NECK_URDF.is_file():
        pytest.skip("optional Tiangong movable-neck reference")
    urdf, overrides, _ = head_settings()
    active, _ = articulated_model(rig, urdf, tmp_path/"head.xml", neck_limits_rad=overrides)
    targets, seed = source(active)
    targets.valid[:2, 0] = False
    targets.valid[2:4, 1] = False
    body = np.tile(seed, (len(targets.valid), 1))
    joints = [active.model.joint(name).id for name in NECK]
    neck = active.model.jnt_qposadr[joints]
    limits, speeds = active.model.jnt_range[joints], np.deg2rad([90., 60.])
    times = targets.timestamp_ns*1e-9
    valid = np.array([True, False, True, True, True])
    source_head = body.copy()
    source_head[:, neck[1]] = np.deg2rad(55.)
    goals = camera_path(active, source_head)[:, :3, 2].copy()
    goals[~valid] = np.nan
    raw = desired_neck(active, body, goals, valid)
    original = body.copy()
    original[:, neck] = bounded_track(raw, valid, times, limits, speeds)
    run = dict(waist_range_deg=[45, 15], waist_speed_deg_s=[30, 15], arm_slew_rad_s=12.,
               training_gate=dict(p95_limit_mm=5., max_limit_mm=20., torso_limit_mm=5.))
    enabled = np.array([False, True])
    poses, info, errors = coordinated_poses(active, targets, body, original, raw, goals, valid, times,
                                          limits, speeds, enabled, run)
    assert info["selected_plan"] != "original_body" and info["training_gate"]["eligible"]
    assert info["tracking"]["frozen_qpos_max_abs"] == 0.
    assert len(errors["arm_self_penetration_mm"]) == len(times)
    assert np.array_equal(np.isfinite(errors["thumb_mm"]), targets.valid)
    np.testing.assert_allclose(poses["coordinated"][:, active.waist_q[0]], body[:, active.waist_q[0]])
    angle = optical_errors(camera_path(active, poses["coordinated"]), goals, valid)
    np.testing.assert_allclose(angle[valid], 0., atol=0.02)
    poses, info, _ = coordinated_poses(active, targets, body, original, raw, goals, valid, times,
                                       limits, speeds, np.array([False, False]), run)
    assert info["selected_plan"] == "original_body"
    np.testing.assert_array_equal(poses["coordinated"], original)
    strict = {**run, "training_gate": dict(p95_limit_mm=1e-8, max_limit_mm=1e-7, torso_limit_mm=5.)}
    poses, info, _ = coordinated_poses(active, targets, body, original, raw, goals, valid, times,
                                       limits, speeds, enabled, strict)
    assert info["selected_plan"] == "original_body" and info["training_gate"]["eligible"]
    assert any(not attempt["training_gate"]["eligible"] for attempt in info["attempts"])
    np.testing.assert_array_equal(poses["coordinated"], original)


def test_stationary_table_and_bimanual_motion_survive_a_moving_camera(rig):
    target, _ = source(rig)
    world = target.points.copy()
    world[2:, 1, :, 0] += 0.12
    turns = Rotation.from_euler("z", [[120.], [15.], [10.], [-30.], [-65.]], degrees=True).as_matrix()
    rotations = turns @ rig.world_from_head[:3, :3]
    centers = np.array([[0, 0, 1.5], [0.2, 0, 1.4], [0.25, -0.1, 1.3], [0.3, 0, 1.4], [0.4, 0, 1.5]])
    camera = (world-centers[:, None, None, :]) @ rotations[:, None]
    quats = Rotation.from_matrix(rotations).as_quat()
    quats[-1] = 0  # sentinel sample
    target.valid[0] = False  # the operator starts looking away from the task
    out, valid, meta = workcell_registration(camera, target.valid, quats, centers, rig.world_from_head,
                                             np.eye(4), [0.38, 0., 1.06])
    assert valid.any(axis=1).tolist() == [False, True, True, True, False]
    assert meta["placement_frames"] == 3
    placement = np.array(meta["robot_world_from_recording"])
    np.testing.assert_allclose(out[valid], world[valid] @ placement[:3, :3].T + placement[:3, 3], atol=1e-12)
    np.testing.assert_allclose(out[1, 0], out[3, 0], atol=1e-12)
    assert np.linalg.norm(out[2, 1, 0]-out[1, 1, 0]) == pytest.approx(0.12)
    camera[1, 0] = 0  # some shards set the presence flag on a zero-filled hand
    _, _, metadata = workcell_registration(camera, target.valid, quats, centers, rig.world_from_head,
                                           np.eye(4), [0.38, 0., 1.06])
    assert metadata["placement_frames"] == 2


def test_original_dex_arm_layout(rig):
    demo = paths.DEX_RETARGET.parent
    xml = demo / "whole_body_ik/assets/dex_evt_2/urdf/dex_evt.xml"
    window = demo / "paper_drafts/paper_assets_20261115/01_synchronized_demo/frames/grasp/wb_ik_window.npz"
    if not (xml.is_file() and window.is_file()):
        pytest.skip("optional local DEX reference archive")
    source_model = mj.MjModel.from_xml_path(str(xml))
    with np.load(window) as z:
        q, clock = z["qpos"], np.rint(z["source_relative_time_s"]*1e9).astype(np.int64)
    # The window has a native 38-value body trajectory. Only the clock is needed to test import.
    target = Targets(np.zeros((len(q), 2, 21, 3)), np.zeros((len(q), 2), bool), clock,
                     np.arange(len(q)), "dex-grasp-clock", {})
    imported = arm_prior(window, xml, target, rig)
    np.testing.assert_array_equal(imported[:, rig.frozen], np.tile(rig.stance[rig.frozen], (len(q), 1)))
    for limb in rig.limbs:
        source_cols = [source_model.joint(rig.model.joint(j).name).qposadr.item() for j in limb.arm]
        np.testing.assert_allclose(imported[:, limb.arm_q], q[:, source_cols], atol=1e-6)


def test_coupled_fingertip_jacobian(rig):
    target, q = source(rig)
    for side, limb in enumerate(rig.limbs):
        solver = FingertipIK(rig, limb)
        solver.set_frame(q, target.points[0, side])
        angles = q[solver.qcols].copy()
        epsilon = 1e-6
        columns = []
        for direction in np.eye(len(angles)):
            pos = solver.residual(angles+epsilon*direction)
            neg = solver.residual(angles-epsilon*direction)
            columns.append((pos-neg)/(2*epsilon))
        np.testing.assert_allclose(solver.jacobian(angles), np.column_stack(columns), atol=3e-8)
        waist = np.array([0.27, -0.13])
        solver.data.qpos[rig.waist_q] = waist
        analytic = solver.jacobian(angles, rig.model.jnt_dofadr[rig.waist_joints])
        for i, direction in enumerate(np.eye(2)):
            solver.data.qpos[rig.waist_q] = waist + epsilon*direction
            pos = solver.residual(angles)
            solver.data.qpos[rig.waist_q] = waist - epsilon*direction
            neg = solver.residual(angles)
            np.testing.assert_allclose(analytic[:, 10+i], (pos-neg)/(2*epsilon), atol=3e-8)


def test_pose_refinement_avoids_a_hand_target_inside_the_torso(rig):
    data = rig.data()
    limb = rig.limbs[0]
    data.qpos[limb.arm_q] = [2.06, -0.19, -1.55, -2.21, -2.31, 1.03, 1.05]
    mj.mj_forward(rig.model, data)
    original_depths, _ = rig.clearance.contact_depths_mm(data)
    assert original_depths[0] > 100 and original_depths[1] == 0
    goals = robot_landmarks(rig, data, limb)
    solver = ArmHandIK(rig, 0)
    solver.set_frame(data.qpos, goals)
    x = data.qpos[solver.qcols].copy()
    neutral = rig.stance[solver.qcols].copy()
    fitted = solver.solve([x, neutral], *solver.limits, neutral)
    solver.pose(fitted)
    mj.mj_forward(rig.model, solver.data)
    assert rig.clearance.contact_depths_mm(solver.data)[0][0] <= 5
    solver.set_elbow_reference(data.xpos[limb.elbow])
    assert np.linalg.norm(solver.residual(x)[-len(solver.arm_geoms)-3:-len(solver.arm_geoms)]) < 1e-7


def test_interpolated_hand_yields_to_an_observed_hand(rig):
    target, _ = source(rig)
    data = rig.data()
    # An interpolated left index overlaps the observed right palm during a bimanual handoff.
    arms = ([-0.522, 0.015, -1.001, -1.662, -0.408, 0.896, 0.244],
            [-0.524, -0.060, 0.422, -1.667, -0.841, 0.942, -0.366])
    motors = ([0.781, 0.756, 0.643, 0.7, 0.664, 0.694], [0.99, 0.179, 0.104, 0.423, 0.419, 0.44])
    for limb, arm, hand in zip(rig.limbs, arms, motors):
        data.qpos[limb.arm_q] = arm
        limb.set_motors(data, hand)
    mj.mj_forward(rig.model, data)
    right = rig.limbs[1].tips[1]
    original = data.site_xpos[right].copy()
    rows = rig.clearance.self_contact_rows(data)
    assert -data.contact.dist[rows].min() > 0.015
    target.valid[2, 0] = False
    q = np.tile(data.qpos, (len(target.valid), 1))
    adjusted = resolve_self_contacts(rig, target, q, 12.)
    data.qpos[:] = adjusted[2]
    mj.mj_forward(rig.model, data)
    assert -data.contact.dist[rig.clearance.self_contact_rows(data)].min(initial=0.) < 0.005
    assert np.linalg.norm(data.site_xpos[right]-original) < 0.001
    assert not target.valid[2, 0]
    np.testing.assert_array_equal(q[:, rig.frozen], adjusted[:, rig.frozen])


def test_offline_gap_timing_and_fixed_stance(rig, tmp_path):
    target, _ = source(rig)
    target.valid[:] = False
    target.valid[[2, 4], 0] = True
    target.timestamp_ns = np.array([0, 80, 300, 330, 370], dtype=np.int64)*1_000_000
    report = run(rig, target, tmp_path, arm_slew_rad_s=8)
    method = report["methods"]["fingertips"]
    assert method["observed_hand_frames"] == 2
    assert method["pooled"]["index_mm"]["max"] < 1
    assert method["arm_max_joint_speed_rad_s"]["max"] <= 8.000001
    assert method["max_mimic_error_rad"] < 1e-10
    assert method["frozen_qpos_max_abs"] == 0
    with np.load(tmp_path/"fingertips.npz") as z:
        q = z["qpos"]
        np.testing.assert_array_equal(z["valid"], target.valid)
        assert np.isnan(z["fk_index_mm"][~target.valid]).all()
    left = rig.limbs[0].arm_q
    np.testing.assert_allclose(q[1, left], q[0, left] + 80/300*(q[2, left]-q[0, left]))
    np.testing.assert_array_equal(q[:, rig.limbs[1].arm_q], np.tile(rig.stance[rig.limbs[1].arm_q], (5, 1)))


def test_workspace_translation_and_target_inside_torso(rig):
    target, _ = source(rig)
    target.elbows = np.ones((5, 2, 3))
    before = target.fingerprint()
    placed = place_workspace(target, [0.2, 0, -0.1])
    np.testing.assert_allclose(placed.points, target.points+[0.2, 0, -0.1])
    np.testing.assert_allclose(placed.elbows, target.elbows+[0.2, 0, -0.1])
    assert placed.metadata["unshifted_targets_sha256"] == before == target.fingerprint()
    assert placed.fingerprint() != before
    np.testing.assert_array_equal(placed.valid, target.valid)
    np.testing.assert_allclose(placed.points[:, :, 4]-placed.points[:, :, 8],
                               target.points[:, :, 4]-target.points[:, :, 8])
    data = rig.data()
    target.valid[:] = False
    target.valid[1, 0] = True
    target.points[1, 0, 8] = data.geom("waist_pitch_link_collision_0").xpos
    result = rig.clearance.target_intrusion(target)
    assert result["deeper_than_1mm"] == 1 and result["max_depth_mm"] > 20
    assert result["deepest"] == {"frame_index": 1, "hand": "left"}


def test_waist_anticipates_reach_and_preserves_limits():
    times = np.unique(np.r_[np.linspace(0, 8, 161), 4.013, 4.08])
    anchors = [0., 4., 5., 8.]
    center = np.deg2rad(5.)
    angles = np.deg2rad([5., 45., 15., -10.])
    curve = waist_curve(times, np.array(anchors), angles, center, np.deg2rad([-40., 50.]), np.deg2rad(30))
    np.testing.assert_allclose(curve[np.searchsorted(times, anchors)], angles, atol=1e-12)
    assert np.max(np.abs(np.diff(curve)/np.diff(times))) <= np.deg2rad(30)+1e-10
    assert curve[np.searchsorted(times, 3.)] > center


def test_pitch_only_can_assist_a_bimanual_forward_reach(rig, tmp_path):
    target, _ = source(rig)
    target.timestamp_ns = np.array([0, 200, 500, 900, 1600], dtype=np.int64)*1_000_000
    target.points[1:, :, :, 0] += np.linspace(0.05, 0.5, 4)[:, None, None]
    report = run(rig, target, tmp_path, waist_range_deg=(0., 15.))
    measured = report["methods"][report["primary_method"]]
    assert measured["waist"]["yaw"]["min_deg"] == measured["waist"]["yaw"]["max_deg"] == 0
    assert 1. < measured["waist"]["pitch"]["max_deg"] <= 15.000001
    assert measured["waist"]["pitch"]["max_speed_deg_s"] <= 15.000001
    assert measured["frozen_qpos_max_abs"] == 0
    with np.load(tmp_path/"fingertips_waist.npz") as z:
        np.testing.assert_array_equal(z["waist_enabled"], [False, True])
        np.testing.assert_array_equal(z["action_qpos_rad"][:, :2], z["qpos"][:, rig.waist_q])


def test_whole_episode_training_filter(rig, tmp_path):
    target, _ = source(rig)
    good, bad = tmp_path/"good", tmp_path/"one_bad_frame"
    run(rig, target, good)
    failed = replace(target, source_id="one-bad-observation", points=target.points.copy())
    failed.points[-1, 1, :, 0] += 2.
    bad_report = run(rig, failed, bad)
    assert not bad_report["training_gate"]["eligible"]
    out = tmp_path/"training.json"
    result = build_training_set([good, bad], out)
    assert [r["source_id"] for r in result["episodes"]] == [target.source_id]
    assert result["rejected"][0]["source_id"] == failed.source_id
    assert any(r["statistic"] == "max" for r in result["rejected"][0]["reasons"])
    episode, = iter_training_episodes(out)
    assert episode["action_joint_names"][:2] == ["waist_yaw_joint", "waist_pitch_joint"]
    assert episode["action_qpos_rad"].shape == (5, 28)
    np.testing.assert_array_equal(episode["frame_index"], target.frame_index)
    # A v1 manifest with a missing limit and a stale low summary must still check all frames,
    # including an unobserved frame. Valid old trajectories remain readable.
    legacy = json.loads(out.read_text())
    record = legacy["episodes"][0]
    legacy["version"] = 1
    record["torso_limit_mm"] = None
    old = tmp_path/"legacy.json"
    old.write_text(json.dumps(legacy))
    assert len(list(iter_training_episodes(old))) == 1
    archive = tmp_path/record["trajectory"]
    with np.load(archive) as z:
        arrays = dict(z)
    arrays["valid"][2, :] = False
    arrays["fk_arm_torso_penetration_mm"][2] = 145.4
    legacy_archive = tmp_path/"old.npz"
    np.savez(legacy_archive, **arrays)
    record["trajectory"] = legacy_archive.name
    with legacy_archive.open("rb") as f:
        record["sha256"] = file_digest(f)
    old.write_text(json.dumps(legacy))
    assert list(iter_training_episodes(old)) == []
    with archive.open("ab") as f:
        f.write(b"changed after admission")
    with pytest.raises(ValueError, match="changed"):
        list(iter_training_episodes(out))


def test_gate_checks_each_hand_and_keeps_threshold_equality():
    ok = {"count": 200, "p95": 5., "max": 20.}
    unseen = {"count": 0, "p95": None, "max": None}
    stats = {"left": {"index_mm": ok.copy(), "thumb_mm": ok.copy()},
             "right": {"index_mm": unseen.copy(), "thumb_mm": unseen.copy()}}
    assert tracking_gate(stats, torso_depth_mm=0., self_depth_mm=0.)["eligible"]
    assert not tracking_gate(stats)["eligible"]
    assert tracking_gate(stats, torso_depth_mm=5., torso_limit_mm=5., self_depth_mm=5.)["eligible"]
    assert not tracking_gate(stats, torso_depth_mm=5.01, self_depth_mm=5.01)["eligible"]
    assert not tracking_gate(stats, torso_depth_mm=0., self_depth_mm=5.01)["eligible"]
    assert not tracking_gate(stats, torso_depth_mm=0.)["eligible"]
    assert not tracking_gate(stats, torso_limit_mm=5.)["eligible"]
    stats["left"]["thumb_mm"]["max"] = 20.01
    assert not tracking_gate(stats, torso_depth_mm=0., self_depth_mm=0.)["eligible"]
    assert not tracking_gate({"left": stats["right"], "right": stats["right"]})["eligible"]
