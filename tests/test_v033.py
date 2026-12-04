import os
from pathlib import Path
import random
import subprocess
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tiangong_rehearsal.retarget.camera_chain import CameraChain, rule_pose
from tiangong_rehearsal.retarget.continuous_arms import checked_rates, solve
from tiangong_rehearsal.retarget.head import DEFAULT_NECK_URDF, NECK, articulated_model
from tiangong_rehearsal.retarget.inputs import Targets
from tiangong_rehearsal.retarget.joint_rates import rated_speeds
from tiangong_rehearsal.retarget.kinematics import ARM_NAMES, DEFAULT_MODEL, DEFAULT_STANCE
from tiangong_rehearsal.retarget.pipeline import Rig, WAIST_AXES
from test_retarget import robot_landmarks
from test_v01 import A_SHARD

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    rig = Rig(DEFAULT_MODEL,DEFAULT_STANCE)
    rig, speed = articulated_model(rig,DEFAULT_NECK_URDF,tmp_path_factory.mktemp("camera")/"model.xml",
                                  root_lift_m=0.,neck_limits_rad={NECK[1]:np.deg2rad([-15.,45.])})
    return CameraChain(rig,speed)


def process_env():
    env = dict(os.environ)
    env.pop("PYTHONHASHSEED",None)
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    return env


@pytest.mark.skipif(not (A_SHARD/"meta/info.json").is_file(),reason="checkpoint A source unavailable")
def test_7_independent_102_processes_and_11_exported_joint_velocities(tmp_path):
    import json
    records = []
    for n in range(2):
        p = tmp_path/f"independent_{n}"
        subprocess.run([sys.executable,"-m","tiangong_rehearsal.retarget","v01","--shard",str(A_SHARD),"--episode","102","--out",str(p)],
                       check=True,env=process_env(),cwd=ROOT)
        report = json.loads((p/"segments.json").read_text())
        seg, = report["segments"]
        with np.load(p/seg["archive"]) as z:
            q, dt = z["qpos"],np.diff(z["timestamp_ns"])*1e-9
            names = [f"{joint}_{s}_joint" for s in "lr" for joint in ARM_NAMES]
            cols = [list(z["action_joint_names"]).index(k) for k in names]
            xml = ET.parse(DEFAULT_NECK_URDF)
            speed = np.array([float(xml.find(f"joint[@name='{k}']/limit").get("velocity")) for k in names])
            measured = np.abs(np.diff(z["action_qpos_rad"][:,cols],axis=0))/dt[:,None]/speed
            assert np.max(measured) <= 1.+1e-7
            np.testing.assert_allclose(measured,z["metric_arm_speed_ratio"][1:].reshape(-1,14),atol=1e-11)
            assert np.all(~z["robot_action_ok"][z["metric_joint_jump"]])
            records.append(q.tobytes())
    assert records[0] == records[1]


def test_8_chest_clearance_and_pitch_redistribution(chain):
    q = np.deg2rad([0.,0.,15.,0.,28.])
    rr, pos = chain.pose(q)
    rr, pos = rr.copy(),pos.copy()
    tr = chain.data.xmat[chain.chest.body].reshape(3,3).copy()
    tc = chain.data.xpos[chain.chest.body].copy()
    for x, close in ((.139,True),(.27,False)):
        points = np.broadcast_to([x,.082,.095],(2,21,3)).copy()
        points[:,:,1] += np.linspace(-.008,.008,21)
        camera_k = (points @ tr.T+tc-pos) @ rr
        lean = chain.chest.lean(chain,q,camera_k,np.array([True,False]))
        if close:
            assert lean > q[2]
        else:
            assert lean == q[2]
        redist = q.copy()
        redist[4] -= lean-q[2]
        redist[2] = lean
        rot,c = chain.pose(redist)
        assert np.degrees(Rotation.from_matrix(rot.T@rr).magnitude()) <= .5
        new = chain.chest.points(chain.data,chain.camera,camera_k)
        direct = (new[0] @ chain.chest.planes[:,:3].T+chain.chest.planes[:,3]).max(axis=-1)
        np.testing.assert_allclose(direct,chain.chest.distance(new[0]),atol=1e-12)
        assert min(direct) >= .05-1e-8
        actual_torso = chain.data.body("waist_pitch_link")
        world = new @ actual_torso.xmat.reshape(3,3).T+actual_torso.xpos
        np.testing.assert_allclose((world-c)@rot,camera_k,atol=1e-10)


def test_9_waist_yaw_prior(chain):
    for yaw in np.linspace(-30.,30.,21):
        rr,c = chain.pose(np.deg2rad([0.,0.,18.,yaw,15.]))
        rr,c = rr.copy(),c.copy()
        rule = rule_pose(rr,chain.bounds)
        angles = chain.fit(rr,c,rule,rule)
        assert abs(np.degrees(angles[0]-rule[0])) <= 2.
        assert np.degrees(Rotation.from_matrix(chain.pose(angles)[0].T@rr).magnitude()) <= .5


def synthetic(path, seed, initial_gap=0):
    random.seed(seed)
    np.random.seed(seed)
    rig = Rig(DEFAULT_MODEL,DEFAULT_STANCE,waist_axes=WAIST_AXES)
    from tiangong_rehearsal.retarget.chest import ChestGeometry
    chest = ChestGeometry(rig)
    n = 36
    times = np.arange(n)/30.
    d = rig.data()
    points = np.zeros((n,2,21,3))
    rotations = np.zeros((n,2,3,3))
    poses = np.tile(rig.stance,(n,1))
    for t,x in enumerate(np.sin(np.linspace(0,np.pi,n))):
        for s,limb in enumerate(rig.limbs):
            d.qpos[limb.arm_q] = [-.8, .65*(1-2*s), .1, -2.30-.23*x, .05, 1.09+.21*x, .1]
        mj.mj_kinematics(rig.model,d)
        for s,limb in enumerate(rig.limbs):
            points[t,s] = robot_landmarks(rig,d,limb)
            rotations[t,s] = d.xmat[limb.base].reshape(3,3)
    valid = np.ones((n,2),bool)
    valid[:initial_gap,1] = False
    target = Targets(points,valid,np.rint(times*1e9).astype('int64'),np.arange(n),"synthetic",{})
    rates = rated_speeds()[1]
    status = np.full((n,2),"",dtype="U40")
    q,masked,_ = solve(rig,target,poses,rotations,None,times,chest,rates,status)
    ratio = checked_rates(q,np.stack([l.arm_q for l in rig.limbs]),times,rates)
    if initial_gap:
        np.testing.assert_array_equal(q[0,rig.limbs[1].arm_q],rig.stance[rig.limbs[1].arm_q])
        assert ratio.max() <= 1.+1e-7
        assert np.all(masked[(ratio > .5+1e-7).any(axis=(1,2))])
    else:
        assert ratio.max() <= .5+1e-7 and not masked.any()
    np.save(path,q)


def test_10_slow_elbow_and_wrist_limit_crossing_is_continuous_and_repeatable(tmp_path):
    files = []
    for seed in [41,783]:
        p = tmp_path/f"synthetic_{seed}.npy"
        subprocess.run([sys.executable,__file__,str(p),str(seed)],check=True,env=process_env(),cwd=ROOT)
        files.append(np.load(p).tobytes())
    assert files[0] == files[1]


def test_11_velocity_violation_fails():
    q = np.zeros((3,14))
    q[1,0] = .3
    with pytest.raises(ValueError,match="exceeds URDF velocity"):
        checked_rates(q,np.arange(14).reshape(2,7),np.arange(3)/30.,rated_speeds()[1])


def test_initially_occluded_arm_uses_the_same_standing_anchor_for_ik_and_interpolation(tmp_path):
    synthetic(tmp_path/"occluded.npy",41,initial_gap=2)


if __name__ == "__main__":
    synthetic(Path(sys.argv[1]),int(sys.argv[2]))
