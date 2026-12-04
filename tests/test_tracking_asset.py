import json

import mujoco as mj
import numpy as np
import pytest
import torch

from tiangong_rehearsal.tracking.asset import ASSET, IDS, HAND, HEAD, sha
from tiangong_rehearsal.tracking.env import DelayQueue, draw_delays
from tiangong_rehearsal.tracking.tasks.kinematics import CollisionProxy, Kinematics, rotation
from tiangong_rehearsal.tracking.tools.validate_asset import cameras


@pytest.fixture(scope="module")
def fk():
    if not (ASSET/"robot.xml").is_file():
        pytest.skip("Build the 43-axis asset with python -m tiangong_rehearsal.tracking.asset for integration checks")
    return Kinematics(ASSET,dtype=torch.float64)


def test_named_actuators_and_follower_topology(fk):
    original=json.loads(IDS.read_bytes())
    assert fk.drives == original["joint_order"]+HEAD+HAND
    assert (fk.model.nu,fk.model.nq,fk.model.neq)==(43,60,10)
    assert fk.meta["xml_sha256"]==sha(ASSET/"robot.xml")
    for i,name in enumerate(fk.drives):
        assert fk.model.actuator(i).name==name
        assert fk.model.actuator_trnid[i,0]==fk.model.joint(name).id
    for name in original["joint_order"]:
        spec=original["parameters"][name]
        assert fk.meta["parameters"][name]==spec
        actuator=fk.model.actuator(name)
        np.testing.assert_allclose(actuator.gainprm[0],spec["stiffness"])
        np.testing.assert_allclose(actuator.biasprm[1:3],[-spec["stiffness"],-spec["damping"]])
        assert actuator.forcelimited
        np.testing.assert_allclose(actuator.forcerange,[-spec["effort_limit_sim"],spec["effort_limit_sim"]])


def test_substep_delays_reset_and_gradient():
    pose=torch.tensor([[1.,2.,3.],[4.,5.,6.]])
    lags=torch.tensor([[0,1,4],[0,1,4]])
    queue=DelayQueue(pose,lags)
    cmd=(pose+10).requires_grad_(True)
    outputs=[queue.push(cmd+i) for i in range(5)]
    torch.testing.assert_close(outputs[0],torch.stack((cmd[:,0],pose[:,1],pose[:,2]),-1))
    torch.testing.assert_close(outputs[4][:,2],cmd[:,2])
    outputs[4].sum().backward()
    assert torch.all(cmd.grad==1)
    queue.reset(torch.tensor([0]),pose[:1])
    torch.testing.assert_close(queue.push(cmd)[0,1:],pose[0,1:])
    names=["ankle_pitch_l_joint","waist_pitch_joint","elbow_yaw_r_joint",*HEAD,*HAND]
    delay=draw_delays(names,64,torch.Generator().manual_seed(43),"cpu")
    assert set(delay[:,0].tolist())=={3,4}
    assert set(delay[:,1:3].flatten().tolist())=={1,2}
    assert (delay[:,3:]==0).all()


def test_analytic_fk_matches_rotated_floating_root_and_ten_couplings(fk):
    m=fk.model
    pose=np.tile(m.qpos0,(3,1))
    pose[:,:3]=[[.2,-.3,.91],[.1,.3,.86],[-.04,.06,1.]]
    pose[:,3:7]=[[1,0,0,0],[.5,.5,.5,.5],[.5,.5,-.5,-.5]]
    rng=np.random.default_rng(132)
    for j in fk.drives:
        a=m.joint(j)
        pose[:,a.qposadr[0]]=rng.uniform(*a.range,size=len(pose))
    for n,(j,coef) in fk.meta["followers"].items():
        pose[:,m.joint(n).qposadr[0]]=coef*pose[:,m.joint(j).qposadr[0]]
    p,R=fk.forward(fk.tensor(pose[:,:3]),fk.tensor(rotation(pose[:,3:7])),fk.tensor(pose[:,fk.qids]))
    actual=fk.observations(p,R)
    for a,b in zip(actual,cameras(m,pose)):
        np.testing.assert_allclose(a.detach().numpy(),b,atol=1e-10)


def test_proxy_mesh_sign_and_contact_cost_gradient(fk):
    m=fk.model
    q=np.tile(m.qpos0,(2,1))
    q[0,m.joint("shoulder_roll_l_joint").qposadr]=.5
    q[0,m.joint("shoulder_roll_r_joint").qposadr]=-.5
    for arm,angles in (("l",[-.038,-.192,-.904,-.6,-1.12]),("r",[-.149,-.411,.015,-2.232,1.553])):
        for joint,value in zip(("shoulder_pitch","shoulder_roll","shoulder_yaw","elbow_pitch","elbow_yaw"),angles):
            q[1,m.joint(f"{joint}_{arm}_joint").qposadr]=value
    proxy=CollisionProxy(fk)
    data=mj.MjData(m)
    mesh=[]
    for pose in q:
        data.qpos[:]=pose
        mj.mj_kinematics(m,data)
        mesh.append(proxy.mesh_distance(m,data))
    assert mesh[0]>0 and mesh[1]<0
    angles=fk.tensor(q[:,fk.qids]).requires_grad_()
    p,R=fk.forward(fk.tensor(q[:,:3]),fk.tensor(rotation(q[:,3:7])),angles)
    gap=proxy.distance(p,R)
    assert gap[0]>0 and gap[1]<0
    cost=proxy.cost(p,R)
    cost.sum().backward()
    assert cost[0]==0 and cost[1]>0
    assert torch.isfinite(angles.grad).all() and angles.grad[1].norm()>0
