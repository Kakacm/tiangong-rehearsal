"""Compare exact-pose FK, convex self contacts and open-loop 50 Hz PD on held-out references."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import warp as wp
from scipy.spatial.transform import Rotation, Slerp

from ..asset import ASSET, DATA, RUNS, TIPS, sha
from ..env import TrackingEnv, physics_config
from ..tasks.kinematics import Kinematics, CollisionProxy, rotation

OUT = RUNS/"S2"


def choose(data, *, all_segments=False, all_spans=False):
    rows = sorted((r for r in json.loads((data/"training.json").read_bytes())["episodes"] if r["split"]=="eval"),
                  key=lambda r: (r["source_id"], r["start_frame"]))
    chosen = {}
    for r in rows:
        vendor = next(p[-6:] for p in Path(r["head_video"]).parts if p.startswith("vendor_"))
        if not (all_segments or all_spans) and vendor in chosen:
            continue
        report = data/r["report"]
        archive = report.parent/r["archive"]
        with np.load(archive) as z:
            mask, frames, ns = z["robot_action_ok"], z["frame_index"], z["timestamp_ns"]
        breaks = (np.diff(frames)!=1) | (np.diff(ns)<=0) | (np.diff(ns)>50_000_000)
        starts = np.flatnonzero(mask & np.r_[True, ~mask[:-1] | breaks])
        ends = np.flatnonzero(mask & np.r_[~mask[1:] | breaks, True])+1
        minimum_ns = 920_000_000 if all_spans else 2_000_000_000
        good = np.flatnonzero(ns[ends-1]-ns[starts] >= minimum_ns)
        if not len(good):
            continue
        if sha(report)!=r["report_sha256"] or sha(archive)!=r["archive_sha256"]:
            raise ValueError(f"Corrupt source {archive}")
        for j in good if all_spans else good[:1]:
            key = f"{vendor}/{r['source_id']}/{frames[starts[j]]}" if all_segments or all_spans else vendor
            chosen[key] = dict(archive=str(archive.relative_to(data)), sha256=r["archive_sha256"],
                source_id=r["source_id"], split=r["split"], start=int(starts[j]), end=int(ends[j]),
                source_frame_start=int(frames[starts[j]]), source_frame_end=int(frames[ends[j]-1]),
                native_frames=int(ends[j]-starts[j]), duration_s=float((ns[ends[j]-1]-ns[starts[j]])*1e-9))
        if not (all_segments or all_spans) and len(chosen)==4:
            break
    return chosen


def load_clip(data, row, model):
    f = data/row["archive"]
    with np.load(f) as z:
        if sha(f.parent/"robot_head.xml") != str(z["model_xml_sha256"]):
            raise ValueError(f"Bad model fingerprint in {f}")
        s = slice(row["start"],row["end"])
        ns = z["timestamp_ns"][s]
        labels = list(z["joint_names"])[1:]
        idx = [labels.index(model.joint(i).name)+7 for i in range(1,model.njnt)]
        q = z["qpos"][s][:,[*range(7), *idx]]
        return dict(ns=ns, q=q, camera=z["robot_camera_world"][s], tips=z["tips_robot_camera"][s],
                    visible=(z["hands_fit_valid"] & z["hands_valid"])[s], frames=z["frame_index"][s])


def resample(ns, q, grid):
    i = np.clip(np.searchsorted(ns,grid,side="right")-1,0,len(ns)-2)
    t = (grid-ns[i])/(ns[i+1]-ns[i])
    out = q[i]+t[:,None]*(q[i+1]-q[i])
    if np.array_equal(q[:,3:7],np.broadcast_to(q[0,3:7],q[:,3:7].shape)):
        out[:,3:7] = q[0,3:7]
    else:
        rot = Slerp((ns-ns[0])*1e-9,Rotation.from_quat(q[:,[4,5,6,3]]))
        out[:,3:7] = rot((grid-ns[0])*1e-9).as_quat()[:,[3,0,1,2]]
    return out


def cameras(model, qpos):
    d=mj.MjData(model)
    c=model.body("camera_head_link").id
    tips=[model.site(n).id for n in TIPS]
    pos, rot, local=[],[],[]
    for q in qpos:
        d.qpos[:]=q
        mj.mj_kinematics(model,d)
        p,R=d.xpos[c],d.xmat[c].reshape(3,3)
        pos.append(p.copy())
        rot.append(R.copy())
        local.append(((d.site_xpos[tips]-p)@R).reshape(2,2,3))
    return tuple(map(np.array,(pos,rot,local)))


def errors(actual, ref, visible):
    c,R,t=actual
    pc,pr,pt=ref
    return dict(center_mm=1000*np.linalg.norm(c-pc,axis=-1),
        orientation_deg=np.rad2deg(Rotation.from_matrix(R.swapaxes(-1,-2)@pr).magnitude()),
        axis_deg=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(R[...,2],pr[...,2]),axis=-1),
                                      (R[...,2]*pr[...,2]).sum(-1))),
        tips_mm=np.where(visible[...,None],1000*np.linalg.norm(t-pt,axis=-1),np.nan))


def summary(values):
    v=np.asarray(values)
    v=v[np.isfinite(v)]
    if not len(v):
        return dict(n=0,p50=None,p95=None,max=None)
    return dict(n=len(v),p50=float(np.median(v)),p95=float(np.percentile(v,95)),max=float(v.max()))


def proxy_check(fk, proxy, clips, out):
    m=fk.model
    d=mj.MjData(m)
    reference=[c["q"][::max(1,len(c["q"])//24)] for c in clips]
    # Fixed sweep over bilateral shoulder adduction plus elbow flexion, independent of proxy signs.
    sweep=[]
    for sign in (-1,1):
        for roll in np.linspace(-.65,.65,12):
            for flex in (-.6,-1.5,-2.2):
                q=clips[0]["q"][0].copy()
                side="l" if sign==1 else "r"
                for name,angle in [(f"shoulder_roll_{side}_joint", sign*roll),(f"elbow_pitch_{side}_joint",flex)]:
                    joint=m.joint(name)
                    q[joint.qposadr]=np.clip(angle,*joint.range)
                sweep.append(q)
    q=np.concatenate([*reference,np.asarray(sweep)])
    mesh=[]
    for pose in q:
        d.qpos[:]=pose
        mj.mj_kinematics(m,d)
        mesh.append(proxy.mesh_distance(m,d))
    mesh=np.array(mesh)
    approx=[]
    for poses in np.array_split(q,max(1,len(q)//24)):
        p,R=fk.forward(fk.tensor(poses[:,:3]),fk.tensor(rotation(poses[:,3:7])),fk.tensor(poses[:,fk.qids]))
        approx.extend(proxy.distance(p,R).detach().cpu().numpy())
    approx=np.array(approx)
    np.savez_compressed(out/"proxy_poses.npz",qpos=q,mesh_m=mesh,proxy_m=approx)
    def describe(mask):
        return dict(error_mm=summary(abs(mesh[mask]-approx[mask])*1000),sign_agree=int(((mesh[mask]<0)==(approx[mask]<0)).sum()),
                    mesh_mm=summary(mesh[mask]*1000),proxy_mm=summary(approx[mask]*1000))
    return {"separated":describe(mesh>0),"contact":describe(mesh<0),"exact_touch_count":int((mesh==0).sum()),
            "source_poses":sum(map(len,reference)),"sweep_poses":len(sweep),"sphere_counts":[len(g[0]) for g in proxy.groups]}


def run(out, data, asset, device):
    from isaaclab.app import launch_simulation
    start=time.monotonic()
    out.mkdir(parents=True,exist_ok=True)
    selected=choose(data)
    (out/"heldout.json").write_text(json.dumps(selected,indent=2)+"\n")
    fk=Kinematics(asset,device,torch.float64)
    keys=list(selected)
    clips=[load_clip(data,selected[k],fk.model) for k in keys]
    local={}
    ref_follow=[]
    for key,clip in zip(keys,clips):
        truth=(clip["camera"][:,:3,3],clip["camera"][:,:3,:3],clip["tips"])
        cpu=cameras(fk.model,clip["q"])
        physics_fk=errors(cpu,truth,clip["visible"])
        poses=clip["q"]
        p,R=fk.forward(fk.tensor(poses[:,:3]),fk.tensor(rotation(poses[:,3:7])),fk.tensor(poses[:,fk.qids]))
        actual=tuple(x.cpu().numpy() for x in fk.observations(p,R))
        tensor_fk=errors(actual,cpu,clip["visible"])
        for n,(dr,mul) in fk.meta["followers"].items():
            ref_follow.extend(abs(poses[:,fk.model.joint(n).qposadr[0]]-poses[:,fk.model.joint(dr).qposadr[0]]*mul))
        local[key]=dict(retarget_same_pose={k:summary(v) for k,v in physics_fk.items()},
                        differentiable_same_pose={k:summary(v) for k,v in tensor_fk.items()})
    proxy=CollisionProxy(fk)
    checks=proxy_check(fk,proxy,clips,out)
    print("geometry",json.dumps(checks),flush=True)
    (out/"geometry.json").write_text(json.dumps(dict(fk=local,proxy=checks,reference_follower_rad=summary(ref_follow)),indent=2))
    cfg=physics_config(device)
    n=len(keys)
    with launch_simulation(cfg,{"device":device}):
        env=TrackingEnv(cfg,n,seed=43,asset=asset)
        targets=[]
        for clip in clips:
            grid=np.arange(clip["ns"][0],clip["ns"][-1]+1,20_000_000,dtype=np.int64)
            ref=resample(clip["ns"],clip["q"],grid)
            src=np.clip(np.searchsorted(clip["ns"],grid),0,len(clip["ns"])-1)
            prev=np.maximum(0,src-1)
            visible=np.where((grid==clip["ns"][src])[:,None],clip["visible"][src],clip["visible"][src]&clip["visible"][prev])
            targets.append((grid,ref,visible))
        v0=np.stack([(clip["q"][1,7:]-clip["q"][0,7:])/((clip["ns"][1]-clip["ns"][0])*1e-9)
                     for clip in clips])
        env.reset(torch.arange(n,device=device),np.stack([t[1][0] for t in targets]),v0)
        end=max(len(t[0]) for t in targets)
        refs=np.stack([np.pad(t[1],((0,end-len(t[0])),(0,0)),mode="edge") for t in targets],1)
        commands=torch.as_tensor(refs[:,:,fk.qids],dtype=torch.float32,device=device)
        observations, applied, impulses=[env.mj_qpos().clone()],[],[]
        native_camera=[]
        native_id=env.rb_names.index("camera_head_link")
        def native():
            return wp.to_torch(env.manager.get_state_0().body_q).reshape(n,-1,7)[:,native_id].clone()
        native_camera.append(native())
        for i in range(end-1):
            cmd,imp=env.step(commands[i],measure=True)
            applied.append(cmd)
            impulses.append(imp)
            observations.append(env.mj_qpos().clone())
            native_camera.append(native())
        obs=torch.stack(observations).cpu().numpy()
        applied=torch.stack(applied).cpu().numpy()
        impulses=torch.stack(impulses).cpu().numpy()
        native_camera=torch.stack(native_camera).cpu().numpy()
        delays=env.queue.delay.cpu().numpy()
        (out/"solver_actuators.json").write_text(json.dumps(env.audit(),indent=2)+"\n")
    if not np.isfinite(obs).all():
        raise ValueError("Nonfinite physical replay")
    for j,(key,(grid,ref,visible)) in enumerate(zip(keys,targets)):
        L=len(grid)
        q=obs[:L,j]
        actual=cameras(fk.model,q)
        expected=cameras(fk.model,ref)
        physical=errors(actual,expected,visible)
        c,R,_=actual
        native_p=native_camera[:L,j,:3]
        native_R=Rotation.from_quat(native_camera[:L,j,3:]).as_matrix()
        # DEX mdp.MDP.termination uses absolute root height and the difference in R[2,2].
        fall=(abs(q[:,2]-ref[:,2])>.25) | (abs(rotation(q[:,3:7])[:,2,2]-rotation(ref[:,3:7])[:,2,2])>.8)
        rel_c=np.einsum("ti,tij->tj",c-q[:,:3],rotation(q[:,3:7]))
        ref_c=np.einsum("ti,tij->tj",expected[0]-ref[:,:3],rotation(ref[:,3:7]))
        physical["center_pelvis_mm"]=1000*np.linalg.norm(rel_c-ref_c,axis=1)
        fail=np.flatnonzero(fall)
        first=int(fail[0]) if len(fail) else L
        impulse=np.concatenate([np.zeros((1,4)),impulses[:L-1,j]],axis=0)
        with_contact=impulse.max(1)>0
        follow_errors=np.stack([q[:,fk.model.joint(n).qposadr[0]]-mul*q[:,fk.model.joint(driver).qposadr[0]]
                                for n,(driver,mul) in fk.meta["followers"].items()],1)
        np.savez_compressed(out/f"pd_{key}.npz",timestamp_ns=grid,qpos=q,reference_qpos=ref,
                            commanded_rad=ref[:-1,fk.qids],substep_targets_rad=applied[:L-1,j],
                            delay_substeps=delays[j],normal_impulse_ns=impulse,visible=visible,
                            first_fall_frame=first,**physical)
        local[key].update(frames=L,first_fall_frame=first,complete=bool(first==L),
            pd={k:summary(v) for k,v in physical.items()},pd_until_fall={k:summary(v[:first]) for k,v in physical.items()},
            contact_frames=int(with_contact.sum()),peak_self_impulse_ns=float(impulse.max()),
            tips_with_contact=summary(physical["tips_mm"][with_contact]), tips_without_contact=summary(physical["tips_mm"][~with_contact]),
            native_camera_position_mm=summary(1000*np.linalg.norm(c-native_p,axis=1)),
            native_camera_rotation_deg=summary(np.rad2deg(Rotation.from_matrix(R.transpose(0,2,1)@native_R).magnitude())),
            physical_coupling_residual_rad=summary(abs(follow_errors)))
    result=dict(segments=local,proxy=checks,reference_follower_rad=summary(ref_follow),elapsed_s=time.monotonic()-start,
                torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),solver="IsaacLab Newton / MuJoCo-Warp",
                control_dt=.02,substep_dt=.005,seed=43,asset_sha256=sha(asset/"robot.xml"))
    (out/"validation.json").write_text(json.dumps(result,indent=2)+"\n")
    for k,v in local.items():
        print(k,v["complete"],v["frames"],v["pd"]["tips_mm"],v["pd"]["axis_deg"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--asset",type=Path,default=ASSET)
    p.add_argument("--device",default="cuda:0")
    a=p.parse_args()
    run(a.output,a.data,a.asset,a.device)
