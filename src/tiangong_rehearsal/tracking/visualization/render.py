"""Camera framing and original video PTS shared by replay previews."""

import re
import subprocess

import mujoco as mj
import numpy as np
from PIL import ImageFont

W, H = 432, 348
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def font(size):
    return ImageFont.truetype(FONT,size,index=2)


def read_rgb(path, pts, time_base, width=W, height=H):
    """Seek near the first archived PTS, then require exact PTS matches for every rendered frame."""
    first,last=int(min(pts)),int(max(pts))
    unit=time_base[0]/time_base[1]
    vf=(f"select=between(pts\\,{first}\\,{last}),scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=0x15191d,showinfo")
    seek=max(0.,first*unit-1.)
    cmd=["ffmpeg","-nostdin","-v","info","-threads","2","-filter_threads","1","-copyts",
         "-ss",f"{seek:.9f}","-t",f"{last*unit-seek+.3:.9f}","-i",str(path),"-an","-vf",vf,
         "-vsync","0","-pix_fmt","rgb24","-threads","1","-f","rawvideo","pipe:1"]
    proc=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace")[-2500:])
    stamps=[int(x) for x in re.findall(rb"\bn:\s*\d+\s+pts:\s*(-?\d+)",proc.stderr)]
    pixels=np.frombuffer(proc.stdout,dtype=np.uint8).reshape(-1,height,width,3)
    if len(stamps)!=len(pixels) or len(set(stamps))!=len(stamps):
        raise ValueError(f"Unusable presentation timestamps from {path}")
    lookup=dict(zip(stamps,pixels))
    if not set(map(int,pts))<=lookup.keys():
        raise ValueError(f"Original MP4 lacks requested archived PTS {set(map(int,pts))-lookup.keys()}")
    return [lookup[int(t)] for t in pts]


def fit_view(model, trajectories, width=W, height=H, azimuth=111, elevation=-8):
    """One fixed view for both columns, enclosing every visible robot geom throughout the clip."""
    data=mj.MjData(model)
    ids=np.flatnonzero((model.geom_group==2)&(model.geom_bodyid!=0))
    centers=[]
    for pose in trajectories:
        data.qpos[:]=pose
        mj.mj_kinematics(model,data)
        centers.append(data.geom_xpos[ids].copy())
    c=np.stack(centers)
    r=model.geom_rbound[ids][None,:,None]
    low=(c-r).min(axis=(0,1))
    high=(c+r).max(axis=(0,1))
    center=(low+high)/2
    camera=mj.MjvCamera()
    camera.azimuth,camera.elevation=azimuth,elevation
    camera.lookat[:]=center
    az,el=np.deg2rad((camera.azimuth,camera.elevation))
    fwd=np.array((np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)))
    right=np.array((np.sin(az),-np.cos(az),0.))
    up=np.cross(right,fwd)
    rel=c-center
    h=np.tan(np.deg2rad(model.vis.global_.fovy)/2)
    distance=np.maximum((abs(rel@right)+r[...,0])/(h*width/height),(abs(rel@up)+r[...,0])/h)
    camera.distance=float((distance+r[...,0]-rel@fwd).max()*1.06)
    return camera
