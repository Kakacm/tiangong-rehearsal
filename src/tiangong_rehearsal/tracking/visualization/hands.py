"""Render actual recorded Revo2 hinges in a common wrist view for all three tracks."""
import argparse
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from .policy import Clip
from .render import font
from ..reference import atomic_json


def render(capture, out, indices=None):
    out.mkdir(parents=True, exist_ok=True)
    width, height = 300, 220
    size = (3*width, 2*height+100)
    regular, title = font(18), font(22)
    with np.load(capture) as z:
        n = len(json.loads(str(z["metadata"]))["heldout"])
    final = out/"hands_0p2x.mp4"
    tmp = final.with_suffix(".part.mp4")
    args = ["ffmpeg","-nostdin","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
            "-s",f"{size[0]}x{size[1]}","-r","10","-i","pipe:0","-an","-c:v","libx264","-crf","17",
            "-threads","2","-filter_threads","1","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    clips = []
    with subprocess.Popen(args,stdin=subprocess.PIPE) as writer:
        for ordinal,idx in enumerate(range(n) if indices is None else indices):
            clip=Clip(capture,idx)
            shared=clip.alive.all(1)
            shown=np.flatnonzero(shared & clip.visible[1:].all(1))
            if not len(shown):shown=np.flatnonzero(shared)
            thumbnail=1+shown[len(shown)//2] if len(shown) else 1
            m,d=clip.model,clip.data
            original=m.geom_group.copy()
            geom_groups=[]
            wrist=[]
            cams=[]
            for hand,side in enumerate(("left","right")):
                ids=[i for i,b in enumerate(m.geom_bodyid) if m.body(b).name.startswith(side+"_")]
                group=np.full(m.ngeom,5,dtype=original.dtype)
                group[ids]=original[ids]
                geom_groups.append(group)
                wrist.append(m.body("wrist_roll_"+side[0]+"_link").id)
                cam=mj.MjvCamera()
                cam.lookat[:]=[.004,(-1 if hand==0 else 1)*.017,-.122]
                cam.distance=.285
                cam.azimuth=65 if hand==0 else -65
                cam.elevation=-7
                cams.append(cam)
            with mj.Renderer(m,height,width) as renderer:
                for t in range(1,clip.n+1):
                    page=Image.new("RGB",size,(25,31,39)); draw=ImageDraw.Draw(page)
                    draw.text((12,4),f"{idx+1:02d}   {clip.held['vendor']}    {t*clip.dt:.2f} 秒",font=title,fill="white")
                    draw.text((size[0]-12,7),"双腕坐标系    0.2×",font=regular,fill="#c7d1db",anchor="ra")
                    for tr,label in enumerate(("Retarget 参考手","天工编码器","人侧编码器")):
                        draw.text((width*tr+width/2,39),label,font=regular,fill="#f2f4f6",anchor="ma")
                        for h,side in enumerate(("左手","右手")):
                            x,y=width*tr,66+height*h
                            if tr and not clip.alive[t-1,tr-1]:
                                draw.text((x+width/2,y+height/2),"已提前终止",font=regular,fill="#f1ba77",anchor="mm")
                                continue
                            clip.set_pose(t,tr)
                            root=d.qpos.copy()
                            rp,wr=d.xpos[wrist[h]].copy(),d.xmat[wrist[h]].reshape(3,3).copy()
                            root[:3]=wr.T@(root[:3]-rp)
                            root[3:7]=(Rotation.from_matrix(wr.T)*Rotation.from_quat(root[[4,5,6,3]])).as_quat()[[3,0,1,2]]
                            d.qpos[:]=root
                            mj.mj_forward(m,d)
                            m.geom_group[:]=geom_groups[h]
                            renderer.update_scene(d,camera=cams[h],scene_option=clip.options)
                            page.paste(Image.fromarray(renderer.render()),(x,y))
                            draw.text((x+8,y+6),side,font=regular,fill="#93e6ec",stroke_width=1,stroke_fill="#223037")
                            if not clip.visible[t,h]:
                                draw.text((x+width-5,y+6),"遮挡侧参考",font=regular,fill="#f1ba77",anchor="ra",
                                          stroke_width=1,stroke_fill="#222222")
                    draw.text((12,size[1]-30),"每列使用相同的腕部视角和比例，保留实测远端关节。",font=regular,fill="#c7d1db")
                    writer.stdin.write(page.tobytes())
                    if ordinal==0 and t==thumbnail:
                        page.save(out/"hands.jpg",quality=94)
            clips.append(dict(source=clip.held["source"],archive=clip.held["archive"],steps=clip.n,
                              max_render_fk_mm=clip.fk_error_mm))
        writer.stdin.close()
        if writer.wait(): raise RuntimeError("ffmpeg hand close-up failed")
    tmp.replace(final)
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",str(final)]))["streams"][0]
    if int(probe["nb_frames"])!=sum(x["steps"] for x in clips):
        raise ValueError("Frame count differs from physical capture")
    atomic_json(out/"render.json",dict(width=size[0],height=size[1],frames=int(probe["nb_frames"]),
                speed=.2,clips=clips,checkpoint=clip.checkpoint_sha))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--capture",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--clips",type=int,nargs="+")
    args=p.parse_args()
    render(args.capture,args.out,args.clips)
