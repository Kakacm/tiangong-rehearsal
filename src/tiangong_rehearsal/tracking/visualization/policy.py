"""Local MuJoCo playback of recorded 43-drive closed-loop poses and synchronized head video."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from ..asset import DATA, RUNS, TIPS, sha
from .render import fit_view, font, read_rgb
from ..reference import atomic_json


OUT = RUNS / "server_continuous_01/h20-final/visualization"
W, H = 600, 352
HEADER, LABEL, FOOT = 44, 36, 36
SIZE = (2*W, HEADER+2*(H+LABEL)+FOOT)
GOLD = np.array([1., .62, .08, 1.])
TEAL = np.array([.05, .85, .79, 1.])
GRID = np.array([.42, .52, .55, 1.])
EYE = np.eye(3).ravel()


def line(scene, a, b, color, width):
    geom = scene.geoms[scene.ngeom]
    kind = mj.mjtGeom.mjGEOM_CAPSULE
    mj.mjv_initGeom(geom,kind,np.zeros(3),a,EYE,color)
    mj.mjv_connector(geom,kind,width,a,b)
    scene.ngeom += 1


def dot(scene, p, color, radius):
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_SPHERE,np.full(3,radius),p,EYE,color)
    scene.ngeom += 1


@lru_cache(maxsize=None)
def cached_sha(path):
    return sha(path)


MODELS = {}


def load_model(xml, digest):
    if digest not in MODELS:
        MODELS[digest] = mj.MjModel.from_xml_path(str(xml))
    return MODELS[digest]


class Clip:
    def __init__(self, capture, index):
        self.index = index
        with np.load(capture) as z:
            metadata = json.loads(str(z["metadata"]))
            if not 0 <= index < len(metadata["heldout"]):
                raise ValueError(f"Choose a clip from 1 to {len(metadata['heldout'])}")
            self.held = metadata["heldout"][index]
            self.tracks = metadata.get("order",["reference","robot","human"])
            self.completed = [metadata["metrics"][b]["episodes"][index]["finished"] for b in self.tracks[1:]]
            self.asset_sha = metadata["asset_sha256"]
            self.checkpoint_sha = metadata["checkpoint_sha256"]
            self.clock = z["timestamp_ns"][:,index]
            self.visible = z["visible"][:,index]
            self.alive = z["alive"][:,:,index]
            self.tip_mm = z["tip_mm"][:,:,index]
            self.cam = z["camera_center"][:,:,index]
            self.rotation = z["camera_rotation"][:,:,index]
            self.tips = z["tip_camera"][:,:,index]
            raw_q = z["qpos"][:,:,index]
        self.n = len(self.clock)-1
        self.dt = metadata["clock_ns"]*1e-9
        if np.any(np.diff(self.clock)!=metadata["clock_ns"]):
            raise ValueError("Discontinuous physical replay")
        self.stem = f"{index+1:02d}_{self.held['vendor']}_{self.held['source'][-8:]}"
        archive = DATA / self.held["archive"]
        if cached_sha(archive)!=self.held["sha256"]:
            raise ValueError(f"Source fingerprint mismatch for {archive}")
        xml = archive.parent/"robot_head.xml"
        self.xml_sha = cached_sha(xml)
        with np.load(archive) as z:
            if str(z["model_xml_sha256"])!=self.xml_sha:
                raise ValueError("Visual model differs from retarget")
            sl = slice(self.held["start"],self.held["stop"])
            ns = z["timestamp_ns"][sl]
            if self.clock[0]<ns[0] or self.clock[-1]>ns[-1]:
                raise ValueError("Control clock outside the source segment")
            hi = np.searchsorted(ns,self.clock)
            lo = np.maximum(0,hi-1)
            ix = np.where(self.clock-ns[lo]<=ns[hi]-self.clock,lo,hi)
            self.pts = z["head_video_pts"][sl][ix]
            self.source_frames = z["frame_index"][sl][ix]
            self.clock_error_ms = float(np.abs(self.clock-ns[ix]).max()*1e-6)
        self.model = m = load_model(xml,self.xml_sha)
        names = metadata["hinge_names"]
        order = [*range(7),*[7+names.index(m.joint(j).name) for j in range(1,m.njnt)]]
        if sorted(order)!=list(range(raw_q.shape[-1])):
            raise ValueError("Different joints in render and physical robots")
        self.q = raw_q[:,:,order]
        self.data = mj.MjData(m)
        self.camera_id = m.body("camera_head_link").id
        self.tip_ids = [m.site(n).id for n in TIPS]
        self.floor_z = float(m.geom("retarget_support_floor").pos[2])+.002
        self.origin = self.q[0,0,:2]
        m.vis.global_.offwidth = max(W,m.vis.global_.offwidth)
        m.vis.global_.offheight = max(H,m.vis.global_.offheight)
        m.vis.quality.offsamples = 2
        m.vis.headlight.ambient[:] = [.47,.48,.49]
        m.vis.headlight.diffuse[:] = [.72,.72,.72]
        self.options = mj.MjvOption()
        self.options.geomgroup[:] = 0
        self.options.geomgroup[[0,2]] = 1
        self.options.sitegroup[:] = 0
        poses = self.q.reshape(-1,m.nq)
        self.view = fit_view(m,poses[::max(1,len(poses)//600)],W,H,azimuth=145,elevation=-10)
        self.fk_error_mm = 0.

    def set_pose(self, t, track):
        self.data.qpos[:] = self.q[t,track]
        mj.mj_kinematics(self.model,self.data)
        c = self.data.xpos[self.camera_id]
        r = self.data.xmat[self.camera_id].reshape(3,3)
        local = ((self.data.site_xpos[self.tip_ids]-c)@r).reshape(2,2,3)
        error = max(np.linalg.norm(c-self.cam[t,track]),
                    np.linalg.norm(local-self.tips[t,track],axis=-1).max())*1000
        if error>.05 or np.max(np.abs(r-self.rotation[t,track]))>1e-5:
            raise ValueError(f"Rendered camera or fingertips disagree with recorded FK at {t}, track {track}")
        self.fk_error_mm = max(self.fk_error_mm,float(error))

    def decorate(self, scene, t, track):
        x,y = self.origin
        z = self.floor_z
        for d in np.arange(-5,6)*.1:
            line(scene,[x+d,y-.5,z],[x+d,y+.5,z],GRID,.0014)
            line(scene,[x-.5,y+d,z],[x+.5,y+d,z],GRID,.0014)
        c, r = self.cam[t,track], self.rotation[t,track]
        for hand in np.flatnonzero(self.visible[t]):
            for goal,actual in zip(self.tips[t,0,hand],self.tips[t,track,hand]):
                g, a = c+r@goal, c+r@actual
                for axis in r[:,:2].T:
                    line(scene,g-.013*axis,g+.013*axis,GOLD,.0025)
                if track:
                    if np.linalg.norm(g-a)>.001:
                        line(scene,g,a,GOLD,.002)
                    dot(scene,a,TEAL,.008)

    def source_images(self):
        rows = json.loads((DATA/"training.json").read_bytes())["episodes"]
        source = next(row for row in rows if (Path(row["report"]).parent/row["archive"]).as_posix()==self.held["archive"])
        if source["source_id"]!=self.held["source"] or source["split"]!=self.held["split"]:
            raise ValueError("Head-camera source differs from evaluation manifest")
        if not Path(source["head_video"]).exists():
            print(f"Head video unavailable, rendering without it: {source['head_video']}",flush=True)
            return None
        return read_rgb(source["head_video"],self.pts[1:],source["video_time_base"],W,H)


def render_clip(job):
    capture, index = job
    clip = Clip(capture,index)
    images = clip.source_images()
    base = Image.new("RGB",SIZE,(19,28,34))
    draw = ImageDraw.Draw(base)
    body, title = font(17), font(21)
    draw.text((14,4),"天工 43 路闭环跟踪",font=title,fill="white")
    if images is None:
        draw.text((W//2,HEADER+LABEL+H//2),"头部视频不可用",font=title,anchor="mm",fill=(120,138,148))
    names = {"robot":"天工编码器 · 实际执行","human":"人侧编码器 · 实际执行"}
    for n,label in enumerate(("Human-1M 头部相机","天工 retarget 参考",*(names[t] for t in clip.tracks[1:]))):
        draw.text((W*(n%2)+14,HEADER+(n//2)*(H+LABEL)+3),label,font=body,fill="white")
    bottom = SIZE[1]-FOOT
    draw.text((14,bottom+4),"十字  参考指尖",font=body,fill=(255,179,68))
    draw.text((158,bottom+4),"圆点  执行指尖",font=body,fill=(83,220,208))
    draw.text((310,bottom+4),"连线为相机系误差     地面每格 10 cm",font=body,fill=(203,213,221))
    out = capture.parent/(clip.stem+".mp4")
    tmp = out.with_suffix(".part.mp4")
    rate = 10
    cmd = ["ffmpeg","-nostdin","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-video_size",
           f"{SIZE[0]}x{SIZE[1]}","-framerate",str(rate),"-i","pipe:0","-an","-c:v","libx264",
           "-preset","veryfast","-crf","18","-threads","2","-filter_threads","1","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    with mj.Renderer(clip.model,H,W) as renderer, subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        try:
            for t in range(1,clip.n+1):
                frame = base.copy()
                draw = ImageDraw.Draw(frame)
                draw.text((SIZE[0]-15,7),f"{clip.stem.replace('_','  /  ')}      仿真 {t*clip.dt:.2f} / {clip.n*clip.dt:.2f} s",
                          font=body,anchor="ra",fill=(220,228,233))
                draw.text((SIZE[0]-14,bottom+4),f"源帧 {clip.source_frames[t]}     控制步 {t}/{clip.n}",
                          font=body,anchor="ra",fill=(203,213,221))
                if images is not None:
                    frame.paste(Image.fromarray(images[t-1]),(0,HEADER+LABEL))
                for track in range(len(clip.tracks)):
                    tile = track+1
                    x,y = W*(tile%2),HEADER+(tile//2)*(H+LABEL)
                    clip.set_pose(t,track)
                    renderer.update_scene(clip.data,camera=clip.view,scene_option=clip.options)
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = False
                    clip.decorate(renderer.scene,t,track)
                    frame.paste(Image.fromarray(renderer.render()),(x,y+LABEL))
                    if track:
                        e = clip.tip_mm[t-1,track-1]
                        tip = f"{np.nanmax(e):.0f} mm" if np.isfinite(e).any() else "—"
                        drift = np.linalg.norm(clip.q[t,track,:2]-clip.q[0,track,:2])*1000
                        value = f"指尖最大 {tip}    骨盆 XY {drift:.0f} mm" if clip.alive[t-1,track-1] else "终止后"
                        draw.text((x+W-12,y+5),value,font=body,anchor="ra",fill=(188,211,216))
                proc.stdin.write(frame.tobytes())
                if t==clip.n//2:
                    frame.save(capture.parent/(clip.stem+".jpg"),quality=91)
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"Encoding failed for {out}")
    tmp.replace(out)
    info=dict(file=out.name,poster=clip.stem+".jpg",source=clip.held["source"],vendor=clip.held["vendor"],
              source_frames=[int(clip.source_frames[1]),int(clip.source_frames[-1])],physical_steps=clip.n,
              video_fps=rate,physics_hz=round(1/clip.dt),source_clock_max_ms=clip.clock_error_ms,
              rendered_fk_max_error_mm=clip.fk_error_mm,completed=clip.completed,
              pts_first=int(clip.pts[1]),pts_last=int(clip.pts[-1]),sha256=sha(out))
    print(out.name,flush=True)
    return info


def playlist(path, roles=None, order="file"):
    """Every clip in a capture file, or in all capture files below a folder, as (capture, index, summary)."""
    files = [path] if path.is_file() else sorted(path.rglob("*.npz"))
    items = []
    for capture in files:
        with np.load(capture) as z:
            if "metadata" not in z.files:
                continue
            meta = json.loads(str(z["metadata"]))
        tracks = meta.get("order",["reference","robot","human"])
        for i,held in enumerate(meta["heldout"]):
            role = held.get("role","heldout")
            if roles and role not in roles:
                continue
            episode = meta["metrics"][tracks[1]]["episodes"][i]
            items.append(dict(capture=capture,index=i,role=role,finished=episode["finished"],
                              tip=episode.get("tip_p95_mm"),drift=episode.get("xy_drift_p95_mm")))
    worst = lambda name: lambda item: -(item[name] if item[name] is not None and np.isfinite(item[name]) else -np.inf)
    if order=="tip":
        items.sort(key=worst("tip"))
    elif order=="drift":
        items.sort(key=worst("drift"))
    elif order=="fall":
        items.sort(key=lambda item: (item["finished"],worst("tip")(item)))
    if not items:
        raise ValueError(f"No captured clips under {path}")
    return items


def render_all(capture,jobs):
    with np.load(capture) as z:
        meta = json.loads(str(z["metadata"]))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        clips = list(pool.map(render_clip,[(capture,i) for i in range(len(meta["heldout"]))]))
    out = capture.parent
    playlist = "ffconcat version 1.0\n"+"".join(f"file '{c['file']}'\n" for c in clips)
    concat_file = out/"clips.ffconcat"
    concat_file.write_text(playlist)
    combined = out/"heldout_0p2x.mp4"
    tmp = combined.with_suffix(".part.mp4")
    subprocess.run(["ffmpeg","-nostdin","-v","error","-y","-f","concat","-safe","1","-i",str(concat_file),
                    "-c","copy","-movflags","+faststart",str(tmp)],check=True)
    tmp.replace(combined)
    atomic_json(out/"manifest.json",dict(checkpoint_sha256=meta["checkpoint_sha256"],trajectory_sha256=sha(capture),
                                        overview=combined.name,clips=clips))
    from .page import write_page
    write_page(out,clips)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--capture",type=Path,default=OUT/"rollouts.npz",help="Capture file; view also accepts a folder of them")
    sub=p.add_subparsers(dest="mode",required=True)
    render=sub.add_parser("render")
    render.add_argument("--jobs",type=int,default=4)
    view=sub.add_parser("view")
    view.add_argument("--clip",type=int,default=1,help="One-based position in the playlist to start from")
    view.add_argument("--roles",nargs="+",help="Only clips of these corpus roles")
    view.add_argument("--sort",choices=("file","tip","drift","fall"),default="file",
                      help="Playlist order: as stored, worst fingertip P95, worst drift P95, or falls first")
    args=p.parse_args()
    if args.mode=="render":
        render_all(args.capture.resolve(),args.jobs)
    else:
        from .viewer import view_clips
        items = playlist(args.capture,args.roles,args.sort)
        print(f"{len(items)} clips in the playlist",flush=True)
        view_clips(items,args.clip-1)
