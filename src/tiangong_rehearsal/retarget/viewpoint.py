"""Compare egocentric fingertip directions on a shared angular scale and the original video clock."""
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .head import camera_path, fingertip_view, recorded_camera
from .inputs import aligned_qpos, load_points
from .pipeline import Rig
from .preview import physical_xml, visible_robot


def _load_replay(folder):
    report = json.loads((folder/"report.json").read_text())
    target = load_points(folder/"targets.npz")
    rig = Rig.from_report(report)
    if (report["primary_method"] != "groot2" or target.fingerprint() != report["targets_sha256"]
            or rig.model_hash != report["model_xml_sha256"]):
        raise ValueError("view comparison needs the evaluated groot2 model and targets")
    path = aligned_qpos(folder/"groot2.npz", target, rig.model)
    source, _, _ = recorded_camera(target)
    return target, rig, path, source, camera_path(rig, path)


def render_optical_pose(renderer, rig, data, camera, options):
    import mujoco as mj
    renderer.update_scene(data, scene_option=options)
    scene = renderer.scene
    scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
    for eye in scene.camera:
        eye.pos[:] = camera[:3,3]
        eye.forward[:] = camera[:3,2]
        eye.up[:] = -camera[:3,1]
        half_height = eye.frustum_near*np.tan(np.deg2rad(50.))
        eye.frustum_bottom, eye.frustum_top, eye.frustum_center = -half_height, half_height, 0.
    for limb, color in zip(rig.limbs, ([.22,.88,.92,1.], [1.,.58,.18,1.])):
        for site in limb.tips[:2]:
            geom = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_SPHERE, np.full(3,.006), data.site_xpos[site],
                            np.eye(3).ravel(), np.asarray(color))
            scene.ngeom += 1
    return Image.fromarray(renderer.render())


def render_viewpoint(folder, output, baseline_folder=None, *, simulated=False):
    target, rig, path, source_pose, robot_pose = _load_replay(folder)
    human, robot = fingertip_view(rig, target, path, robot_pose, source_pose)
    panels = [("Head and hands", robot)]
    if baseline_folder is not None:
        old, old_rig, old_q, old_source, old_camera = _load_replay(baseline_folder)
        source, previous = fingertip_view(old_rig, old, old_q, old_camera, old_source)
        if (physical_xml(rig.path, relative_to_support=True) != physical_xml(old_rig.path, relative_to_support=True)
                or old.source_id != target.source_id
                or not np.array_equal(old.frame_index, target.frame_index)
                or not np.array_equal(old.timestamp_ns, target.timestamp_ns)
                or not np.array_equal(old.valid, target.valid)
                or not np.allclose(human, source, atol=1e-8, equal_nan=True)):
            raise ValueError("view comparison needs the same robot, frames and observed camera-relative hand rays")
        panels.insert(0, ("Previous retarget", previous))
    if simulated:
        panels = [("Recorded camera pose", source_pose), ("Robot head camera pose", robot_pose)]
    video = target.metadata.get("head_video")
    clock = (target.timestamp_ns-target.timestamp_ns[0])*1e-9
    fps = target.metadata["fps"]
    ticks = np.arange(0., clock[-1]+0.5/fps, 1/fps)
    frames = np.searchsorted((clock[:-1]+clock[1:])*0.5, ticks)
    w, h, top, bottom = 480, 300, 43, 65
    width, height = w*(len(panels)+int(bool(video))), top+h+bottom
    title = ImageFont.truetype("DejaVuSans.ttf", 19)
    font = ImageFont.truetype("DejaVuSans.ttf", 13)
    sheet = Image.new("RGB", (width, height), (18, 26, 32))
    layout = ImageDraw.Draw(sheet)
    if video:
        layout.text((12, 10), "Human-1M  /  head camera", font=title)
    colors = [(88, 227, 228), (255, 185, 98)]
    for i, (label, _) in enumerate(panels, int(bool(video))):
        x = i*w
        if simulated:
            layout.text((x+12, 10), label+"  /  simulation", font=title)
            layout.text((x+12,top+h+6), "Same robot and virtual lens  /  100 deg vertical field of view", font=font)
            layout.text((x+12,top+h+28), "Left fingertips", font=font, fill=colors[0])
            layout.text((x+114,top+h+28), "Right fingertips", font=font, fill=colors[1])
            continue
        layout.text((x+12, 10), label+"  /  fingertip directions", font=title)
        for angle in (-60,-30,0,30,60):
            u = x+w/2+angle*3
            layout.line((u, top+8, u, top+h-8), fill=(68, 82, 90))
            layout.text((u+3, top+4), str(angle), font=font, fill=(151, 167, 173))
        for angle in (-30,0,30):
            v = top+h/2+angle*3
            layout.line((x+8, v, x+w-8, v), fill=(68, 82, 90))
            layout.text((x+8, v+2), str(angle), font=font, fill=(151, 167, 173))
        layout.text((x+14, top+h+5), "Open = human     Filled = robot     Circle = thumb     Square = index", font=font)
        layout.text((x+14, top+h+27), "Left hand", font=font, fill=colors[0])
        layout.text((x+89, top+h+27), "Right hand", font=font, fill=colors[1])
    def angles(ray):
        x, y, z = np.moveaxis(ray, -1, 0)
        return np.rad2deg(np.stack((np.arctan2(x,z), np.arctan2(y, np.hypot(x,z))), axis=-1))
    human_xy = angles(human)
    coordinates = [] if simulated else [angles(rays) for _, rays in panels]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name("."+output.stem+".rendering.mp4")
    try:
        with ExitStack() as stack:
            if simulated:
                import mujoco as mj
                renderer = stack.enter_context(mj.Renderer(rig.model, height=h, width=w))
                data = rig.data()
                options = visible_robot(rig.model)
                rig.model.vis.headlight.ambient[:] = 0.55
                rig.model.vis.headlight.diffuse[:] = 0.75
            if video:
                decode = ["ffmpeg","-v","error","-threads","2","-ss",str(video["start_s"]),"-i",video["path"],
                          "-frames:v",str(len(frames)),"-vf",f"fps={fps},scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2",
                          "-pix_fmt","rgb24","-threads","1","-f","rawvideo","pipe:1"]
                decoder = stack.enter_context(subprocess.Popen(decode, stdout=subprocess.PIPE))
            encode = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{width}x{height}",
                      "-r",str(fps),"-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","19",
                      "-pix_fmt","yuv420p","-movflags","+faststart",str(pending)]
            writer = stack.enter_context(subprocess.Popen(encode, stdin=subprocess.PIPE))
            for t in frames:
                canvas = sheet.copy()
                draw = ImageDraw.Draw(canvas)
                if video:
                    buf = decoder.stdout.read(w*h*3)
                    if len(buf) != w*h*3:
                        raise ValueError(f"source video ends before frame {target.frame_index[t]}")
                    canvas.paste(Image.frombytes("RGB", (w,h), buf), (0,top))
                    draw.text((12,top+h+6), f"Frame {target.frame_index[t]}     {clock[t]:.2f} s", font=title)
                if simulated:
                    data.qpos[:] = path[t]
                    mj.mj_forward(rig.model, data)
                    for col, (_, poses) in enumerate(panels, int(bool(video))):
                        if np.isfinite(poses[t]).all():
                            canvas.paste(render_optical_pose(renderer, rig, data, poses[t], options), (col*w,top))
                        else:
                            draw.text((col*w+12, top+h//2), "Camera pose unobserved", font=title)
                for i, coords in enumerate(coordinates):
                    left = (i+int(bool(video)))*w
                    center = np.array([left+w/2, top+h/2])
                    for side, tip in np.ndindex(2,2):
                        a, b = human_xy[t,side,tip], coords[t,side,tip]
                        if not np.isfinite([a,b]).all():
                            continue
                        a, b = center+3*a, center+3*b
                        if any(p[0]<left+8 or p[0]>left+w-8 or p[1]<top+8 or p[1]>top+h-8 for p in (a,b)):
                            continue
                        color = colors[side]
                        draw.line([tuple(a),tuple(b)], fill=color, width=2)
                        shape = draw.ellipse if tip == 0 else draw.rectangle
                        shape([tuple(a-7),tuple(a+7)], outline=color, width=2)
                        shape([tuple(b-3),tuple(b+3)], fill=color)
                    dot = np.sum(human[t]*panels[i][1][t], axis=-1)
                    err = np.rad2deg(np.arccos(np.clip(dot[np.isfinite(dot)], -1, 1)))
                    text = f"Mean ray error  {err.mean():.1f} deg" if len(err) else "Hands unobserved"
                    draw.text((left+211, top+h+27), text, font=font)
                writer.stdin.write(canvas.tobytes())
            writer.stdin.close()
            if writer.wait() or (video and decoder.wait()):
                raise RuntimeError("ffmpeg failed to render the viewpoint comparison")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
