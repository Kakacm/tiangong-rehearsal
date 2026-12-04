"""Render the input camera and both anchor choices on the same clock."""
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .inputs import aligned_qpos, load_points
from .pipeline import Rig
from .support import FLOOR, LIFT_FIELD


def mark(scene, point, actual):
    color = np.array([1.0, 0.65, 0.13, 1.0])
    for axis in np.eye(3):
        g = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), point, np.eye(3).ravel(), color)
        mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, 0.0017, point-0.012*axis, point+0.012*axis)
        scene.ngeom += 1
    g = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_SPHERE, np.array([0.005, 0, 0]),
                    actual, np.eye(3).ravel(), np.array([0.2, 0.88, 0.90, 1.0]))
    scene.ngeom += 1


def mark_ray(scene, origin, forward, color):
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_ARROW, np.zeros(3), origin, np.eye(3).ravel(), np.array(color))
    mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_ARROW, 0.005, origin, origin+0.30*forward)
    scene.ngeom += 1


def physical_xml(path, *, relative_to_support=False):
    xml = ET.parse(path)
    compiler = xml.find("compiler")
    for key in ("meshdir", "texturedir", "assetdir"):
        if compiler is not None and key in compiler.attrib:
            compiler.set(key, str((Path(path).parent/compiler.get(key)).resolve()))
    if relative_to_support:
        # The viewpoint comparison replays two independent models. Only their
        # declared support heights may differ; the entire robot must still match.
        world, custom = xml.find("worldbody"), xml.find("custom")
        field = custom.find(f"numeric[@name='{LIFT_FIELD}']") if custom is not None else None
        lift = 0.
        if field is not None:
            lift = float(field.get("data"))
            custom.remove(field)
            if not len(custom) and not custom.attrib:
                xml.getroot().remove(custom)
            floor = world.find(f"geom[@name='{FLOOR}']")
            if floor is not None:
                world.remove(floor)
        for body in world.findall("body"):
            if body.find("*[@name='floating_base']") is not None:
                pos = np.fromstring(body.get("pos", "0 0 0"), sep=" ")
                pos[2] -= lift
                body.set("pos", " ".join(f"{x:.12f}" for x in pos))
                break
    return ET.tostring(xml.getroot())


def visible_robot(model):
    options = mj.MjvOption()
    options.geomgroup[:] = 0
    options.geomgroup[2] = 1
    options.sitegroup[:] = 0
    floor = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, FLOOR)
    if floor >= 0:
        model.geom_group[floor] = 2
    return options


def render(folder, output, backend=None, baseline_folder=None):
    report = json.loads((folder / "report.json").read_text())
    target = load_points(folder / "targets.npz")
    rig = Rig.from_report(report)
    if rig.model_hash != report["model_xml_sha256"]:
        raise ValueError("model differs from the evaluated trajectory")
    if target.fingerprint() != report["targets_sha256"]:
        raise ValueError("targets differ from the evaluated trajectory")
    if backend is None:
        backend = "groot2" if report["primary_method"] == "groot2" else ("posture" if baseline_folder else "dex")
    if backend == "groot2":
        path = aligned_qpos(folder/"groot2.npz", target, rig.model)
        paths, labels = [path], ["Tiangong 3 hand-first IK"]
        if baseline_folder is not None:
            old = json.loads((baseline_folder/"report.json").read_text())
            if (old["targets_sha256"] != target.fingerprint() or old["primary_method"] != "groot2"
                    or physical_xml(old["model"]) != physical_xml(rig.path)):
                raise ValueError("temporal comparison requires identical robot geometry and original targets")
            paths.insert(0, aligned_qpos(baseline_folder/"groot2.npz", target, rig.model))
            labels = ["Previous IK", "Temporal IK"]
        render_trajectories(rig, [target]*len(paths), paths, labels, output, "fingertips", full_rate=True)
        return
    folders, targets = [folder, folder], [target, target]
    if backend == "posture":
        first = report
        if baseline_folder is not None:
            first = json.loads((baseline_folder / "report.json").read_text())
            other = load_points(baseline_folder / "targets.npz")
            if (first["model_xml_sha256"] != rig.model_hash or first["targets_sha256"] != other.fingerprint()
                    or other.source_id != target.source_id or not np.array_equal(other.frame_index, target.frame_index)
                    or not np.array_equal(other.timestamp_ns, target.timestamp_ns)):
                raise ValueError("baseline must share the robot model, episode, frames and clock")
            folders[0], targets[0] = baseline_folder, other
        baseline = first["primary_method"] if baseline_folder else (
            "fingertips_waist" if "fingertips_waist" in first["methods"] else "fingertips")
        methods = [baseline, "arm_hand"]
        labels = ["Previous retarget" if baseline_folder else "Fingertip IK", "Arm and hand retarget"]
    elif backend == "waist":
        methods = ["fingertips", "fingertips_waist"]
        labels = ["Fixed waist", "Yaw and pitch allowed"]
    elif backend == "fingertips":
        baseline = "dex_index" if "dex_index" in report["methods"] else "index"
        methods = [baseline, "fingertips"]
        labels = ["SEW index anchor" if baseline == "dex_index" else "DLS index anchor", "Two-fingertip refinement"]
    else:
        prefix = "dex_" if backend == "dex" else ""
        methods = [prefix+"wrist", prefix+"index"]
        labels = ["Wrist anchor", "Index fingertip anchor"]
    paths = [aligned_qpos(run_folder / (name+".npz"), observations, rig.model)
             for run_folder, name, observations in zip(folders, methods, targets)]
    render_trajectories(rig, targets, paths, labels, output, backend)


def render_trajectories(rig, targets, paths, labels, output, backend, head_goals=None, *, full_rate=False):
    target = targets[-1]
    w, h, header = 400, 352, 46
    footer = {"waist": 80, "fingertips": 58, "posture": 80, "head": 80}.get(backend, 40)
    video = target.metadata.get("head_video")
    panels = len(paths) + int(video is not None)
    title_font = ImageFont.truetype("DejaVuSans.ttf", 19)
    label_font = ImageFont.truetype("DejaVuSans.ttf", 15)
    seconds = (target.timestamp_ns-target.timestamp_ns[0])*1e-9
    fps = min(15.0, 1.0/np.median(np.diff(seconds))) if len(seconds) > 1 else 15.0
    if full_rate and len(seconds) > 1:
        fps = target.metadata.get("fps", 1.0/np.median(np.diff(seconds)))
    sample_times = np.arange(0, seconds[-1]+0.5/fps, 1/fps)
    indices = np.searchsorted((seconds[1:]+seconds[:-1])*0.5, sample_times)
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [0.11, 0, rig.world_from_head[2, 3]-0.25]
    camera.distance, camera.azimuth, camera.elevation = 1.36, 147, -10
    if backend == "posture":
        camera.lookat[:] = [0.17, 0.07, rig.world_from_head[2, 3]-0.30]
        camera.distance = 1.78
    elif backend == "head":
        camera.lookat[:] = [0.12, 0.02, rig.world_from_head[2, 3]-0.16]
        camera.distance, camera.azimuth = 1.42, 110
        neck_cols = [rig.model.joint(n).qposadr.item() for n in ("head_yaw_joint", "head_pitch_joint")]
    options = visible_robot(rig.model)
    data = rig.data()
    rig.model.vis.headlight.ambient[:] = [0.48, 0.48, 0.48]
    rig.model.vis.headlight.diffuse[:] = [0.75, 0.75, 0.75]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name("."+output.stem+".rendering.mp4")
    try:
        with ExitStack() as stack:
            renderer = stack.enter_context(mj.Renderer(rig.model, height=h, width=w))
            decoder = None
            if video:
                proc = ["ffmpeg", "-v", "error", "-threads", "2", "-ss", str(video["start_s"]), "-i", video["path"],
                        "-t", str(video["end_s"]-video["start_s"]), "-an", "-vf",
                        f"fps={fps},scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2",
                        "-pix_fmt", "rgb24", "-threads", "1", "-f", "rawvideo", "pipe:1"]
                decoder = stack.enter_context(subprocess.Popen(proc, stdout=subprocess.PIPE))
            encode = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                      f"{w*panels}x{header+h+footer}", "-r", str(fps), "-i", "pipe:0", "-an",
                      "-c:v", "libx264", "-threads", "2", "-crf", "21", "-pix_fmt", "yuv420p",
                      "-movflags", "+faststart", str(pending)]
            writer = stack.enter_context(subprocess.Popen(encode, stdin=subprocess.PIPE))
            for frame, t in enumerate(indices):
                canvas = Image.new("RGB", (w*panels, header+h+footer), (20, 25, 29))
                draw = ImageDraw.Draw(canvas)
                if decoder:
                    rgb = decoder.stdout.read(w*h*3)
                    if len(rgb) == w*h*3:
                        canvas.paste(Image.frombytes("RGB", (w, h), rgb), (0, header))
                    draw.text((12, 12), "Human-1M head camera", font=title_font, fill="white")
                    draw.text((12, h+header+10), f"Frame {target.frame_index[t]}    {sample_times[frame]:.2f} s",
                              font=label_font, fill="white")
                    if backend in ("waist", "fingertips") and "workspace_offset_m" in target.metadata:
                        translation = " / ".join(f"{v:+.2f}" for v in target.metadata["workspace_offset_m"])
                        draw.text((12, h+header+31), f"Virtual task offset (m)   {translation}", font=label_font, fill="white")
                for col, q in enumerate(paths):
                    offset = w * (col + int(video is not None))
                    data.qpos[:] = q[t]
                    mj.mj_forward(rig.model, data)
                    renderer.update_scene(data, camera=camera, scene_option=options)
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                    if backend == "head":
                        optical = data.body("camera_head_link")
                        forward = optical.xmat.reshape(3, 3)[:, 2]
                        error = "--"
                        if np.isfinite(head_goals[t]).all():
                            mark_ray(renderer.scene, optical.xpos, head_goals[t], [1., 0.63, 0.08, 1.])
                            angle = np.rad2deg(np.arccos(np.clip(forward @ head_goals[t], -1., 1.)))
                            error = f"{angle:.1f} deg"
                        mark_ray(renderer.scene, optical.xpos, forward, [0.12, 0.88, 0.93, 1.])
                        canvas.paste(Image.fromarray(renderer.render()), (offset, header))
                        draw.text((offset+12, 12), labels[col], font=title_font, fill="white")
                        draw.text((offset+12, header+8), "Human camera", font=label_font, fill=(255, 185, 47))
                        draw.text((offset+135, header+8), "Robot camera", font=label_font, fill=(88, 228, 235))
                        yaw, pitch = np.rad2deg(q[t, neck_cols])
                        draw.text((offset+12, header+h+8), f"Neck yaw / pitch    {yaw:+.1f} / {pitch:+.1f} deg",
                                  font=label_font, fill="white")
                        waist = " / ".join(f"{x:+.1f}" for x in np.rad2deg(q[t, rig.waist_q]-rig.stance[rig.waist_q]))
                        draw.text((offset+12, header+h+30), f"Waist {' / '.join(rig.waist_axes)}    {waist} deg",
                                  font=label_font, fill="white")
                        draw.text((offset+12, header+h+52), f"Camera direction error    {error}", font=label_font, fill="white")
                        continue
                    distances = []
                    thumbs = []
                    wrists = []
                    observations = targets[col]
                    for s, limb in enumerate(rig.limbs):
                        if observations.valid[t, s]:
                            points = observations.points[t, s]
                            goal, actual = points[8], data.site_xpos[limb.tips[1]]
                            mark(renderer.scene, goal, actual)
                            distances.append(f"{np.linalg.norm(goal-actual)*1000:.2f}")
                            thumb = np.linalg.norm(data.site_xpos[limb.tips[0]]-points[4])*1000
                            thumbs.append(f"{thumb:.2f}")
                            wrists.append(f"{1000*np.linalg.norm(data.xpos[limb.base]-points[0]):.1f}")
                        else:
                            distances.append("--")
                            thumbs.append("--")
                            wrists.append("--")
                    canvas.paste(Image.fromarray(renderer.render()), (offset, header))
                    draw.text((offset+12, 12), labels[col], font=title_font, fill="white")
                    draw.text((offset+12, header+h+10), f"Index error L / R    {' / '.join(distances)} mm",
                              font=label_font, fill="white")
                    if backend in ("fingertips", "waist"):
                        draw.text((offset+12, header+h+31), f"Thumb error L / R    {' / '.join(thumbs)} mm",
                                  font=label_font, fill="white")
                    if backend == "waist":
                        waist = " / ".join(f"{x:+.1f}" for x in np.rad2deg(q[t, rig.waist_q]-rig.stance[rig.waist_q]))
                        draw.text((offset+12, header+h+52), f"Waist {' / '.join(rig.waist_axes)}    {waist} deg",
                                  font=label_font, fill="white")
                    if backend == "posture":
                        depths, _ = rig.clearance.contact_depths_mm(data)
                        draw.text((offset+12, header+h+31), f"Wrist error L / R    {' / '.join(wrists)} mm",
                                  font=label_font, fill="white")
                        draw.text((offset+12, header+h+52), f"Torso penetration L / R    {depths[0]:.1f} / {depths[1]:.1f} mm",
                                  font=label_font, fill="white")
                    draw.text((offset+12, header+8), "+ target", font=label_font, fill=(255, 185, 47))
                    draw.text((offset+94, header+8), "• robot", font=label_font, fill=(88, 228, 235))
                writer.stdin.write(canvas.tobytes())
            writer.stdin.close()
            if writer.wait() != 0:
                raise RuntimeError("ffmpeg video encoding failed")
            if decoder:
                # The renderer can finish one sampling tick before the camera stream ends.
                decoder.stdout.read()
                if decoder.wait() != 0:
                    raise RuntimeError("ffmpeg source video decode failed")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
