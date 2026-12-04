"""A diagnostic overlay on an untouched source stream, synchronized with a third-person FK replay."""
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import cv2
import mujoco as mj
import numpy as np

from .pipeline import Rig, WAIST_AXES
from .preview import visible_robot
from .segments import read_episode
from .v01 import file_hash
from .video_clock import container_ticks, episode_clock


def video_decode_command(path, ordinal, count, size=None):
    edges, num, den = container_ticks(str(path))
    if count < 1 or ordinal < 0 or ordinal+count >= len(edges):
        raise IndexError("video frames outside the container")
    pts = int(edges[ordinal])
    # Seek near the target keyframe, then start at the exact presentation tick.
    seek = max(edges[0]*num/den, pts*num/den-.5)
    filters = f"settb={num}/{den},trim=start_pts={pts}"
    if size is not None:
        filters += f",scale={size[0]}:{size[1]}"
    return ["ffmpeg","-v","error","-threads","2","-seek_timestamp","1","-ss",f"{seek:.9f}",
            "-copyts","-i",str(path),"-map","0:v:0","-vf",filters,"-frames:v",str(count),
            "-vsync","0","-pix_fmt","bgr24","-threads","1","-f","rawvideo","pipe:1"]


def projection(points, camera):
    k = camera.get("intrinsics")
    if k is None or len(k) < 4 or not np.isfinite(k[:4]).all() or min(k[:2]) <= 0:
        return None
    xy = np.full(points.shape[:-1]+(2,), np.nan)
    valid = np.isfinite(points).all(axis=-1) & (points[..., 2] > 1e-7)
    x = points[valid]
    xy[valid] = x[:, :2]/x[:, 2:]*k[:2]+k[2:4]
    return xy


def render_v01(folder, output):
    folder, output = Path(folder), Path(output)
    report = json.loads((folder/"segments.json").read_text())
    meta = report["source"]
    rec = read_episode(meta["shard"], meta["episode_index"])
    if rec.fingerprint() != report["input_sha256"]:
        raise ValueError("source changed since retargeting")
    video, n = meta["head_video"], len(rec.frame_index)
    fps = meta["fps"]
    source_h, source_w = video["shape"][:2]
    w, h = 640, 2*round(320*source_h/source_w)
    scale = np.array([w/source_w, h/source_h])
    human = projection(rec.hands[:, :, [4,8]], video)
    if human is not None:
        human[~rec.valid] = np.nan
    robot = np.full((n,2,2,2), np.nan)
    poses = {}
    usable = np.zeros(n, bool)
    excluded = np.full(n, "screened", dtype="U40")
    diagnostic = report.get("diagnostic_only", False)
    for row in (report["stance_rejected"] if diagnostic else report["rejected"]):
        a, b = np.searchsorted(rec.frame_index, [row["start_frame"], row["end_frame_exclusive"]])
        excluded[a:b] = row["reason"]
    for row in report["segments"]:
        path = folder/row["archive"]
        if file_hash(path) != row["archive_sha256"]:
            raise ValueError("trajectory fingerprint mismatch")
        with np.load(path, allow_pickle=False) as z:
            idx = np.searchsorted(rec.frame_index, z["frame_index"])
            np.testing.assert_array_equal(rec.timestamp_ns[idx], z["timestamp_ns"])
            if z["model_xml_sha256"].item() != report["model_sha256"]:
                raise ValueError("model fingerprint mismatch")
            poses.update(zip(idx, z["qpos"]))
            usable[idx] = z["diagnostic_frame_ok"] if diagnostic else z["robot_action_ok"]
            xy = projection(z["tips_robot_camera"], video)
            if xy is not None:
                xy[~z["hands_valid"]] = np.nan
                robot[idx] = xy
    colors = ((45,215,255),(255,160,55))  # BGR: human, robot
    footer = 54
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(suffix=".mp4", dir=output.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with ExitStack() as stack:
            if poses:
                rig = Rig(folder/report["model"], report["stance"], waist_axes=WAIST_AXES)
                if rig.model_hash != report["model_sha256"]:
                    raise ValueError("replay MJCF differs from the solve")
                model, data = rig.model, rig.data()
                model.vis.global_.offwidth = max(model.vis.global_.offwidth, w)
                model.vis.global_.offheight = max(model.vis.global_.offheight, h)
                model.vis.headlight.ambient[:] = .48
                view = mj.MjvCamera()
                view.lookat[:] = [.15, 0., 1.32]
                view.distance, view.azimuth, view.elevation = 1.16, 143, -11
                options = visible_robot(model)
                renderer = stack.enter_context(mj.Renderer(model, h, w))
            ordinal = episode_clock(meta, rec.frame_index[0]).first_ordinal
            decode = video_decode_command(video["path"], ordinal, n, (w,h))
            decoder = stack.enter_context(subprocess.Popen(decode, stdout=subprocess.PIPE))
            encode = ["ffmpeg","-v","error","-y","-f","rawvideo","-s",f"{2*w}x{h+footer}","-pix_fmt","bgr24",
                      "-r",str(fps),"-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","19",
                      "-pix_fmt","yuv420p","-movflags","+faststart",str(pending)]
            writer = stack.enter_context(subprocess.Popen(encode, stdin=subprocess.PIPE))
            for i, frame in enumerate(rec.frame_index):
                buf = decoder.stdout.read(h*w*3)
                if len(buf) != h*w*3:
                    raise ValueError(f"source video ends before frame {frame}")
                canvas = np.full((h+footer, 2*w,3), 28, np.uint8)
                left = canvas[:h, :w]
                left[:] = np.frombuffer(buf, np.uint8).reshape(h,w,3)
                if human is not None:
                    for coords, color, human_label in ((human[i], colors[0], True), (robot[i], colors[1], False)):
                        for xy in (coords*scale).reshape(-1,2):
                            if not np.isfinite(xy).all() or np.any(xy < 0) or np.any(xy >= [w,h]):
                                continue
                            point = tuple(np.rint(xy).astype(int))
                            if human_label:
                                cv2.circle(left, point, 6, (20,20,20), 4, cv2.LINE_AA)
                                cv2.circle(left, point, 6, color, 2, cv2.LINE_AA)
                            else:
                                cv2.drawMarker(left, point, (20,20,20), cv2.MARKER_CROSS, 10, 4, cv2.LINE_AA)
                                cv2.drawMarker(left, point, color, cv2.MARKER_CROSS, 10, 2, cv2.LINE_AA)
                if i in poses:
                    data.qpos[:] = poses[i]
                    mj.mj_forward(model, data)
                    renderer.update_scene(data, camera=view, scene_option=options)
                    canvas[:h, w:] = renderer.render()[..., ::-1]
                    label = "usable" if usable[i] else "masked"
                    if diagnostic:
                        label = "passes geometry" if usable[i] else "masked geometry"
                else:
                    label = "excluded / "+excluded[i]
                    cv2.putText(canvas, label, (w+55,h//2), cv2.FONT_HERSHEY_SIMPLEX,.75,(185,190,195),1,cv2.LINE_AA)
                stamp = (rec.timestamp_ns[i]-rec.timestamp_ns[0])*1e-9
                cv2.putText(canvas, f"Human-1M  |  ep {meta['episode_index']}  |  frame {frame}  {stamp:.2f}s",
                            (12,h+20), cv2.FONT_HERSHEY_SIMPLEX,.53,(245,245,245),1,cv2.LINE_AA)
                legend = "Human label (ring)     Robot FK (cross)" if human is not None else "Source intrinsics unavailable"
                cv2.putText(canvas, legend, (12,h+43), cv2.FONT_HERSHEY_SIMPLEX,.51,(215,215,215),1,cv2.LINE_AA)
                prefix = "Diagnostic only  |  " if diagnostic else "Tiangong 3 / Revo2  |  "
                cv2.putText(canvas, prefix+label, (w+12,h+25), cv2.FONT_HERSHEY_SIMPLEX,
                            .60,(230,230,230),1,cv2.LINE_AA)
                writer.stdin.write(canvas.tobytes())
            writer.stdin.close()
            if writer.wait() or decoder.wait():
                raise RuntimeError("ffmpeg failed to complete the synchronized preview")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
