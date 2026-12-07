"""Interactive local playback of captured physics, including a camera centered on the hands."""
from queue import SimpleQueue
import time

import glfw
import mujoco as mj
import mujoco.viewer
import numpy as np


def set_view(handle,clip,track,hands):
    cam = handle.cam
    if not hands:
        cam.lookat[:] = clip.view.lookat
        cam.azimuth,cam.elevation,cam.distance = clip.view.azimuth,clip.view.elevation,clip.view.distance
        return
    center,rotation = clip.cam[:,track],clip.rotation[:,track]
    points = []
    for side in (0,track):
        world = center[:,None,None]+np.einsum("tij,thfj->thfi",rotation,clip.tips[:,side])
        points.append(world[clip.visible].reshape(-1,3))
    xyz = np.concatenate(points)
    if len(xyz):
        lo,hi = xyz.min(0),xyz.max(0)
        cam.lookat[:] = (lo+hi)/2
        cam.distance = max(.48,1.65*np.linalg.norm(hi-lo))


def view_clip(clip):
    events = SimpleQueue()
    track, cursor = 1, float(clip.n//2)
    playing, hands, speed = False, False, .2
    previous = time.monotonic()
    shown = None
    with mj.viewer.launch_passive(clip.model,clip.data,key_callback=events.put,
                                  show_left_ui=False,show_right_ui=False) as viewer:
        with viewer.lock():
            set_view(viewer,clip,track,False)
        while viewer.is_running():
            now = time.monotonic()
            if playing:
                cursor = (cursor+(now-previous)*speed/clip.dt)%(clip.n+1)
            previous = now
            focus_changed = False
            while not events.empty():
                key = events.get()
                if key in (glfw.KEY_1,glfw.KEY_2,glfw.KEY_3):
                    track = min(key-glfw.KEY_1,len(clip.tracks)-1)
                    focus_changed |= hands
                elif key==glfw.KEY_SPACE:
                    playing = not playing
                elif key in (glfw.KEY_LEFT_BRACKET,glfw.KEY_RIGHT_BRACKET):
                    playing = False
                    cursor = max(0,min(clip.n,int(cursor)+(1 if key==glfw.KEY_RIGHT_BRACKET else -1)))
                elif key==glfw.KEY_H:
                    hands = not hands
                    focus_changed = True
                elif key==glfw.KEY_S:
                    speed = 1. if speed==.2 else .2
            frame = int(cursor)
            state = frame,track,playing,hands,speed
            if state!=shown or focus_changed:
                with viewer.lock():
                    if focus_changed:
                        set_view(viewer,clip,track,hands)
                    viewer.opt.geomgroup[:] = clip.options.geomgroup
                    viewer.opt.sitegroup[:] = 0
                    clip.set_pose(frame,track)
                    clip.data.time = frame*clip.dt
                    mj.mj_forward(clip.model,clip.data)
                    viewer.user_scn.ngeom = 0
                    clip.decorate(viewer.user_scn,frame,track)
                label = {"reference":"Retarget reference","robot":"Robot encoder","human":"Human encoder"}[clip.tracks[track]]
                viewer.set_texts((None,None,f"{clip.stem}  |  {label}\n"
                                  f"{frame*clip.dt:.2f} s   {speed:g}x   {'Playing' if playing else 'Paused'}\n"
                                  "Space: play/pause    [ / ]: step    H: hands    S: speed\n"
                                  "    ".join(f"{i+1}: {t}" for i,t in enumerate(clip.tracks))+"    Drag: rotate    Scroll: zoom",None))
                viewer.sync()
                if shown is None:
                    print(f"Local MuJoCo viewer ready: {clip.stem}, frame {frame}, track {label}",flush=True)
                shown = state
            time.sleep(.015 if playing else .05)
