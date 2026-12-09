"""Interactive local playback of captured physics, one clip after another, with a camera on the hands."""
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


NEXT = (glfw.KEY_PAGE_DOWN,glfw.KEY_EQUAL)
PREVIOUS = (glfw.KEY_PAGE_UP,glfw.KEY_MINUS)
LABELS = {"reference":"Retarget reference","robot":"Robot encoder","human":"Human encoder"}


def load(items, position, step):
    """The nearest loadable clip from `position` in the direction of `step`."""
    from .policy import Clip
    for attempt in range(len(items)):
        n = (position+attempt*step)%len(items)
        try:
            return Clip(items[n]["capture"],items[n]["index"]),n
        except (ValueError,FileNotFoundError) as error:
            print(f"Skipping {items[n]['capture'].name} clip {items[n]['index']+1}: {error}",flush=True)
    raise ValueError("No clip in the playlist can be shown")


def title(clip, items, position):
    item = items[position]
    metric = lambda v: "—" if v is None else f"{v:.0f} mm"
    return (f"[{position+1}/{len(items)}]  {item['role']}  {clip.held['vendor']}  {clip.held['source'][-8:]}  "
            f"{item['capture'].name}#{item['index']+1}\n"
            f"{clip.n*clip.dt:.1f} s   tip P95 {metric(item['tip'])}   drift P95 {metric(item['drift'])}   "
            f"{'completed' if item['finished'] else 'fell'}")


def view_clips(items, position=0):
    clip, position = load(items,position,1)
    while clip is not None:
        clip, position = session(clip,items,position)


def session(clip, items, position):
    """Play clips in one window until it closes, or until a clip needs a different robot model."""
    events = SimpleQueue()
    track, cursor = 1, 0.
    playing, hands, speed = True, False, 1.
    previous = time.monotonic()
    shown = None
    model, data = clip.model, clip.data
    with mj.viewer.launch_passive(model,data,key_callback=events.put,
                                  show_left_ui=False,show_right_ui=False) as viewer:
        focus_changed = True
        while viewer.is_running():
            now = time.monotonic()
            if playing:
                cursor = (cursor+(now-previous)*speed/clip.dt)%(clip.n+1)
            previous = now
            while not events.empty():
                key = events.get()
                if key in NEXT+PREVIOUS:
                    new, position = load(items,(position+(1 if key in NEXT else -1))%len(items),1 if key in NEXT else -1)
                    if new.model is not model:
                        return new, position
                    new.data = data
                    clip, cursor, shown = new, 0., None
                    track = min(track,len(clip.tracks)-1)
                    focus_changed = True
                elif key in (glfw.KEY_1,glfw.KEY_2,glfw.KEY_3):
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
                    data.time = frame*clip.dt
                    mj.mj_forward(model,data)
                    viewer.user_scn.ngeom = 0
                    clip.decorate(viewer.user_scn,frame,track)
                tracks = "    ".join(f"{i+1}: {t}" for i,t in enumerate(clip.tracks))
                viewer.set_texts((None,None,f"{title(clip,items,position)}\n"
                                  f"{LABELS[clip.tracks[track]]}   {frame*clip.dt:.2f} s   {speed:g}x   {'Playing' if playing else 'Paused'}\n"
                                  "PgDn / =: next clip    PgUp / -: previous clip\n"
                                  "Space: play/pause    [ / ]: step    H: hands    S: speed\n"
                                  f"{tracks}    Drag: rotate    Scroll: zoom",None))
                viewer.sync()
                if shown is None:
                    print(title(clip,items,position).replace("\n","  |  "),flush=True)
                shown = state
                focus_changed = False
            time.sleep(.015 if playing else .05)
    return None, position
