"""Matched camera-frame substitutions and within-span lag on the 50 Hz control clock."""
import numpy as np
import torch

GROUPS = {"neck": slice(0, 2), "left_hand": slice(2, 8), "right_hand": slice(8, 14)}
LAGS = np.arange(-15, 16)  # ±300 ms, identical reference support for every tested lag
METRICS = (*[f"{k}_mae_deg" for k in GROUPS], "tips_actual_mm", "tips_ref_fingers_mm",
           "fingers_delta_mm", "neck_delta_mm", "arm_delta_mm", "neck_hand_delta_mm")


def tracking_terms(joints, bp, br, c, cr, tips, ref, frame):
    reference = ref["q"][frame]
    errors = torch.rad2deg((joints[..., 29:]-reference[..., 29:]).abs())
    # Reference finger geometry attached to the actual wrist, expressed by the actual camera.
    wrist = [10, 13]
    world = (ref["wrist"][frame] @ br[..., wrist, :, :].mT + bp[..., wrist, :].unsqueeze(-2))
    world = world.flatten(-3, -2)
    fixed_fingers = ((world-c.unsqueeze(-2)) @ cr).unflatten(-2, (2, 2))
    # The neck attaches to waist_pitch_link (tracked body 7). Substitute just its reference transform.
    torso, rotation = bp[..., 7, :], br[..., 7, :, :]
    ref_torso, ref_rotation = ref["bp"][frame, 7], ref["br"][frame, 7]
    ref_cam_local = ((ref["c"][frame]-ref_torso).unsqueeze(-2) @ ref_rotation).squeeze(-2)
    camera = torso + (rotation @ ref_cam_local.unsqueeze(-1)).squeeze(-1)
    camera_r = rotation @ ref_rotation.mT @ ref["cr"][frame]
    fixed_both = ((world-camera.unsqueeze(-2)) @ camera_r).unflatten(-2, (2, 2))
    target = ref["tips"][frame]
    differences = (tips-target, fixed_fingers-target, tips-fixed_fingers, fixed_fingers-fixed_both,
                   fixed_both-target, tips-fixed_both)
    return [errors[..., sl].mean(-1) for sl in GROUPS.values()] + [
        1000*d.norm(dim=-1).mean((-1, -2)) for d in differences]


def lag_moments(actual, target):
    """Positive lag means measured angles follow older reference samples. Demean each joint within the span."""
    radius = int(LAGS[-1])
    moments = np.zeros((len(GROUPS), len(LAGS), 3), np.float64)
    if len(actual) <= 2*radius+8:
        return moments
    x = target[radius:-radius].astype(np.float64)
    x -= x.mean(0)
    for j, lag in enumerate(LAGS):
        y = actual[radius+lag:len(actual)-radius+lag].astype(np.float64)
        y -= y.mean(0)
        for i, sl in enumerate(GROUPS.values()):
            a, b = x[:, sl], y[:, sl]
            moments[i, j] = ((a*b).sum(), (a*a).sum(), (b*b).sum())
    return moments


def lag_summary(moments):
    result = {}
    for k, m in zip(GROUPS, moments):
        num, sx, sy = m.T
        scale = np.sqrt(sx*sy)
        corr = np.divide(num, scale, out=np.full(len(scale), -np.inf), where=scale>1e-12)
        if np.isfinite(corr).any():
            j = int(corr.argmax())
            result[k] = dict(ms=int(LAGS[j])*20, correlation=float(corr[j]), at_search_boundary=bool(j in (0,len(corr)-1)))
        else:
            result[k] = None
    return result
