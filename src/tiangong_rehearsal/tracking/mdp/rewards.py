"""Tracking rates over arbitrary leading (time, batch) axes."""

import torch

from ..tasks.state import DT, matvec, rot

FEET = [3, 6]


def aligned_body_positions(position, root, yaw, reference_links):
    anchor = torch.cat((position[..., :2], root[..., 2:3]), -1)
    return anchor.unsqueeze(-2) + matvec(yaw.unsqueeze(-3), reference_links - root.unsqueeze(-2))


def wrist_angle_sq(a, b):
    relative = a.mT @ b
    axis = relative[..., [2, 0, 1], [1, 2, 0]] - relative[..., [1, 2, 0], [2, 0, 1]]
    return torch.atan2(axis.norm(dim=-1), relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1).square()


def match(error_sq, scale, kind="gaussian"):
    if kind == "gaussian":
        return (-error_sq / scale**2).exp()
    if kind == "cauchy":
        return (1 + error_sq / scale**2).reciprocal()
    raise ValueError(f"Unknown tracking kernel {kind}")


def body_position(ctx, scale):
    target = aligned_body_positions(ctx.split.position, ctx.root, ctx.yaw, ctx.ref["bp"][ctx.next_frame])
    return match((ctx.now["bp"] - target).square().sum(-1).mean(-1), scale)


def body_orientation(ctx, scale, kind="gaussian"):
    target = ctx.yaw.unsqueeze(-3) @ ctx.ref["br"][ctx.next_frame]
    return match(rot.rot_angle_sq(ctx.now["br"], target).mean(-1), scale, kind)


def body_velocity(ctx, scale):
    displacement = ctx.ref["bp"][ctx.next_frame] - ctx.ref["bp"][ctx.frame]
    error = (ctx.now["bp"] - ctx.prev["bp"] - displacement) / DT
    return match(error.square().sum(-1).mean(-1), scale)


def body_angular_velocity(ctx, scale):
    target = rot.so3_log(ctx.ref["br"][ctx.next_frame] @ ctx.ref["br"][ctx.frame].mT) / DT
    spin = rot.so3_log(ctx.now["br"] @ ctx.prev["br"].mT) / DT
    return match((spin - target).square().sum(-1).mean(-1), scale)


def root_height(ctx, scale):
    return match((ctx.split.position[..., 2] - ctx.root[..., 2]).square(), scale)


def root_orientation(ctx, scale):
    return match(rot.rot_angle_sq(ctx.split.rotation, ctx.root_rotation), scale)


def camera_position(ctx, scale):
    actual = matvec(ctx.split.rotation.mT, ctx.now["c"] - ctx.split.position)
    target = matvec(ctx.root_rotation.mT, ctx.ref["c"][ctx.next_frame] - ctx.root)
    return match((actual - target).square().sum(-1), scale)


def camera_orientation(ctx, scale):
    return match(rot.rot_angle_sq(ctx.now["cr"], ctx.ref["cr"][ctx.next_frame]), scale)


def action_rate(ctx, scaled):
    delta = ctx.action - ctx.previous_action
    if scaled:
        delta = ctx.task.scale[:delta.shape[-1]] * delta
    return -delta.square().sum(-1)


def joint_limit(ctx, all_axes, fraction):
    axes = slice(None) if all_axes else ctx.task.limit_axes
    hi, lo = ctx.task.env.hi[axes], ctx.task.env.lo[axes]
    violation = (ctx.split.joint_pos[..., axes] - (hi + lo) * 0.5).abs() - (hi - lo) * fraction
    return -violation.clamp_min(0).sum(-1)


def collision_cost(ctx, scale):
    return -ctx.now["cost"] / scale**2


def arm_torso_clearance(ctx, margin, scale):
    return -((ctx.now["clearance"] - margin).clamp_max(0) / scale).square()


def fixed_world_positions(ctx, start, stop, scale):
    links = ctx.task.position_links[start:stop]
    delta = ctx.now["bp"][..., links, :] - ctx.ref["bp"][ctx.next_frame][..., links, :]
    return match(delta.square().sum(-1), scale, "cauchy").mean(-1)


def camera_fingertips(ctx, scale, kind="gaussian", per_hand=False):
    if per_hand:
        return match(ctx.tip_error_sq.mean(-1), scale, kind).mean(-1)
    return match(ctx.tip_error_sq, scale, kind).mean((-1, -2))


def wrist_position(ctx, scale, kind="gaussian"):
    return match(ctx.wrist_errors[0], scale, kind).mean(-1)


def wrist_orientation(ctx, scale, kind="gaussian"):
    _, R, target = ctx.wrist_errors
    return match(wrist_angle_sq(R, target), scale, kind).mean(-1)


def joint_group(ctx, axes, scale, kind="gaussian", mean=True):
    indices = slice(*axes)
    error = (ctx.split.joint_pos[..., indices] - ctx.target_joints[..., indices]).square()
    return match(error.mean(-1) if mean else error.sum(-1), scale, kind)


def slip_rate(now, previous, floor, scale, contact_height, contact_width):
    height = torch.maximum(now[..., 2], previous[..., 2])
    support = torch.sigmoid((floor + contact_height - height) / contact_width).detach()
    speed_sq = ((now[..., :2] - previous[..., :2]) / DT).square().sum(-1)
    return (support * torch.expm1(-speed_sq / scale**2)).mean((-1, -2))


def foot_slip(ctx, **params):
    return slip_rate(ctx.now["sole"], ctx.prev["sole"], ctx.task.env.meta["floor_z"], **params)


def drift_cost(offset_sq, form, scale):
    scaled_sq = offset_sq / scale**2
    if form == "exp":
        return torch.expm1(-scaled_sq)
    if form == "pseudo_huber":
        return -scaled_sq / ((1 + scaled_sq).sqrt() + 1)
    raise ValueError(f"Unknown pelvis drift cost {form}")


def pelvis_offset(ctx, form, scale):
    return drift_cost(ctx.offset_sq, form, scale)


def root_planar_velocity(ctx, scale):
    velocity = matvec(ctx.yaw, ctx.root - ctx.ref["root_p"][ctx.frame]) / DT
    return match((ctx.split.linear_velocity[..., :2] - velocity[..., :2]).square().sum(-1), scale)


def feet_planted(ctx, speed_scale, height_scale):
    target = ctx.ref["bp"][ctx.next_frame][..., FEET, :]
    step = matvec(ctx.yaw.unsqueeze(-3), target - ctx.ref["bp"][ctx.frame][..., FEET, :])
    error = (ctx.now["bp"][..., FEET, :2] - ctx.prev["bp"][..., FEET, :2] - step[..., :2]) / DT
    height = ctx.now["bp"][..., FEET, 2] - target[..., 2]
    return torch.expm1(-(error.square().sum(-1) / speed_scale**2 + height.square() / height_scale**2)).mean(-1)


def reference_double_support(ref, frame, floor):
    # Each destination frame follows a frame in the same reference span.
    heights = ref["support"][frame][..., :2]
    delta = ref["bp"][frame[..., None], FEET] - ref["bp"][(frame - 1)[..., None], FEET]
    return ((heights - floor).abs().amax(-1) <= 0.025) & (delta.square().sum(-1).amax(-1) <= (0.12 * DT)**2)


def sagittal_difference(joints):
    """Left minus right hip, knee and ankle pitch (both sides use the same pitch axis)."""
    return joints[..., [0, 3, 4]] - joints[..., [6, 9, 10]]


def bilateral_stance(ctx, share_tolerance, share_scale, lift_tolerance, lift_scale,
                     angle_tolerance, angle_scale, max_cost=None):
    target = ctx.ref["support"][ctx.next_frame]
    measured = ctx.now["support"]
    active = reference_double_support(ctx.ref, ctx.next_frame, ctx.task.env.meta["floor_z"])
    # Allow the reference's own weight shift while both feet should stay planted.
    lateral = ((measured[..., 2] - target[..., 2].clamp(0.30, 0.70)).abs() - share_tolerance).relu()
    lift = ((measured[..., :2] - target[..., :2]).amax(-1) - lift_tolerance).relu()
    angle = sagittal_difference(ctx.split.joint_pos) - sagittal_difference(ctx.target_joints)
    bend = (angle.abs().amax(-1) - angle_tolerance).relu()
    cost = torch.hypot(torch.ones_like(lateral), lateral / share_scale) - 1
    cost += torch.hypot(torch.ones_like(lift), lift / lift_scale) - 1
    cost += torch.hypot(torch.ones_like(bend), bend / angle_scale) - 1
    if max_cost is not None:
        cost = max_cost * torch.tanh(cost / max_cost)
    return torch.where(active, -cost, 0.)
