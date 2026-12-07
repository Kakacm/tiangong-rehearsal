"""Shared physical and imagined tracking rewards. Rates integrate over a 20 ms control step."""

import torch

from .state import DT, matvec, rot, split


def reward_options(config):
    """Evaluate historical runs with their original 50 mm exponential standing cost."""
    return dict(
        body_position_weight=config.get("body_position_weight", 0.0),
        fall_penalty=config.get("fall_penalty", 0.0),
        pelvis_drift=config.get("pelvis_drift", "exp50"),
        reward_profile=config.get("reward_profile", "v1"),
    )


REWARD_PROFILES = ("v1", "v2", "v3")
PROFILE_CEILING = {"v1": 0.0, "v2": 1.0, "v3": 3.0}
LEGS = {"left_leg": slice(0, 6), "right_leg": slice(6, 12)}
UPPER = {"waist": (slice(12, 15), 0.2), "left_arm": (slice(15, 22), 0.4), "right_arm": (slice(22, 29), 0.4)}
CLEARANCE = 0.005  # v3 charges arm-torso proxy distances below this, so resting contact is not free
DRIFT_LIMIT = 0.5  # v2 ends an episode once the pelvis leaves the reset XY by this far, in metres
FEET = [3, 6]  # ankle_roll links in the 14 tracked bodies


def reward_ceiling(action_mode):
    if action_mode == "passthrough":
        return 9.5
    if action_mode == "body":
        return 9.0
    return 7 if action_mode == "legacy" else 8


def relative_angle(a, b):
    return rot.rot_angle_sq(a, b)


def wrist_camera(body_position, body_rotation, camera, camera_rotation):
    wrists = [10, 13]  # wrist_roll links in the 14 tracked bodies
    position = (body_position[..., wrists, :] - camera.unsqueeze(-2)) @ camera_rotation
    orientation = camera_rotation.mT.unsqueeze(-3) @ body_rotation[..., wrists, :, :]
    return position, orientation


def wrist_angle_sq(a, b):
    relative = a.mT @ b
    axis = relative[..., [2, 0, 1], [1, 2, 0]] - relative[..., [1, 2, 0], [2, 0, 1]]
    return torch.atan2(axis.norm(dim=-1), relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1).square()


def standing_costs(now, previous, pelvis, origin, floor, drift_profile="exp50"):
    height = torch.maximum(now[..., 2], previous[..., 2])
    support = torch.sigmoid((floor + 0.010 - height) / 0.002).detach()
    speed_sq = ((now[..., :2] - previous[..., :2]) / DT).square().sum(-1)
    slip = (support * torch.expm1(-speed_sq / 0.1**2)).mean((-1, -2))
    offset_sq = (pelvis[..., :2] - origin).square().sum(-1)
    if drift_profile == "exp50":
        return slip, torch.expm1(-offset_sq / 0.05**2)
    if drift_profile == "exp150":
        return slip, torch.expm1(-offset_sq / 0.15**2)
    if drift_profile != "pseudo_huber100":
        raise ValueError(f"Unknown pelvis drift cost {drift_profile}")
    # 1 - sqrt(1 + (d / 0.10 m)^2), rationalized for small displacements.
    scaled_sq = offset_sq / 0.10**2
    return slip, -scaled_sq / (torch.sqrt(1 + scaled_sq) + 1)


def aligned_body_positions(position, root, yaw, reference_links):
    """Place the 14 reference links at the robot's XY and yaw, retaining reference height."""
    anchor = torch.cat((position[..., :2], root[..., 2:3]), -1)
    return anchor.unsqueeze(-2) + matvec(yaw.unsqueeze(-3), reference_links - root.unsqueeze(-2))


def _body_terms(now, prev, ref, frame, position, rotation):
    next_frame = frame + 1
    root = ref["root_p"][next_frame]
    root_rotation = ref["root_R"][next_frame]
    yaw = rot.yaw_mat(rotation @ root_rotation.mT)
    target = aligned_body_positions(position, root, yaw, ref["bp"][next_frame])
    position_error = (now["bp"] - target).square().sum(-1).mean(-1)
    orientation_error = relative_angle(now["br"], yaw.unsqueeze(-3) @ ref["br"][next_frame]).mean(-1)
    velocity_error = (now["bp"] - prev["bp"] - (ref["bp"][next_frame] - ref["bp"][frame])) / DT
    target_spin = rot.so3_log(ref["br"][next_frame] @ ref["br"][frame].mT) / DT
    spin = rot.so3_log(now["br"] @ prev["br"].mT) / DT
    return {
        "body_position": (-position_error / 0.3**2).exp(),
        "body_orientation": (-orientation_error / 0.4**2).exp(),
        "body_velocity": (-velocity_error.square().sum(-1).mean(-1)).exp(),
        "body_angular_velocity": (-(spin - target_spin).square().sum(-1).mean(-1) / 3.14**2).exp(),
        "root_height": 0.5 * (-(position[..., 2] - root[..., 2]).square() / 0.3**2).exp(),
        "root_orientation": 0.5 * (-relative_angle(rotation, root_rotation) / 0.4**2).exp(),
    }


def _fixed_world_positions(actual, target, links, weight):
    """The reset establishes a common world frame for three stance and four arm links."""
    displacement = actual[..., links, :] - target[..., links, :]
    match = (1 + displacement.square().sum(-1) / 0.20**2).reciprocal()
    half = 0.5 * weight
    return {
        "stance_body_position": half * match[..., :3].mean(-1),
        "arm_body_position": half * match[..., 3:].mean(-1),
    }


def _standing_terms(task, now, prev, ref, next_frame, position, joints, origin_xy):
    if origin_xy is None:
        raise ValueError("Standing rewards require the physical episode reset XY")
    wrist, orientation = wrist_camera(*(now[key] for key in ("bp", "br", "c", "cr")))
    target, target_orientation = wrist_camera(*(ref[key][next_frame] for key in ("bp", "br", "c", "cr")))
    upper = slice(12, task.action_dim)  # waist and arms, plus the neck when the policy commands it
    upper_error = joints[..., upper] - ref["q"][next_frame][..., upper]
    slip, drift = standing_costs(
        now["sole"], prev["sole"], position, origin_xy, task.env.meta["floor_z"], task.pelvis_drift
    )
    wrist_sq = (wrist - target).square().sum(-1)
    terms = {
        "wrist_position": 0.5 * (-wrist_sq / 0.04**2).exp().sum(-1),
        "wrist_orientation": 0.5 * (-wrist_angle_sq(orientation, target_orientation) / 0.3**2).exp().sum(-1),
        "upper_joints": (-upper_error.square().sum(-1) / 0.3**2).exp(),
        "foot_slip": slip,
        "pelvis_xy": drift,
    }
    if task.reward_profile != "v1":
        # Coarse halves keep a gradient while the fine halves are still saturated.
        terms.update(
            wrist_position=0.25 * (-wrist_sq / 0.04**2).exp().sum(-1),
            wrist_position_coarse=0.25 * (-wrist_sq / 0.15**2).exp().sum(-1),
        )
    if task.reward_profile == "v2":
        mean_sq = upper_error.square().mean(-1)
        terms.update(
            upper_joints=0.5 * (-mean_sq / 0.1**2).exp(),
            upper_joints_coarse=0.5 * (-mean_sq / 0.3**2).exp(),
        )
    if task.reward_profile == "v3":
        # Separate groups, so one arm or leg settling cannot hide the other's error in a shared mean.
        del terms["upper_joints"]
        target = ref["q"][next_frame]
        groups = {name: (axes, 0.5) for name, axes in LEGS.items()} | UPPER
        for name, (axes, weight) in groups.items():
            mean_sq = (joints[..., axes] - target[..., axes]).square().mean(-1)
            terms.update(_fine_coarse(name, mean_sq, 0.1, 0.3, weight))
        tip_sq = (now["tips"] - ref["tips"][next_frame]).square().sum(-1).mean(-1)
        terms.update(_fine_coarse("fingertips_camera", tip_sq, 0.025, 0.15, 0.5, hands=True))
    return terms


def _fine_coarse(name, error_sq, fine, coarse, weight, hands=False):
    """Split a weight between a Gaussian and a heavy-tailed Cauchy, summed over both hands if requested.

    The Cauchy half still has a gradient at several times its scale, e.g. an arm resting on the torso.
    """
    total = (lambda x: x.sum(-1)) if hands else (lambda x: x)
    return {
        name: 0.5 * weight * total((-error_sq / fine**2).exp()),
        f"{name}_coarse": 0.5 * weight * total((1 + error_sq / coarse**2).reciprocal()),
    }


def _planted_terms(now, prev, ref, frame, velocity, rotation):
    """The reference pelvis and both feet are still: charge planar pelvis speed and any foot motion."""
    next_frame = frame + 1
    yaw = rot.yaw_mat(rotation @ ref["root_R"][next_frame].mT)
    target_velocity = matvec(yaw, ref["root_p"][next_frame] - ref["root_p"][frame]) / DT
    planar_sq = (velocity[..., :2] - target_velocity[..., :2]).square().sum(-1)
    foot_target = matvec(yaw.unsqueeze(-3), ref["bp"][next_frame][..., FEET, :] - ref["bp"][frame][..., FEET, :])
    foot_velocity_sq = ((now["bp"][..., FEET, :2] - prev["bp"][..., FEET, :2] - foot_target[..., :2]) / DT).square()
    foot_height = now["bp"][..., FEET, 2] - ref["bp"][next_frame][..., FEET, 2]
    foot_cost = foot_velocity_sq.sum(-1) / 0.1**2 + foot_height.square() / 0.02**2
    return {
        "root_planar_velocity": (-planar_sq / 0.1**2).exp(),
        "feet_planted": 0.5 * torch.expm1(-foot_cost).mean(-1),
    }


def fall_margins(position, rotation, target_position, target_rotation):
    height_error = (position[..., 2] - target_position[..., 2]).abs()
    tilt_error = (rotation[..., 2, 2] - target_rotation[..., 2, 2]).abs()
    return height_error, tilt_error


FALL_HEIGHT = 0.25
FALL_TILT = 0.8


def tracking_reward(
    task, next_state, now, prev, bank, frame, action, previous_action, breakdown=False, origin_xy=None
):
    """Score the transition ending at frame + 1. All leading axes (time, batch) are preserved."""
    ref = bank.arr
    next_frame = frame + 1
    position, rotation, velocity, _, joints, _ = split(next_state)
    root, root_rotation = ref["root_p"][next_frame], ref["root_R"][next_frame]
    terms = _body_terms(now, prev, ref, frame, position, rotation)
    tip_error = (now["tips"] - ref["tips"][next_frame]).square().sum(-1)
    camera_error = (
        (matvec(rotation.mT, now["c"] - position) - matvec(root_rotation.mT, ref["c"][next_frame] - root))
        .square()
        .sum(-1)
    )
    camera_angle = relative_angle(now["cr"], ref["cr"][next_frame])
    center = (task.env.hi + task.env.lo) * 0.5
    radius = (task.env.hi - task.env.lo) * 0.45
    action_delta = action - previous_action
    if task.action_mode == "legacy":
        terms["fingers"] = (-tip_error / 0.05**2).exp().mean((-1, -2))
        limit_violation = (joints - center).abs() - radius
    else:
        action_delta = task.scale[: action.shape[-1]] * action_delta
        axes = task.limit_axes
        limit_violation = (joints[..., axes] - center[axes]).abs() - radius[axes]
    terms.update(
        camera_position=0.5 * (-camera_error / 0.08**2).exp(),
        camera_orientation=0.5 * (-camera_angle / 0.20**2).exp(),
        action_rate=-0.1 * action_delta.square().sum(-1),
        joint_limit=-2 * limit_violation.clamp_min(0).sum(-1),
        self_collision=-0.5 * now["cost"] / 0.03**2,
    )
    if task.reward_profile == "v3":
        terms["self_collision"] = -((now["clearance"] - CLEARANCE).clamp_max(0) / 0.01).square()
    if task.body_position_weight:
        terms.update(
            _fixed_world_positions(
                now["bp"], ref["bp"][next_frame], task.position_links, task.body_position_weight
            )
        )
    if task.action_mode in ("midpoint", "residual", "passthrough"):
        terms["fingers_camera"] = 0.5 * (-tip_error / 0.025**2).exp().mean((-1, -2))
    if task.action_mode in ("passthrough", "body"):
        terms.update(_standing_terms(task, now, prev, ref, next_frame, position, joints, origin_xy))
        if task.reward_profile != "v1":
            terms.update(_planted_terms(now, prev, ref, frame, velocity, rotation))
    elif task.action_mode != "legacy":
        wrist_error = (now["wrist"] - ref["wrist"][next_frame]).square().sum(-1)
        hand_error = joints[..., task.hand] - ref["q"][next_frame][..., task.hand]
        terms["fingers_wrist"] = 0.5 * (-wrist_error / 0.025**2).exp().mean((-1, -2))
        terms["hand_joints"] = (-hand_error.square().sum(-1) / 0.2**2).exp()

    height, tilt = fall_margins(position, rotation, root, root_rotation)
    fall = (height > FALL_HEIGHT) | (tilt > FALL_TILT)
    alive = torch.sigmoid((FALL_HEIGHT - height) / 0.02) * torch.sigmoid((FALL_TILT - tilt) / 0.04)
    if task.reward_profile != "v1":
        drift = ((position[..., :2] - origin_xy).square().sum(-1) + 1e-12).sqrt()
        fall = fall | (drift > DRIFT_LIMIT)
        alive = alive * torch.sigmoid((DRIFT_LIMIT - drift) / 0.02)
    reward = sum(terms.values()) * DT
    if task.fall_penalty:
        event = -task.fall_penalty * fall.to(reward.dtype)
        reward = reward + event
    if breakdown:
        contributions = {name: rate * DT for name, rate in terms.items()}
        if task.fall_penalty:
            contributions["fall_event"] = event
        return reward, fall, alive, contributions
    return reward, fall, alive


def imagined_actor_reward(fall_penalty, reward, fall, alive):
    """Replace the hard first-fall event with its differentiable conditional probability."""
    if fall_penalty:
        return reward + fall_penalty * (fall.to(reward.dtype) - (1 - alive))
    return reward
