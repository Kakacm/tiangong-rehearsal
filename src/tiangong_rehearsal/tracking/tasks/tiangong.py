"""Tiangong's 43-drive interface to the Newton plant and differentiable forward kinematics."""

import numpy as np
import torch
import warp as wp

from ..asset import HAND, HEAD
from ..config.presets import reward_terms
from ..config.terms import TerminationCfg
from ..mdp.manager import RewardManager
from .kinematics import CollisionProxy, Kinematics, mesh_points, wrist_points
from .rewards import PROFILE_CEILING, REWARD_PROFILES, imagined_actor_reward, reward_ceiling, tracking_reward
from .state import rot, split, state


def sole_corners(fk):
    corners = []
    for side in ("l", "r"):
        gid = fk.model.geom(f"ankle_roll_{side}_link_geom_1").id
        vert = mesh_points(fk.model, gid)
        sole = vert[vert[:, 2] <= vert[:, 2].min() + 0.005]
        xy = (sole[:, :2] - sole[:, :2].mean(0)) / np.maximum(np.ptp(sole[:, :2], axis=0), 1e-6)
        tips = np.argmax(xy @ np.array([[1, 1, -1, -1], [1, -1, 1, -1]]), axis=0)
        corners.append(sole[tips])
    return fk.tensor(corners)


class TiangongTrackingTask:
    """Apply policy commands in Newton and evaluate shared kinematics and rewards in either rollout."""

    def __init__(
        self,
        env,
        action_mode="legacy",
        *,
        body_position_weight=0.0,
        fall_penalty=0.0,
        pelvis_drift="exp50",
        reward_profile="v1",
    ):
        if action_mode not in ("legacy", "midpoint", "residual", "passthrough", "body"):
            raise ValueError(f"Unknown command interface {action_mode}")
        self.action_mode = action_mode
        if not all(np.isfinite(v) and v >= 0 for v in (body_position_weight, fall_penalty)):
            raise ValueError("Body position weight and fall penalty must be finite and nonnegative")
        self.body_position_weight = body_position_weight
        self.fall_penalty = fall_penalty
        if pelvis_drift not in ("exp50", "exp150", "pseudo_huber100"):
            raise ValueError(f"Unknown pelvis drift cost {pelvis_drift}")
        if reward_profile not in REWARD_PROFILES:
            raise ValueError(f"Unknown reward profile {reward_profile}")
        if reward_profile != "v1" and action_mode not in ("passthrough", "body"):
            raise ValueError("Standing reward profiles need a standing command interface")
        if reward_profile == "v3" and action_mode != "body":
            raise ValueError("The v3 joint groups cover exactly the 29 body joints")
        self.pelvis_drift = pelvis_drift
        self.reward_profile = reward_profile
        self.critic_offset = reward_profile != "v1"
        self.reward_max = reward_ceiling(action_mode) + body_position_weight + PROFILE_CEILING[reward_profile]
        self.reward_manager = RewardManager(
            reward_terms(action_mode, reward_profile, pelvis_drift, body_position_weight),
            TerminationCfg(drift_limit=0.5 if self.critic_offset else None), fall_penalty,
        )
        self.env = env
        self.device = env.device
        self.fk = Kinematics(device=self.device)
        self.proxy = CollisionProxy(self.fk)
        m = self.fk.model
        if body_position_weight:
            links = (
                "waist_pitch_link",
                "ankle_roll_l_link",
                "ankle_roll_r_link",
                "elbow_pitch_l_link",
                "wrist_roll_l_link",
                "elbow_pitch_r_link",
                "wrist_roll_r_link",
            )
            self.position_links = [self.fk.body_indices.index(m.body(n).id) for n in links]
        names = env.drives
        # DEX supermimic/robot.py DEFAULT_JOINT_POS.
        nominal = {
            "hip_pitch": -0.312,
            "knee_pitch": 0.669,
            "ankle_pitch": -0.363,
            "elbow_pitch": -0.6,
            "shoulder_pitch": 0.2,
        }
        shoulder_roll = {"shoulder_roll_l_joint": 0.2, "shoulder_roll_r_joint": -0.2}
        self.neutral = torch.tensor(
            [shoulder_roll.get(n, nominal.get(n[:-8], 0.0)) for n in names], device=self.device
        ).clamp(env.lo, env.hi)
        self.scale = torch.tensor(
            [
                0.25 * env.meta["parameters"][n]["effort_limit_sim"] / env.meta["parameters"][n]["stiffness"]
                for n in names
            ],
            device=self.device,
        )
        self.hand = [names.index(n) for n in HAND]
        self.head_hand = [names.index(n) for n in (*HEAD, *HAND)]
        self.nonhand = [i for i, n in enumerate(names) if n not in HAND]
        self.action_dim = {"passthrough": 31, "body": 29}.get(action_mode, 43)
        # Axes whose soft limits the policy is charged for; reference-driven axes are excluded.
        self.limit_axes = list(range(29)) if action_mode == "body" else self.nonhand
        self.needs_reference = action_mode in ("residual", "body")
        if action_mode in ("passthrough", "body"):
            if self.hand != list(range(31, 43)) or names[29:31] != HEAD:
                raise ValueError("Expected DEX 29, neck 2, Revo2 12 drive order")
            self.sole = sole_corners(self.fk)
        if action_mode != "legacy":
            ix = self.head_hand
            self.neutral[ix] = (env.hi[ix] + env.lo[ix]) * 0.5
            self.scale[ix] = (env.hi[ix] - env.lo[ix]) * 0.5
        self.mj_driver = []
        self.mj_mul = []
        for i in range(1, m.njnt):
            name = m.joint(i).name
            drive, mul = env.meta["followers"].get(name, (name, 1))
            self.mj_driver.append(names.index(drive))
            self.mj_mul.append(mul)
        self.mj_driver = torch.tensor(self.mj_driver, device=self.device)
        self.mj_mul = torch.tensor(self.mj_mul, device=self.device)
        self.rb = torch.tensor(
            [env.rb_names.index(m.body(i).name) if i else 0 for i in range(m.nbody)], device=self.device
        )

    def read(self):
        env = self.env
        q, v = env.coordinates()
        root = q[:, env.root : env.root + 7]
        st = env.manager.get_state_0()
        vel = wp.to_torch(st.body_qd).view(env.count, -1, 6)[:, env.rb_names.index("pelvis")]
        return state(
            root[:, :3],
            rot.quat_to_mat(root[:, [6, 3, 4, 5]]),
            vel[:, :3],
            vel[:, 3:],
            q[:, env.drive_q],
            v[:, env.drive_v],
        )

    def actual_fk(self):
        e = self.env
        x = wp.to_torch(e.manager.get_state_0().body_q).view(e.count, -1, 7)[:, self.rb]
        return x[:, :, :3], rot.quat_to_mat(x[:, :, [6, 3, 4, 5]])

    def command(self, a, offset, reference=None, hand_angles=None):
        if self.action_mode == "body":
            if a.shape[-1] != 29 or reference is None:
                raise ValueError("Need 29 body actions and the next reference for the neck and Revo2")
            body_offset = offset[..., :29] if torch.is_tensor(offset) and offset.ndim else offset
            body = self.neutral[:29] + self.scale[:29] * a + body_offset
            return torch.cat((body, reference[..., 29:].detach()), -1).clamp(self.env.lo, self.env.hi)
        if self.action_mode == "passthrough":
            if a.shape[-1] != 31 or hand_angles is None or hand_angles.shape != (*a.shape[:-1], 12):
                raise ValueError("Need 31 policy actions and 12 angles decoded from the same token")
            body_offset = offset[..., :31] if torch.is_tensor(offset) and offset.ndim else offset
            body = self.neutral[:31] + self.scale[:31] * a + body_offset
            return torch.cat((body, hand_angles.detach()), -1).clamp(self.env.lo, self.env.hi)
        target = self.neutral + self.scale * a
        if self.action_mode == "residual":
            if reference is None:
                raise ValueError("Residual control requires the next reference angles")
            ix = self.head_hand
            target[..., ix] = reference[..., ix] + self.scale[ix] * a[..., ix]
        return (target + offset).clamp(self.env.lo, self.env.hi)

    def reset_pose(self, bank, f, ids):
        q, vel = bank.arr["q"][f], bank.arr["qd"][f]
        pose = torch.cat(
            (
                bank.arr["root_p"][f],
                rot.mat_to_quat(bank.arr["root_R"][f]),
                q[:, self.mj_driver] * self.mj_mul,
            ),
            dim=-1,
        )
        rated = [self.env.meta["parameters"][n]["velocity_limit_sim"] for n in self.env.drives]
        bound = torch.as_tensor(rated, device=self.device)
        self.env.reset(ids, pose, vel.clamp(-bound, bound)[:, self.mj_driver] * self.mj_mul)

    def geom(self, p, R):
        c, cr, tips = self.fk.observations(p, R)
        geom = {
            "bp": p[..., self.fk.body_indices, :],
            "br": R[..., self.fk.body_indices, :, :],
            "c": c,
            "cr": cr,
            "tips": tips,
        }
        geom["clearance"] = self.proxy.distance(p, R)
        geom["cost"] = geom["clearance"].clamp_max(0).square()
        if self.action_mode != "legacy":
            geom["wrist"] = wrist_points(c, cr, tips, p[..., self.fk.wrists, :], R[..., self.fk.wrists, :, :])
        if self.action_mode in ("passthrough", "body"):
            feet = [3, 6]
            geom["sole"] = geom["bp"][..., feet, :].unsqueeze(-2) + self.sole @ geom["br"][..., feet, :, :].mT
        return geom

    def imagined_geom(self, s):
        p, R, _, _, q, _ = split(s)
        return self.geom(*self.fk.forward(p, R, q))

    def reward(self, s1, now, prev, bank, f, a, old, breakdown=False, origin_xy=None):
        return tracking_reward(self, s1, now, prev, bank, f, a, old, breakdown, origin_xy)

    def imagined_actor_reward(self, reward, fall, alive):
        return imagined_actor_reward(self.fall_penalty, reward, fall, alive)
