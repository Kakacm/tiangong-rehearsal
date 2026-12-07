"""Tiangong's 43-drive interface to the Newton plant and differentiable forward kinematics."""

import numpy as np
import torch
import warp as wp

from ..config.load import legacy_task_cfg
from ..config.task import TaskCfg
from ..mdp.actions import ACTIONS
from ..mdp.context import RewardContext
from ..mdp.manager import RewardManager
from .kinematics import CollisionProxy, Kinematics, mesh_points, wrist_points
from .rewards import imagined_actor_reward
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


class TrackingTask:
    """Apply policy commands in Newton and evaluate shared kinematics and rewards in either rollout."""

    def __init__(self, env, cfg=None, **options):
        if not isinstance(cfg, TaskCfg):
            if cfg is not None:
                options["action_mode"] = cfg
            cfg = legacy_task_cfg(options)
        elif options:
            raise TypeError("Pass either a TaskCfg or historical task options")
        self.cfg = cfg
        self.action = ACTIONS[cfg.action.mode](env)
        self.reward_manager = RewardManager(cfg)
        self.env = env
        self.device = env.device
        self.fk = Kinematics(device=self.device)
        self.proxy = CollisionProxy(self.fk)
        m = self.fk.model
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
        if self.action.standing:
            self.sole = sole_corners(self.fk)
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

    @property
    def action_mode(self):
        return self.action.mode

    @property
    def action_dim(self):
        return self.action.action_dim

    @property
    def needs_reference(self):
        return self.action.needs_reference

    @property
    def neutral(self):
        return self.action.neutral

    @property
    def scale(self):
        return self.action.scale

    @property
    def limit_axes(self):
        return self.action.limit_axes

    @property
    def hand(self):
        return self.action.hand

    @property
    def head_hand(self):
        return self.action.head_hand

    @property
    def nonhand(self):
        return self.action.nonhand

    @property
    def command(self):
        return self.action.command

    @property
    def reward_max(self):
        return self.reward_manager.reward_max

    @property
    def critic_offset(self):
        return self.cfg.observations.critic_reset_offset

    @property
    def fall_penalty(self):
        return self.cfg.fall_penalty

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
        if self.action.wrist_geometry:
            geom["wrist"] = wrist_points(c, cr, tips, p[..., self.fk.wrists, :], R[..., self.fk.wrists, :, :])
        if self.action.standing:
            feet = [3, 6]
            geom["sole"] = geom["bp"][..., feet, :].unsqueeze(-2) + self.sole @ geom["br"][..., feet, :, :].mT
        return geom

    def imagined_geom(self, s):
        p, R, _, _, q, _ = split(s)
        return self.geom(*self.fk.forward(p, R, q))

    def reward(self, s1, now, prev, bank, f, a, old, breakdown=False, origin_xy=None):
        ctx = RewardContext(s1, now, prev, bank.arr, f, a, old, origin_xy, self)
        return self.reward_manager(ctx, breakdown)

    def imagined_actor_reward(self, reward, fall, alive):
        return imagined_actor_reward(self.fall_penalty, reward, fall, alive)


TiangongTrackingTask = TrackingTask
