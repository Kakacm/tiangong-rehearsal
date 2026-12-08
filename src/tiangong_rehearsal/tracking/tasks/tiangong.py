"""Tiangong's 43-drive interface to the Newton plant and differentiable forward kinematics."""

import numpy as np
import torch
import warp as wp

from ..asset import sha
from ..config.load import legacy_task_cfg
from ..config.task import DEFAULT_ACTION, TaskCfg
from ..mdp.actions import ACTIONS, direct_head_hand_targets
from ..mdp.context import RewardContext
from ..mdp.manager import RewardManager
from .kinematics import CollisionProxy, Kinematics, mesh_points, wrist_points
from .reference_bank import ReferenceMotionBank
from .rewards import imagined_actor_reward
from .state import proprio, proprio_dim, rot, split, state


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
            options.setdefault("action_mode", DEFAULT_ACTION)
            cfg = legacy_task_cfg(options)
        elif options:
            raise TypeError("Pass either a TaskCfg or historical task options")
        self.cfg = cfg
        self.action = ACTIONS[cfg.action.mode](env)
        self.reward_manager = RewardManager(cfg)
        self.env = env
        self.device = env.device
        self.tokenizer = None
        self.tokenizer_sha = None
        if cfg.action.head_hand == "decoder":
            from ..models.head_hand import load_tokenizer
            path = cfg.action.head_hand_checkpoint
            self.tokenizer_sha = sha(path)
            if cfg.action.head_hand_checkpoint_sha256 not in (None, self.tokenizer_sha):
                raise ValueError("Head/hand checkpoint fingerprint mismatch")
            self.tokenizer = load_tokenizer(path, self.device)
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

    @property
    def proprio_dim(self):
        return proprio_dim(self.action_dim, self.cfg.observations.head_hand_conditioning)

    def proprio(self, state, action):
        return proprio(state, action, self.neutral, self.cfg.observations.head_hand_conditioning)

    def reference_bank(self, spans):
        return ReferenceMotionBank(spans, self.fk, self.device, self.action_mode, self.reward_max, self.tokenizer,
                                   getattr(self, "paired_window_dir", None))

    def drive_command(self, action, offset, bank, next_frame, window, hand):
        if self.cfg.action.head_hand == "decoder":
            return self.action.command(action, offset, head_hand_commands=window["head_hand_commands"])
        target = bank.arr["q"][next_frame] if self.needs_reference else None
        if target is not None and self.cfg.action.neck_preview_steps:
            end = bank.end_for_frame[next_frame] if hasattr(bank, "end_for_frame") else len(bank.arr["q"]) - 1
            servo = direct_head_hand_targets(bank.arr["q"][:, 29:], next_frame, end, self.cfg.action.neck_preview_steps)
            return self.action.command(action, offset, head_hand_commands=servo)
        return self.command(action, offset, target, hand)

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
        geom["wrist"] = wrist_points(c, cr, tips, p[..., self.fk.wrists, :], R[..., self.fk.wrists, :, :])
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
