"""50 Hz floating-base physics and the substep actuator delay shared with model rollouts."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch
import warp as wp

from .asset import ASSET, HAND, HEAD


from .config.servo import ServosCfg


def foot_ground_impulse(tags, world, impulse, count):
    """Sum flat-floor normal impulses by world and foot, for either geom-pair ordering."""
    first, second = tags.unbind(-1)
    foot = torch.where(first == 1, second, torch.where(second == 1, first, 0))
    bin_id = 2 * world + (foot == 3).long()
    values = torch.where((foot == 2) | (foot == 3), impulse, 0.)
    return impulse.new_zeros(2 * count).scatter_add_(0, bin_id, values).view(count, 2)


class ServoFilter:
    def __init__(self, cfg, device):
        groups = [cfg.neck]*2 + [cfg.hand]*12
        self.active = any(s.rate_limit is not None or s.command_period > 1 for s in groups)
        self.delta = torch.tensor([float("inf") if s.rate_limit is None else .02*s.rate_limit for s in groups],
                                  device=device)
        self.period = torch.tensor([s.command_period for s in groups], device=device)

    def apply(self, command, last, age):
        if not self.active:
            return command
        previous = last[..., 29:]
        change = (command[..., 29:] - previous).clamp(-self.delta, self.delta)
        update = age.unsqueeze(-1) % self.period == 0
        target = torch.where(update, previous + change, previous)
        return torch.cat((command[..., :29], target), -1)


class DelayQueue:
    def __init__(self, pose, delays, max_delay=0):
        if pose.shape != delays.shape or delays.min().item() < 0:
            raise ValueError("Delay and pose must have equal shapes and nonnegative delays")
        self.delay = delays.long()
        self.depth = max(int(delays.max().item()), max_delay) + 1
        self.history = [pose.clone() for _ in range(self.depth)]

    def reset(self, ids, pose):
        for past in self.history:
            past[ids] = pose

    def push(self, command):
        self.history = [command, *self.history[:-1]]
        return torch.stack(self.history, dim=-1).gather(-1, self.delay.unsqueeze(-1)).squeeze(-1)


def draw_delays(names, count, generator, device, servo=None):
    delay = torch.zeros((count, len(names)), dtype=torch.long, device=device)
    for i, name in enumerate(names):
        if name in HEAD or name in HAND:
            continue
        first = 3 if name.startswith(("hip_", "knee_", "ankle_")) else 1
        delay[:, i] = torch.randint(first, first + 2, (count,), generator=generator, device=device)
    if servo is not None:
        for group, cfg in ((HEAD, servo.neck), (HAND, servo.hand)):
            lo, hi = cfg.delay_substeps
            if hi:
                sample = lo if lo == hi else torch.randint(lo, hi+1, (count, 1), generator=generator, device=device)
                delay[:, [names.index(n) for n in group]] = sample
    return delay


def physics_config(device):
    from isaaclab.sim import SimulationCfg
    from isaaclab_newton.physics import NewtonCfg, MJWarpSolverCfg
    return SimulationCfg(dt=.005, device=device, physics=NewtonCfg(num_substeps=1,
        solver_cfg=MJWarpSolverCfg(njmax=2048, nconmax=128, cone="pyramidal",
                                   integrator="implicitfast", use_mujoco_contacts=True)))


class TrackingEnv:
    def __init__(self, cfg, count, seed=0, asset=ASSET, servo=None):
        import mujoco
        from isaaclab.sim import SimulationContext
        from isaaclab_newton.physics.newton_manager_cfg import NewtonBuilderCfg

        asset = Path(asset)
        self.count, self.device = count, cfg.device
        self.meta = json.loads((asset / "asset.json").read_bytes())
        self.drives = self.meta["drives"]
        self.sim = SimulationContext(cfg)
        self.manager = self.sim.backend_manager
        builder = self.sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=cfg.physics))
        robot = self.manager.create_builder(physics_cfg=cfg.physics)
        robot.add_mjcf(str(asset/"robot.xml"), parse_visuals=False, parse_sites=False,
                       collapse_fixed_joints=False, enable_self_collisions=True)
        for name in self.drives:
            j = next(i for i, label in enumerate(robot.joint_label) if label.rsplit("/", 1)[-1] == name)
            robot.joint_velocity_limit[robot.joint_qd_start[j]] = self.meta["parameters"][name]["velocity_limit_sim"]
        builder.replicate(robot, count)
        if count > 1 and len(set(builder.body_label)) != len(builder.body_label):
            per_world = len(builder.body_label) // count
            builder.body_label = [f"world_{i // per_world}/{label}" for i, label in enumerate(builder.body_label)]
        self.sim.reset()
        self.model = self.manager.get_model()
        self.mj = mujoco.MjModel.from_xml_path(str(asset/"robot.xml"))
        self.names = [self.mj.joint(i).name for i in range(1, self.mj.njnt)]
        labels = [s.rsplit("/", 1)[-1] for s in self.model.joint_label[:self.model.joint_count//count]]
        self.solver = self.manager._solver
        if self.solver.mj_model.neq != len(self.meta["followers"]):
            raise ValueError(f"Lost Revo2 constraints during import: {self.solver.mj_model.neq}")
        qi = self.model.joint_q_start.numpy()
        vi = self.model.joint_qd_start.numpy()
        self.qix = torch.as_tensor([qi[labels.index(n)] for n in self.names], device=self.device).long()
        self.vix = torch.as_tensor([vi[labels.index(n)] for n in self.names], device=self.device).long()
        self.drive_q = torch.as_tensor([qi[labels.index(n)] for n in self.drives], device=self.device).long()
        self.drive_v = torch.as_tensor([vi[labels.index(n)] for n in self.drives], device=self.device).long()
        self.root = int(qi[labels.index("floating_base")])
        self.ctrl = wp.to_torch(self.manager.get_control().joint_target_q).view(count, -1)
        self.drive_target = self.drive_q if self.ctrl.shape[1] == self.mj.nq else self.drive_v
        self.rb_names = [s.rsplit("/", 1)[-1] for s in self.model.body_label[:self.model.body_count//count]]
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.servo = servo if servo is not None else ServosCfg()
        self.filter = ServoFilter(self.servo, self.device)
        self.servo_age = torch.zeros(count, device=self.device, dtype=torch.long)
        self._set_head_hand_gains()
        delay = draw_delays(self.drives, count, self.generator, self.device, self.servo)
        self.queue = DelayQueue(torch.zeros_like(delay, dtype=torch.float32), delay, self.servo.max_delay)
        limits = np.array([self.mj.joint(n).range for n in self.drives])
        for follower, (driver, multiplier) in self.meta["followers"].items():
            j = self.drives.index(driver)
            low, high = self.mj.joint(follower).range / multiplier
            limits[j] = [max(low, limits[j, 0]), min(high, limits[j, 1])]
        self.lo, self.hi = torch.as_tensor(limits.T, device=self.device, dtype=torch.float32)
        self.effort = torch.tensor([self.meta["parameters"][n]["effort_limit_sim"] for n in self.drives],
                                   device=self.device)
        self.contact_dt = cfg.dt
        self._init_contact_meter()

    def _set_head_hand_gains(self):
        solver = self.solver
        joint = solver.mjc_jnt_to_newton_jnt.numpy()[0]
        names = [self.model.joint_label[i].rsplit("/", 1)[-1] for i in joint]
        gain = wp.to_torch(solver.mjw_model.actuator_gainprm)
        bias = wp.to_torch(solver.mjw_model.actuator_biasprm)
        for a, (j, _) in enumerate(solver.mj_model.actuator_trnid):
            name = names[j]
            if name in HEAD or name in HAND:
                cfg = self.servo.neck if name in HEAD else self.servo.hand
                gain[..., a, 0] = cfg.stiffness
                bias[..., a, 1] = -cfg.stiffness
                bias[..., a, 2] = -cfg.damping

    def _init_contact_meter(self):
        import mujoco
        model = self.solver.mj_model
        shapes = self.solver.mjc_geom_to_newton_shape.numpy()[0]
        labels = [self.model.shape_label[i].rsplit("/", 1)[-1] for i in shapes]
        self.geom_region = torch.tensor([int(self.mj.geom_contype[self.mj.geom(label).id])
                                         for label in labels], device=self.device)
        names = ("retarget_support_floor", "ankle_roll_l_link_geom_1", "ankle_roll_r_link_geom_1")
        if any(name not in labels for name in names):
            raise ValueError("Missing floor or foot collision geom in compiled solver")
        tag = {name: i + 1 for i, name in enumerate(names)}
        self.support_geom = torch.tensor([tag.get(name, 0) for name in labels], device=self.device)
        self.foot_impulse = torch.zeros((self.count, 2), device=self.device)
        self.nominal_support_ns = float(self.mj.body_mass.sum() * abs(self.mj.opt.gravity[2]) * 4 * self.contact_dt)
        self.contact_ids = wp.from_torch(torch.arange(self.solver.mjw_data.contact.geom.shape[0],
                                           device=self.device, dtype=torch.int32))
        self.forces = wp.empty(self.contact_ids.shape, dtype=wp.spatial_vector, device=self.device)
        self.contact_map = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i): int(model.geom_contype[i])
                            for i in range(model.ngeom)}

    def audit(self):
        """Read the actual compiled servo parameters and the GPU solver clock after stepping."""
        m = self.solver.mj_model
        ix = self.solver.mjc_jnt_to_newton_jnt.numpy()[0]
        labels = [self.model.joint_label[i].rsplit("/", 1)[-1] for i in ix]
        actuators = {}
        for a in range(m.nu):
            j = m.actuator_trnid[a, 0]
            v = m.jnt_dofadr[j]
            actuators[labels[j]] = dict(kp=float(m.actuator_gainprm[a, 0]), kd=float(-m.actuator_biasprm[a, 2]),
                armature=float(m.dof_armature[v]), frictionloss=float(m.dof_frictionloss[v]),
                damping=float(m.dof_damping[v]), force_range=m.actuator_forcerange[a].tolist(),
                force_limited=bool(m.actuator_forcelimited[a]))
        gpu_dt = self.solver.mjw_model.opt.timestep.numpy().reshape(-1)
        return dict(actuators=actuators, mass_kg=float(m.body_mass.sum()), input_mass_kg=float(self.mj.body_mass.sum()),
                    coupling_count=m.neq, gpu_solver_substep_s=float(gpu_dt[0]), native_control_hz=1/(4*float(gpu_dt[0])))

    def contact_impulse(self):
        import mujoco_warp as mjw
        d, n = self.solver.mjw_data, self.count
        mjw.contact_force(self.solver.mjw_model, d, self.contact_ids, False, self.forces)
        ids = wp.to_torch(self.contact_ids)
        geom = wp.to_torch(d.contact.geom).long().clamp(0, len(self.geom_region)-1)
        pair = self.geom_region[geom]
        live = ids < wp.to_torch(d.nacon)[0]
        arm_torso = ((pair[:, 0] * pair[:, 1]) == 8) & (pair.max(dim=1).values == 4)
        normal = torch.where(live, wp.to_torch(self.forces)[:, 0].clamp_min(0) * self.contact_dt, 0.)
        world = wp.to_torch(d.contact.worldid).long().clamp(0, n-1)
        self.foot_impulse.add_(foot_ground_impulse(self.support_geom[geom], world, normal, n))
        return normal.new_zeros(n).scatter_reduce_(0, world, torch.where(arm_torso, normal, 0.), reduce="amax")

    def coordinates(self):
        state = self.manager.get_state_0()
        return wp.to_torch(state.joint_q).view(self.count, -1), wp.to_torch(state.joint_qd).view(self.count, -1)

    def reset(self, ids, mj_qpos, hinge_vel=None):
        """mj_qpos uses original model hinge order and wxyz. Reset also flushes solver warm starts."""
        q, v = self.coordinates()
        pose = torch.as_tensor(mj_qpos, device=self.device, dtype=q.dtype)
        r = self.root
        q[ids, r:r+3] = pose[:, :3]
        q[ids, r+3:r+7] = pose[:, [4, 5, 6, 3]]
        q[ids[:, None], self.qix] = pose[:, 7:]
        v[ids] = 0
        if hinge_vel is not None:
            v[ids[:, None], self.vix] = torch.as_tensor(hinge_vel, dtype=v.dtype, device=v.device)
        targets = q[ids[:, None], self.drive_q]
        self.servo_age[ids] = 0
        self.queue.reset(ids, targets)
        self.ctrl[ids[:, None], self.drive_target] = targets
        arts = wp.from_torch(torch.arange(self.count, dtype=torch.int32, device=self.device).view(-1, 1))
        self.manager.invalidate_fk(env_ids=wp.from_torch(ids.to(torch.int32)), articulation_ids=arts)
        self.sim.forward()

    def mj_qpos(self):
        q, _ = self.coordinates()
        root = q[:, self.root:self.root+7]
        return torch.cat((root[:, :3], root[:, [6, 3, 4, 5]], q[:, self.qix]), 1)

    def step(self, command, measure=False):
        command = command.clamp(self.lo, self.hi)
        if self.filter.active:
            command = self.filter.apply(command, self.queue.history[0], self.servo_age)
            self.servo_age += 1
        impulses, actual = [], []
        if measure:
            self.foot_impulse.zero_()
        for _ in range(4):
            target = self.queue.push(command)
            self.ctrl[:, self.drive_target] = target
            self.sim.step(render=False)
            actual.append(target)
            if measure:
                impulses.append(self.contact_impulse())
        return torch.stack(actual, 1), torch.stack(impulses, 1) if measure else None
