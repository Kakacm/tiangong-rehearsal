"""Seeded actuator, contact and disturbance randomization in the physical simulator."""

import torch
import warp as wp


PUSH_HALF = (0.7, 0.5, 0.2, 0.52, 0.52, 0.78)


def draw_push(count, generator, device, scale=1.0):
    samples = torch.rand((count, 6), generator=generator, device=device) * 2 - 1
    return samples * samples.new_tensor(PUSH_HALF) * scale


class DomainRandomization:
    def __init__(self, env, nominal, seed):
        from newton import ModelFlags

        self.env = env
        dev, n = env.device, env.count
        self.nominal = nominal
        self.g = torch.Generator(device=dev).manual_seed(seed)
        rand = lambda *shape: torch.rand(shape, generator=self.g, device=dev)
        randn = n - nominal
        self.offset = torch.zeros(n, 43, device=dev)
        self.offset[nominal:, :29] = (rand(randn, 29) * 2 - 1) * 0.01
        self.com = torch.zeros(n, 3, device=dev)
        self.com[nominal:] = (rand(randn, 3) * 2 - 1) * torch.tensor([0.025, 0.05, 0.05], device=dev)
        gains = torch.ones(n, 8, device=dev)
        gains[nominal:] = 0.75 + 0.5 * rand(randn, 8)
        bodies = len(env.rb_names)
        buckets = 0.3 + 1.3 * rand(64)
        body_mu = torch.ones(n, bodies, device=dev)
        body_mu[nominal:] = buckets[torch.randint(64, (randn, bodies), generator=self.g, device=dev)]
        model = env.model
        geom_body = wp.to_torch(model.shape_body).view(n, -1)
        body_columns = (geom_body % bodies).long()
        mu = body_mu.gather(1, body_columns)
        mu = torch.where(geom_body < 0, 1.0, mu)
        wp.to_torch(model.shape_material_mu).view(n, -1).copy_(mu)
        pelvis = env.rb_names.index("pelvis")
        wp.to_torch(model.body_com).view(n, bodies, 3)[:, pelvis] += self.com
        env.solver.notify_model_changed(ModelFlags.SHAPE_PROPERTIES | ModelFlags.BODY_INERTIAL_PROPERTIES)
        # Imported MJCF position actuators carry combined kp/kv in their native gain/bias arrays.
        solver = env.solver
        mw, m = solver.mjw_model, solver.mj_model

        def per_world(name):
            arr = getattr(mw, name)
            if arr.shape[0] == 1 and n != 1:
                tensor = wp.to_torch(arr).repeat(n, *([1] * (wp.to_torch(arr).ndim - 1))).contiguous()
                expanded = wp.from_torch(tensor, dtype=arr.dtype)
                setattr(mw, name, expanded)
                arr = expanded
            return wp.to_torch(arr)

        gain, bias = per_world("actuator_gainprm"), per_world("actuator_biasprm")
        ji = solver.mjc_jnt_to_newton_jnt.numpy()[0]
        names = [model.joint_label[i].rsplit("/", 1)[-1] for i in ji]
        ankles = ["ankle_pitch_l_joint", "ankle_roll_l_joint", "ankle_pitch_r_joint", "ankle_roll_r_joint"]
        actuators = [next(a for a in range(m.nu) if names[m.actuator_trnid[a, 0]] == j) for j in ankles]
        base_k = torch.tensor([env.meta["parameters"][j]["stiffness"] for j in ankles], device=dev)
        base_d = torch.tensor([env.meta["parameters"][j]["damping"] for j in ankles], device=dev)
        gain[:, actuators, 0] = gains[:, :4] * base_k
        bias[:, actuators, 1] = -gains[:, :4] * base_k
        bias[:, actuators, 2] = -gains[:, 4:] * base_d
        # Audit the readback of material / COM changes from the actual solver.
        shape = solver.mjc_geom_to_newton_shape.numpy()[0]
        physical_mu = wp.to_torch(mw.geom_friction)[..., 0]
        compiled_bodies = solver.mjc_body_to_newton.numpy()[0]
        pelvis_mj = next(
            i for i, b in enumerate(compiled_bodies) if b >= 0 and env.rb_names[b % bodies] == "pelvis"
        )
        com_actual = wp.to_torch(mw.body_ipos)[:, pelvis_mj]
        nominal_com = env.mj.body("pelvis").ipos
        self.audit = {
            "friction_error": float((physical_mu - mu[:, shape]).abs().max()),
            "com_error": float(
                (com_actual - self.com - torch.as_tensor(nominal_com, device=dev)).abs().max()
            ),
            "gain_error": float((gain[:, actuators, 0] - gains[:, :4] * base_k).abs().max()),
        }
        if max(self.audit.values()) > 1e-4:
            raise RuntimeError(f"Unapplied physical randomization {self.audit}")
        self.context = torch.cat((self.offset * 100, self.com * 20, gains - 1, body_mu - 1), dim=-1)
        self.timer = torch.randint(50, 151, (n,), generator=self.g, device=dev)
        self.timer[:nominal] = 1_000_000
        self.push_count = 0

    def reset_delays(self, ids, generator):
        from ..env import draw_delays
        env = self.env
        env.queue.delay[ids] = draw_delays(env.drives, len(ids), generator, env.device, env.servo)

    def push(self, scale=1.0):
        e = self.env
        self.timer -= 1
        ids = (self.timer <= 0).nonzero().flatten()
        delta = torch.zeros(e.count, 6, device=e.device)
        if len(ids):
            delta[ids] = draw_push(len(ids), self.g, e.device, scale)
            _, vel = e.coordinates()
            vel[ids, :6] += delta[ids]
            arts = wp.from_torch(torch.arange(e.count, device=e.device, dtype=torch.int32).view(-1, 1))
            e.manager.invalidate_fk(env_ids=wp.from_torch(ids.int()), articulation_ids=arts)
            e.sim.forward()
            self.timer[ids] = torch.randint(50, 151, (len(ids),), device=e.device, generator=self.g)
            self.push_count += len(ids)
        return delta
