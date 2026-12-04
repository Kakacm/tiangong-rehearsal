"""Independent FK audit of pre-existing DEX_RETARGET five-point results."""
import json
import sys

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import fk


class DexArms:
    """Wrap the original EVT2 SEW solver at its shoulder/chest/TCP interface."""
    def __init__(self, root, rig):
        sys.path.insert(0, str(root.resolve()))
        from general_motion_retargeting.evt2_sew_ik import EVT2SEWArm
        from general_motion_retargeting.stereo_sew import stereo_sew_geometry

        self.geometry = stereo_sew_geometry
        self.arms = [EVT2SEWArm(rig.model, limb.side, nominal=rig.stance[limb.arm_q])
                     for limb in rig.limbs]
        self.chest = rig.model.body("waist_pitch_link").id

    def solve(self, rig, data, s, target, hand_rot, anchor, max_step, elbow, reference):
        limb, arm = rig.limbs[s], self.arms[s]
        fk(rig.model, data)
        base_rot = data.xmat[limb.base].reshape(3, 3)
        tcp = rig.model.body(f"{limb.side}_tcp_link").id
        current_anchor = data.site_xpos[limb.tips[1]] if anchor == "index" else data.xpos[limb.base]
        # The solved finger shape is part of this lever arm, as is the hand mounting extrinsic.
        tcp_goal = target + hand_rot @ (base_rot.T @ (data.xpos[tcp] - current_anchor))
        tcp_rot = hand_rot @ base_rot.T @ data.xmat[tcp].reshape(3, 3)
        chest = data.xmat[self.chest].reshape(3, 3)
        shoulder = data.body(f"shoulder_roll_{limb.side[0]}_link").xpos
        # As in the original arm stage, unobserved human elbows use a robot-posture prior.
        ref_elbow = reference.xpos[limb.elbow] if elbow is None else elbow
        ref_wrist = reference.body(f"wrist_pitch_{limb.side[0]}_link").xpos if elbow is None else tcp_goal
        geometry = self.geometry(shoulder, ref_elbow, ref_wrist, chest)
        swivel = geometry["angle"] if geometry["valid"] else arm.nominal_sew
        previous = data.qpos[limb.arm_q].copy() if max_step is not None else None
        result = arm.solve(chest.T @ (tcp_goal - shoulder), chest.T @ tcp_rot, swivel,
                           project=True, previous=previous, max_step=max_step if max_step is not None else 0.35)
        if len(result["solutions"]):
            data.qpos[limb.arm_q] = result["solutions"][0]
        return result["status"]


def audit(root, window, config_path):
    from .pipeline import stats
    # Use the same named sensor offsets and raw-to-world transforms as the original solver.
    sys.path.insert(0, str(root.resolve()))
    from general_motion_retargeting.head_anchor_targets import HeadAnchorConfig, TargetBuilder

    config = HeadAnchorConfig.from_dict(json.loads(config_path.read_text()))
    builder = TargetBuilder(config)
    xml = root / "assets/dex_evt_2/urdf/dex_evt.xml"
    m = mj.MjModel.from_xml_path(str(xml))
    d = mj.MjData(m)
    with np.load(window, allow_pickle=False) as z:
        if "raw_noitom" in z:
            poses, names = z["raw_noitom"], z["names"].tolist()
            clock = z["source_relative_time_s"]
        else:
            poses, names = z["human_raw"], z["human_names"].tolist()
            clock = z["timestamp_ns"]
        qpos = z["qpos"]
    n = len(qpos)
    if (not n or qpos.shape != (n, m.nq) or poses.shape != (n, len(names), 7)
            or clock.shape != (n,) or not np.isfinite(qpos).all() or np.any(np.diff(clock) <= 0)):
        raise ValueError("incompatible DEX model, timestamps or paired raw observations")
    roles = ("eye", "left_hand", "right_hand", "left_foot", "right_foot")
    offsets = {}
    for role in roles:
        spec = config.robot_frames[role]
        quat = np.asarray(spec["quaternion_wxyz"])
        offsets[role] = (m.body(spec["body"]).id, np.asarray(spec["position"]),
                         Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix())
    results = {role: {"world_mm": [], "world_deg": [], "physical_eye_local_mm": [],
                     "head_centered_world_axes_mm": []} for role in roles}
    for q, row in zip(qpos, poses):
        d.qpos[:] = q
        mj.mj_forward(m, d)
        obs = {name: (x[:3], x[3:]) for name, x in zip(names, row)}
        # The trajectory_cc archive can name semantic roles instead of underlying raw bodies.
        for role in roles:
            body = config.human_frames[role]["body"]
            if body not in obs and role in obs:
                obs[body] = obs[role]
        human = builder.build(obs)
        robot = {}
        for role, (body, shift, axes) in offsets.items():
            rot = d.xmat[body].reshape(3, 3)
            robot[role] = (d.xpos[body] + rot @ shift, rot @ axes)
        eye = human["eye"]
        eye_pos, eye_rot = robot["eye"]
        for role in roles:
            pos, rot = robot[role]
            target = human[role]
            r = results[role]
            r["world_mm"].append(1000 * np.linalg.norm(pos - target.position))
            r["world_deg"].append(np.degrees(Rotation.from_matrix(rot.T @ target.rotation).magnitude()))
            delta = eye_rot.T @ (pos - eye_pos) - eye.rotation.T @ (target.position - eye.position)
            r["physical_eye_local_mm"].append(1000 * np.linalg.norm(delta))
            r["head_centered_world_axes_mm"].append(1000*np.linalg.norm(
                (pos-eye_pos) - (target.position-eye.position)))
    return dict(window=str(window.resolve()), model=str(xml.resolve()), config=str(config_path.resolve()),
                frames=n, reference="physical semantic frames before solver filters or workspace projection",
                roles={r: {k: stats(v) for k, v in groups.items()} for r, groups in results.items()})
