"""Five-joint camera IK on a planted Tiangong, before either arm is solved."""
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy import sparse
from scipy.spatial.transform import Rotation

from .fingertips import cross_matrix
from .head import CAMERA, NECK, camera_path
from .head_waist import two_way_track
from .segments import registration
from .temporal import linear_projection
from .chest import ChestGeometry
from .joint_rates import rated_speeds


WAIST_RANGE = (45., 25., -10., 40.)
WAIST_ACCEL_DEG_S2 = (300., 150., 150.)  # r3.1 numerical envelope, no rated acceleration in the URDF.
SMOOTH_TIME_S = .1
# Residual scales, with angles in radians and position in metres.
POSITION_WEIGHT, LEAN_WEIGHT, ROLL_WEIGHT, YAW_WEIGHT = .012, .065, .004, .065


def optical_angles(rotation):
    return (np.arcsin(np.clip(-rotation[..., 2, 2], -1., 1.)),
            np.arctan2(rotation[..., 2, 0], -rotation[..., 2, 1]))


def rule_pose(rotation, limits):
    pitch, roll = optical_angles(rotation)
    yaw = np.arctan2(rotation[..., 1, 2], rotation[..., 0, 2])
    lean = np.clip(np.minimum(np.maximum(np.deg2rad(15.), pitch-np.deg2rad(45.)), pitch+np.deg2rad(15.)),
                   *limits[2])
    neck_yaw = np.clip(yaw, -np.pi/6, np.pi/6)
    return np.clip(np.stack((yaw-neck_yaw, -roll, lean, neck_yaw, pitch-lean), axis=-1), *limits.T)


def time_average(times, path, half_width):
    """Average the piecewise linear path over ±half_width with constant endpoints."""
    delta = np.diff(times)
    integral = np.vstack((np.zeros(path.shape[1]), np.cumsum((path[1:]+path[:-1])*.5*delta[:, None], axis=0)))
    def primitive(x):
        clipped = np.clip(x, times[0], times[-1])
        i = np.clip(np.searchsorted(times, clipped, side="right")-1, 0, len(times)-2)
        h = (clipped-times[i])[:, None]
        area = integral[i]+h*(path[i]+.5*h*(path[i+1]-path[i])/delta[i, None])
        return area+(x-clipped)[:, None]*np.where((x < times[0])[:, None], path[0], path[-1])
    return (primitive(times+half_width)-primitive(times-half_width))/(2*half_width)


def acceleration_track(times, path, bounds, speeds, accelerations, minimum=None):
    dt = np.diff(times)
    if len(dt) < 2:
        return path
    n = len(path)
    velocity = sparse.diags((-1/dt, 1/dt), (0,1), shape=(n-1,n))
    rate_dt = (dt[1:]+dt[:-1])*.5
    accel = sparse.diags((-1/rate_dt,1/rate_dt),(0,1),shape=(n-2,n-1)) @ velocity
    eye = sparse.eye(n)
    diff = sparse.vstack((velocity,-velocity,accel,-accel))
    matrix = sparse.vstack((sparse.hstack((diff,sparse.csr_matrix(diff.shape))),
                            sparse.hstack((eye,-eye)),sparse.hstack((-eye,-eye)))).tocsr()
    result = path.copy()
    for j, target in enumerate(path.T):
        floor = np.full(n,bounds[j,0]) if minimum is None else np.maximum(bounds[j,0],minimum[:,j])
        if (np.max(np.abs(accel @ target)) <= accelerations[j]+1e-10 and
                np.max(np.abs(velocity @ target)) <= speeds[j]+1e-10 and np.all(target >= floor)):
            continue
        rhs = np.r_[np.full(2*(n-1),speeds[j]),np.full(2*(n-2),accelerations[j]),target,-target]
        fit = linear_projection(np.r_[np.zeros(n),np.ones(n)], A_ub=matrix,b_ub=rhs,
                      bounds=list(zip(floor,np.full(n,bounds[j,1])))+[(0,None)]*n)
        if not fit.success:
            raise ValueError(f"camera acceleration fit failed: {fit.message}")
        result[:,j] = fit.x[:n]
    return result


class CameraChain:
    def __init__(self, rig, neck_speed, rates=None):
        waist, self.arm_rates = rated_speeds() if rates is None else rates
        self.rig, waist_bounds, speeds = rig.waist_configuration(WAIST_RANGE, np.degrees(waist))
        model = rig.model
        self.joints = np.r_[self.rig.waist_joints, [model.joint(name).id for name in NECK]]
        self.q = model.jnt_qposadr[self.joints]
        self.bounds = np.vstack((waist_bounds, model.jnt_range[self.joints[-2:]]))
        self.speeds = np.r_[speeds, np.minimum(np.deg2rad([90., 60.]), neck_speed)]
        self.accelerations = np.r_[np.deg2rad(WAIST_ACCEL_DEG_S2), self.speeds[-2:]/SMOOTH_TIME_S]
        self.data = rig.data()
        self.camera = model.body(CAMERA).id
        self.chest = ChestGeometry(rig)

    def pose(self, angles):
        self.data.qpos[self.q] = angles
        mj.mj_kinematics(self.rig.model, self.data)
        return self.data.xmat[self.camera].reshape(3, 3), self.data.xpos[self.camera]

    def fit(self, rotation, center, rule, start):
        def residual(q):
            rot, pos = self.pose(q)
            omega = Rotation.from_matrix(rot @ rotation.T).as_rotvec()
            return np.r_[omega, POSITION_WEIGHT*(pos-center), LEAN_WEIGHT*(q[2]-rule[2]),
                         ROLL_WEIGHT*(q[1]-rule[1]), YAW_WEIGHT*(q[0]-rule[0])]
        def jacobian(q):
            rot, pos = self.pose(q)
            v = Rotation.from_matrix(rot @ rotation.T).as_rotvec()
            angle = np.linalg.norm(v)
            cross = cross_matrix(v)
            coef = 1./12 if angle < 1e-4 else (1.-.5*angle/np.tan(.5*angle))/angle**2
            log_jac = np.eye(3)-.5*cross + coef*(cross @ cross)
            axes = self.data.xaxis[self.joints]
            dp = np.cross(axes, pos-self.data.xanchor[self.joints]).T
            return np.vstack((log_jac @ axes.T, POSITION_WEIGHT*dp, [0., 0., LEAN_WEIGHT, 0., 0.],
                              [0., ROLL_WEIGHT, 0., 0., 0.], [YAW_WEIGHT, 0., 0., 0., 0.]))
        result = least_squares(residual, np.clip(start, *self.bounds.T), jac=jacobian, bounds=self.bounds.T,
                               max_nfev=35, ftol=1e-7, gtol=1e-9, xtol=1e-8)
        return result.x

    def track(self, rotation, position, times, hands=None, observed=None):
        valid_r = np.isfinite(rotation).all(axis=(1, 2))
        valid_p = np.isfinite(position).all(1)
        pitch, _ = optical_angles(rotation[valid_r])
        nominal = np.clip([0., 0., np.pi/12, 0., pitch.mean()], *self.bounds.T)
        center = self.pose(nominal)[1].copy()
        g = registration(rotation, position, center)
        human = np.tile(np.eye(4), (len(times), 1, 1))
        human[:, :3, :3] = g[:3, :3] @ rotation
        human[:, :3, 3] = position @ g[:3, :3].T+g[:3, 3]
        valid = valid_r & valid_p
        rule = rule_pose(human[:, :3, :3], self.bounds)
        if hands is not None:
            lean = rule[:,2:3].copy()
            for t in np.flatnonzero(valid):
                lean[t,0] = self.chest.lean(self,rule[t],hands[t],observed[t])
            # Anticipate a short close approach instead of averaging the clearance peak away.
            lean = np.interp(times,times[valid],lean[valid,0])[:,None]
            lean = acceleration_track(times,lean,self.bounds[2:3],self.speeds[2:3],self.accelerations[2:3],
                                      minimum=lean)[:,0]
            rule[:,4] = np.clip(rule[:,4]+rule[:,2]-lean, *self.bounds[4])
            rule[:,2] = lean
        poses, robot = self._pass(human, times, rule, valid)
        shift = (robot[valid,:3,3]-human[valid,:3,3]).mean(axis=0)
        g[:3,3] += shift
        human[:,:3,3] += shift
        poses, robot = self._pass(human, times, rule, valid)
        return g, human, poses, robot

    def _pass(self, human, times, rule, valid):
        desired = np.full((len(times), 5), np.nan)
        last = None
        for t in np.flatnonzero(valid):
            start = rule[t] if last is None else desired[last]+rule[t]-rule[last]
            desired[t] = self.fit(human[t, :3, :3], human[t, :3, 3], rule[t], start)
            last = t
        angles = two_way_track(desired, valid, times, self.bounds, self.speeds)
        if len(times) > 1:
            angles = time_average(times, angles, SMOOTH_TIME_S)
            # Transfer the smoothed-away pitch back from neck to waist where the hand rule needs it.
            minimum = np.interp(times,times[valid],rule[valid,2])[:,None]
            lean = acceleration_track(times,angles[:,2:3],self.bounds[2:3],self.speeds[2:3],
                                      self.accelerations[2:3],minimum=minimum)[:,0]
            angles[:,4] = np.clip(angles[:,4]+angles[:,2]-lean,*self.bounds[4])
            angles[:,2] = lean
            angles = acceleration_track(times,angles,self.bounds,self.speeds,self.accelerations)
        poses = np.tile(self.rig.stance, (len(times), 1))
        # Communicate angles on a nanoradian grid between independent nonlinear solvers.
        poses[:, self.q] = np.round(angles,9) + 0.
        return poses, camera_path(self.rig, poses)
