"""Time-continuous seven-joint IK with the fitted fingers and camera chain fixed."""
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .groot2 import IndexArmIK, geometric_seed
from .kinematics import fk
from .self_collision import resolve_self_contacts
from .temporal import smooth_arms
from .tip_projection import project_fingertips

MARGIN = np.deg2rad(10.)
JUMP_FRACTION = .5


class ContinuousArmIK(IndexArmIK):
    index_weight = thumb_weight = 30.
    palm_weight = .045 / np.sqrt(2.)
    wrist_weight = .18
    clearance_m = .005
    clearance_weight = 28.
    barrier_weight = 1.6

    def __init__(self, rig, side, chest):
        super().__init__(rig, side)
        self.inferred_elbow_weight = .05
        extra = chest.extra_geoms[side]
        self.torso_geoms = np.r_[self.torso_geoms, np.full(len(extra), chest.geom)]
        self.arm_geoms = np.r_[self.arm_geoms, extra]
        self.pair_bounds = self.model.geom_rbound[self.torso_geoms]+self.model.geom_rbound[self.arm_geoms]
        self.shoulder = chest.shoulder[side]
        self.wrist = self.model.body(f"wrist_pitch_{self.limb.side[0]}_link").id
        self.pole = np.array([0., .32 if side == 0 else -.32, -1.])
        self.eye = np.eye(7)
        self.geom_side = rig.clearance.geom_side
        self.with_peer = False
        self.other_cache = None

    def set_frame(self,pose,points):
        super().set_frame(pose,points)
        self.other_cache = None

    def interarm(self,x):
        if not self.with_peer:
            return 0.,self.eye[0]*0.
        if self.other_cache is not None and np.array_equal(x,self.other_cache[0]):
            return self.other_cache[1:]
        d = self.data
        mj.mj_collision(self.model,d)
        pairs = d.contact.geom
        side = self.geom_side[pairs]
        idx = np.flatnonzero((side[:,0]>=0) & (side[:,1]>=0) & (side[:,0]!=side[:,1]) & (d.contact.dist<0.))
        depth, grad = 0., np.zeros(7)
        if len(idx):
            j = idx[np.argmin(d.contact.dist[idx])]
            a,b = pairs[j]
            info = d.contact[j]
            depth = -info.dist
            mj.mj_jac(self.model,d,self.jp,None,info.pos,self.model.geom_bodyid[a])
            ja = self.jp[:,self.limb.arm_v]
            mj.mj_jac(self.model,d,self.jp,None,info.pos,self.model.geom_bodyid[b])
            grad = info.frame[:3] @ (ja-self.jp[:,self.limb.arm_v])
        self.other_cache = (x.copy(),depth,grad)
        return depth,grad

    def swivel(self, jacobian):
        d = self.data
        shoulder = d.xpos[self.shoulder]
        arm = d.xpos[self.wrist]-shoulder
        length = max(np.linalg.norm(arm),1e-8)
        axis = arm/length
        project = np.eye(3)-np.outer(axis,axis)
        elbow = d.xpos[self.limb.elbow]-shoulder
        pole = d.xmat[self.torso].reshape(3,3) @ self.pole
        def direction(v):
            p = project @ v
            norm = max(np.linalg.norm(p),.01)
            return p/norm, norm
        actual, ea = direction(elbow)
        target, ep = direction(pole)
        if not jacobian:
            return .032*(actual-target)
        def body_jac(b):
            mj.mj_jacBody(self.model,d,self.jp,None,b)
            return self.jp[:,self.limb.arm_v]
        origin = body_jac(self.shoulder)
        axis_jac = project @ (body_jac(self.wrist)-origin)/length
        def projected_jac(v, unit, norm, j):
            dp = project @ j - (axis @ v)*axis_jac - np.outer(axis,v @ axis_jac)
            return (np.eye(3)-np.outer(unit,unit)) @ dp/norm
        return .032*(projected_jac(elbow,actual,ea,body_jac(self.limb.elbow)-origin)-
                     projected_jac(pole,target,ep,np.zeros((3,7))))

    def optimize(self, seeds, bounds, previous, weight):
        lo, hi = self.limb.arm_limits
        lower, upper = bounds
        if np.any(lower > upper+1e-10):
            raise ValueError("infeasible temporal arm bounds")
        free = upper-lower > 1e-10
        center = np.clip((upper+lower)*.5,lo,hi)
        if not free.any():
            return center
        def expand(y):
            x = center.copy()
            x[free] = y
            return x
        def residual(y):
            x = expand(y)
            base = super(ContinuousArmIK,self).residual(x)
            return np.r_[base,self.barrier_weight*(np.minimum(x-lo-MARGIN,0.)+np.maximum(x-hi+MARGIN,0.)),
                         self.swivel(False), .025*x[6], 40.*self.interarm(x)[0],weight*(x-previous)]
        def jac(y):
            x = expand(y)
            base = super(ContinuousArmIK,self).jacobian(x)
            barrier = self.barrier_weight*np.diag((np.minimum(x-lo,hi-x)<MARGIN).astype(float))
            return np.vstack((base,barrier,self.swivel(True),.025*self.eye[6],40.*self.interarm(x)[1],weight*self.eye))[:,free]
        best, cost = None, np.inf
        for i, seed in enumerate(seeds):
            initial = np.clip(seed[free],lower[free],upper[free])
            if best is not None and np.max(np.abs(initial-best.x)) < .015:
                continue
            fit = least_squares(residual,initial,jac=jac,bounds=(lower[free],upper[free]),max_nfev=35,
                                ftol=1e-7,xtol=1e-8,gtol=1e-9)
            if fit.cost < cost-1e-11:
                best,cost = fit,fit.cost
            if i == 0 and len(seeds) > 1:
                self.pose(expand(fit.x))
                tip_error = np.linalg.norm(self.data.site_xpos[self.limb.tips[:2]]-self.points[[4,8]],axis=1).max()
                if np.max(np.abs(seeds[0]-seeds[1])) < .05 or (tip_error < .001 and fit.cost < .004):
                    break
        return np.clip(np.round(expand(best.x),8)+0.,lower,upper)

    def posture_cost(self,x):
        residual = self.residual(x)
        lo,hi = self.limb.arm_limits
        barrier = self.barrier_weight*np.maximum(0.,MARGIN-np.minimum(x-lo,hi-x))
        swing = self.swivel(False)
        return residual@residual+barrier@barrier+swing@swing+(.025*x[6])**2


def branch_candidates(rig, solver, side, targets, hand, rotations, geometric, dex, times, rates, observed):
    """Select continuous IK branches before imposing individual frame velocity bounds."""
    limb, cols = solver.limb,solver.limb.arm_q
    anchors = [observed[0]]
    for t in observed[1:]:
        if times[t]-times[anchors[-1]] >= .4:
            anchors.append(t)
    if anchors[-1] != observed[-1]:
        anchors.append(observed[-1])
    data,reference = rig.data(),rig.data()
    candidates, costs = [],[]
    for i,t in enumerate(anchors):
        points = targets.points[t,side]
        solver.set_frame(hand[t],points)
        axis = points[8]-points[4]
        axis = axis/max(np.linalg.norm(axis),1e-8)
        seeds = [geometric[t,cols]]
        reference.qpos[:] = hand[t]
        fk(rig.model,reference)
        for angle in (75.,-75.,150.,-150.):
            rot = Rotation.from_rotvec(np.deg2rad(angle)*axis).as_matrix() @ rotations[t,side]
            data.qpos[:] = hand[t]
            if dex is None:
                limb.solve_arm(data,points[8],rot,"index")
            else:
                dex.solve(rig,data,side,points[8],rot,"index",None,None,reference)
            seeds.append(data.qpos[cols].copy())
        if i:
            seeds.extend(candidates[-1][np.argsort(costs[-1],kind="stable")[:2]])
        choices, local = [],[]
        for seed in seeds:
            x = solver.optimize([seed],limb.arm_limits,rig.stance[cols],.007)
            loss = solver.posture_cost(x)+np.sum((.007*(x-rig.stance[cols]))**2)
            match = next((j for j,q in enumerate(choices) if np.max(np.abs(q-x)) < .2),None)
            if match is None:
                choices.append(x)
                local.append(loss)
            elif loss < local[match]-1e-11:
                choices[match],local[match] = x,loss
        choices = np.asarray(choices)
        local = np.asarray(local)
        candidates.append(choices)
        costs.append(local)
    return np.asarray(anchors),candidates,costs


def choose_guide(rig, side, hand, times, rates, branch, other=None):
    anchors,candidates,local_costs = branch
    costs,parents = [],[]
    d = rig.data()
    for i,(t,choices,local) in enumerate(zip(anchors,candidates,local_costs)):
        local = local.copy()
        if other is not None:
            d.qpos[:] = hand[t]
            d.qpos[rig.limbs[1-side].arm_q] = other[t]
            for j,q in enumerate(choices):
                d.qpos[rig.limbs[side].arm_q] = q
                fk(rig.model,d)
                mj.mj_collision(rig.model,d)
                sides = rig.clearance.geom_side[d.contact.geom]
                mask = (sides[:,0]>=0) & (sides[:,1]>=0) & (sides[:,0]!=sides[:,1])
                dep = -d.contact.dist[mask].min(initial=0.)
                local[j] += (65.*dep)**2
        if i:
            dt = times[t]-times[anchors[i-1]]
            delta = choices[:,None]-candidates[i-1][None]
            excess = np.maximum(0.,np.abs(delta)-JUMP_FRACTION*rates*dt)
            transitions = costs[-1]+(.018/dt)*(delta**2).sum(axis=2)+4.*(excess**2).sum(axis=2)
            parent = np.argmin(transitions,axis=1)
            local += transitions[np.arange(len(local)),parent]
            parents.append(parent)
        costs.append(local)
    indices = [int(costs[-1].argmin())]
    for parent in reversed(parents):
        indices.append(parent[indices[-1]])
    path = np.array([c[j] for c,j in zip(candidates,reversed(indices))])
    return np.column_stack([np.interp(times,times[anchors],series) for series in path.T])


def speed_ratio(poses, cols, times, rates):
    speed = np.zeros((len(poses),*cols.shape))
    speed[1:] = np.abs(np.diff(poses[:,cols],axis=0))/np.diff(times)[:,None,None]
    return speed/rates


def checked_rates(poses, cols, times, rates):
    ratio = speed_ratio(poses,cols,times,rates)
    if not np.isfinite(ratio).all() or ratio.max() > 1.+1e-7:
        raise ValueError(f"arm exceeds URDF velocity: maximum ratio {ratio.max():.8f}")
    return ratio


def solve(rig, targets, hand, rotations, dex, times, chest, rates, status):
    geometric, _ = geometric_seed(rig,targets,hand,rotations,dex,None,status)
    if dex is not None:
        from .dex import DexArms
        dex = DexArms(dex,rig)
    solvers = [ContinuousArmIK(rig,s,chest) for s in range(2)]
    result = hand.copy()
    cols = np.stack([limb.arm_q for limb in rig.limbs])
    guides,branches = [],[]
    for s,solver in enumerate(solvers):
        knots = np.flatnonzero(targets.valid[:,s])
        branch = branch_candidates(rig,solver,s,targets,hand,rotations,geometric,dex,times,rates[s],knots) if len(knots) else None
        branches.append(branch)
        guides.append(choose_guide(rig,s,hand,times,rates[s],branch) if branch else hand[:,cols[s]])
    for s in (1,0):
        if branches[s]:
            guides[s] = choose_guide(rig,s,hand,times,rates[s],branches[s],guides[1-s])
    for s in range(2):
        result[:,cols[s]] = guides[s]
    for s, solver in enumerate(solvers):
        limb, c = solver.limb, cols[s]
        knots = np.flatnonzero(targets.valid[:,s])
        if not len(knots):
            continue
        guide = guides[s]
        solver.with_peer = True
        previous, last = rig.stance[c], 0 if knots[0] else None
        for t in knots:
            lo,hi = limb.arm_limits.copy()
            if last is not None:
                span = (times[t]-times[last])*rates[s]
                lo,hi = np.maximum(previous-span,lo),np.minimum(previous+span,hi)
            solver.set_frame(result[t],targets.points[t,s])
            sew = np.round(geometric[t,c],8)
            seeds = [guide[t],previous,sew] if last is not None else [guide[t],sew,previous]
            # The sum of two quadratic penalties has the same minimizer as this weighted reference.
            w_prev = .15 if last is not None else .008
            w_guide = .13
            ref = (w_prev**2*previous+w_guide**2*guide[t])/(w_prev**2+w_guide**2)
            previous = solver.optimize(seeds,(lo,hi),ref,np.hypot(w_prev,w_guide))
            result[t,c] = previous
            last = t
        if knots[0]:
            # The first observed IK solve used the standing arm at t=0 as its velocity anchor.
            result[0,c] = rig.stance[c]
            knots = np.r_[0,knots]
        for j in c:
            result[:,j] = np.interp(times,times[knots],result[knots,j])
    flat_rates = rates.ravel()
    pairs = [(chest.geom,g) for group in chest.extra_geoms for g in group]
    result = resolve_self_contacts(rig,targets,result,flat_rates,lock_hand=True,extra_pairs=pairs)
    result = smooth_arms(rig,targets,result,times,flat_rates)
    result = resolve_self_contacts(rig,targets,result,flat_rates,lock_hand=True,extra_pairs=pairs)
    result = project_fingertips(rig,targets,result,times,flat_rates,extra_pairs=pairs,
                                protect_margin=MARGIN,pinch_priority=True)
    ratio = checked_rates(result,cols,times,rates)
    jump = (ratio > JUMP_FRACTION+1.e-7).any(axis=(1,2))
    windows = np.zeros_like(jump)
    for t in np.flatnonzero(jump):
        windows[max(0,t-5):t+6] = True
    # Share computation on overlapping windows; accept or mask each original ±5 window separately.
    for a,b in np.flatnonzero(np.diff(np.r_[False,windows,False])).reshape(-1,2):
        trial = result[a:b].copy()
        # The closest rate-bounded guide anticipates a branch change from both directions.
        left,right = max(0,a-1),min(len(times),b+1)
        anchor = result[left:right,cols]
        low,high = anchor.copy(),anchor.copy()
        for t in range(1,len(anchor)):
            span = JUMP_FRACTION*rates*(times[left+t]-times[left+t-1])
            low[t],high[t] = np.minimum(low[t],low[t-1]+span),np.maximum(high[t],high[t-1]-span)
        for t in range(len(anchor)-2,-1,-1):
            span = JUMP_FRACTION*rates*(times[left+t+1]-times[left+t])
            low[t],high[t] = np.minimum(low[t],low[t+1]+span),np.maximum(high[t],high[t+1]-span)
        local_guide = ((low+high)*.5)[a-left:b-left]
        trial[:,cols] = local_guide
        feasible = True
        for s,solver in enumerate(solvers):
            c = cols[s]
            previous = result[max(0,a-1),c]
            for t in range(a,b):
                lo,hi = solver.limb.arm_limits.copy()
                if t:
                    span = JUMP_FRACTION*rates[s]*(times[t]-times[t-1])
                    lo,hi = np.maximum(lo,previous-span),np.minimum(hi,previous+span)
                if b < len(times):
                    span = JUMP_FRACTION*rates[s]*(times[b]-times[t])
                    lo,hi = np.maximum(lo,result[b,c]-span),np.minimum(hi,result[b,c]+span)
                if np.any(lo > hi+1e-10):
                    feasible = False
                    break
                if targets.valid[t,s]:
                    solver.set_frame(trial[t-a],targets.points[t,s])
                    guide = local_guide[t-a,s]
                    ref = (.24**2*previous+.22**2*guide)/(.24**2+.22**2)
                    previous = solver.optimize([previous,guide,result[t,c]],(lo,hi),ref,np.hypot(.24,.22))
                else:
                    previous = np.clip(result[t,c],lo,hi)
                trial[t-a,c] = previous
            if not feasible:
                break
        if feasible:
            result[a:b] = trial
    if jump.any():
        ratio = checked_rates(result,cols,times,rates)
        edge_rates = np.minimum(1.,np.maximum(JUMP_FRACTION,ratio[1:]))*rates
        edge_rates = edge_rates.reshape(-1,len(flat_rates))
        result = resolve_self_contacts(rig,targets,result,edge_rates,lock_hand=True,extra_pairs=pairs)
        result = project_fingertips(rig,targets,result,times,edge_rates,extra_pairs=pairs,
                                    protect_margin=MARGIN,pinch_priority=True)
    ratio = checked_rates(result,cols,times,rates)
    fast = (ratio > JUMP_FRACTION+1e-7).any(axis=(1,2))
    failed = fast.copy()
    data = rig.data()
    sites = np.stack([l.tips[:2] for l in rig.limbs])
    for t in np.flatnonzero(windows):
        data.qpos[:] = result[t]
        mj.mj_kinematics(rig.model,data)
        err = np.linalg.norm(data.site_xpos[sites]-targets.points[t][:,[4,8]],axis=2)
        failed[t] |= np.any(err[targets.valid[t]]>.020)
    masked = fast.copy()
    for t in np.flatnonzero(jump):
        interval = slice(max(0,t-5),t+6)
        if failed[interval].any():
            masked[interval] = True
    return result, masked, jump
