"""Angle metrics in radians, with equal source-episode weight and per-side visibility."""
import numpy as np


def error_summary(delta,mask,source,detail=True):
    x=np.asarray(delta,dtype=np.float64).reshape(-1,2,6)
    mask=np.broadcast_to(mask,x.shape[:2])
    if not mask.any():
        return dict(hand_observations=0,sources=0,rmse_rad=None,mae_rad=None)
    if not np.isfinite(x[mask]).all():
        raise ValueError("Nonfinite angle on a measured frame")
    labels=np.broadcast_to(np.asarray(source)[:,None],mask.shape)[mask]
    ids,inv,count=np.unique(labels,return_inverse=True,return_counts=True)
    w=1./count[inv]
    v=x[mask]
    res=dict(hand_observations=int(len(w)),sources=len(ids),
             rmse_rad=float(np.sqrt(np.average(np.mean(v*v,axis=-1),weights=w))),
             mae_rad=float(np.average(np.mean(np.abs(v),axis=-1),weights=w)))
    if detail:
        per=[]
        for s in range(2):
            ok=mask[:,s]
            if not ok.any():
                per.extend([None]*6)
                continue
            _,i,n=np.unique(source[ok],return_inverse=True,return_counts=True)
            per.extend(np.sqrt(np.average(x[ok,s]**2,axis=0,weights=1./n[i])).tolist())
        res["per_joint_rmse_rad"]=per
    return res


def visibility_metrics(robot,human,reference,visible,next_visible,sources,alive=None,other_reference=None):
    vis=np.asarray(visible,dtype=bool)
    visible_target=vis & next_visible
    ra,ha=(np.ones(len(vis),bool),)*2 if alive is None else alive
    other=reference if other_reference is None else other_reference
    subsets={"all":np.ones(len(vis),bool),"both":vis.all(1),"one":vis.sum(1)==1,
             "left_only":vis[:,0]&~vis[:,1],"right_only":~vis[:,0]&vis[:,1],"neither":~vis.any(1)}
    out={}
    for k,rows in subsets.items():
        d={"frames":int(rows.sum())}
        for tag,delta,active in (("robot",robot-reference,ra),("human",human-other,ha),("difference",robot-human,ra&ha)):
            ok=(rows&active)[:,None]
            d[tag]={name:error_summary(delta,mask,sources) for name,mask in
                    (("all_sides",ok),("observed",ok&visible_target),("hidden_now",ok&~vis))}
        out[k]=d
    return out
