"""Equal-source physical metrics. Paired comparisons can use the same pre-fall transitions."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..reference import atomic_json


def read(directory, cohort, variant):
    manifests=sorted(directory.glob(f"{cohort}-??.json"))
    expected=(json.loads(manifests[0].read_bytes()).get("parts",1 if cohort=="fixed" else 8) if manifests else 1)
    if len(manifests)!=expected:
        raise ValueError(f"{directory}: {len(manifests)}/{expected} completed evaluation workers")
    samples={}
    rows=[]
    digests=set()
    for path in manifests:
        part=json.loads(path.read_bytes())
        digests.add(part["checkpoint"])
        for batch in part["batches"]:
            name=batch["prefix"]+"-"+variant+".npz"
            lengths=np.array([t[2] for t in batch["tiles"]])
            with np.load(directory/name) as z:
                # Flatten only scheduled transitions, preserving the full paired robot/human trace.
                keep=np.arange(lengths.max())[None,:]<lengths[:,None]
                for k in z.files:
                    raw=z[k]
                    if len(raw)<lengths.max():
                        if cohort!="spans" or (z["alive"][-1] & ~z["fall"][-1] & (lengths>len(raw))).any():
                            raise ValueError("Unexpectedly truncated active trajectory")
                        raw=np.pad(raw,[(0,lengths.max()-len(raw)),*[(0,0)]*(raw.ndim-1)])
                    values=raw.transpose(2,0,1,*range(3,raw.ndim))
                    samples.setdefault(k,[]).append(values[keep])
            for idx,offset,steps in batch["tiles"]:
                r=part["manifest"][idx]
                rows.append((r["source"],r["archive"],r["first_ns"],offset,steps))
    if len(digests)!=1 or len(set(rows))!=len(rows):
        raise ValueError("Mixed checkpoint or repeated trajectory")
    return rows,{k:np.concatenate(v) for k,v in samples.items()},part["hand_names"],digests.pop()


def weights(ids):
    _,inv,count=np.unique(ids,return_counts=True,return_inverse=True)
    return 1./count[inv]


def p95(x,w):
    x=np.asarray(x)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Nonfinite or empty physical metric on labelled, surviving frames")
    order=np.argsort(x,kind="stable")
    cum=np.cumsum(w[order],dtype=np.float64)
    return float(x[order[min(len(x)-1,np.searchsorted(cum, .95*cum[-1]-1e-11*cum[-1]))]])


def quant(x,ids):
    x=np.asarray(x)
    if x.ndim>1:
        ids=np.repeat(ids,int(np.prod(x.shape[1:])))
    return p95(x.reshape(-1),weights(ids))


def motion_after_reset(q,ref,keep,source,starts,steps):
    # Demean within each reset window so returning to a fixed home pose does not look like tracking.
    t=np.arange(len(keep))-np.repeat(starts,steps)
    late=keep & (t>=25)
    if not late.any():
        return None
    counts=np.maximum(1,np.add.reduceat(late.astype(np.int64),starts))
    def centered(x):
        total=np.add.reduceat(np.where(late[:,None],x,0.),starts,axis=0,dtype=np.float64)
        return x[late]-np.repeat(total/counts[:,None],steps,axis=0)[late]
    actual,target=centered(q),centered(ref)
    w=weights(source[late])
    sigma=np.sqrt(np.average(actual**2,axis=0,weights=w))
    ref_sigma=np.sqrt(np.average(target**2,axis=0,weights=w))
    cov=np.average(actual*target,axis=0,weights=w)
    corr=[float(c/(s*r)) if s*r>1e-12 else None for c,s,r in zip(cov,sigma,ref_sigma)]
    return dict(frames=int(late.sum()),each_joint_within_window_correlation=corr,
                mean_joint_sd_rad=float(sigma.mean()),reference_mean_joint_sd_rad=float(ref_sigma.mean()))


def summarize(rows,a,common=None):
    n=len(rows)
    steps=np.array([r[-1] for r in rows])
    source=np.repeat(np.unique([r[0] for r in rows],return_inverse=True)[1],steps)
    start=np.r_[0,np.cumsum(steps)[:-1]]
    result={"sources":len(set(r[0] for r in rows)),"spans":len(set(r[1:3] for r in rows)),
            "tiles":n,"planned_steps_per_branch":int(steps.sum())}
    for j,branch in enumerate(("robot","human")[:a["alive"].shape[1]]):
        actual=a["alive"][:,j]
        keep=actual if common is None else actual & common[:,j]
        ids=source[keep]
        w=weights(ids)
        fail=np.logical_or.reduceat(a["fall"][:,j],start)
        q=a["q"][keep,j]
        delta=q-a["qref"][keep,j]
        vis=a["visible"][keep,j]
        ref0=np.repeat(a["qref"][start,j],steps,axis=0)[keep]
        q0=np.repeat(a["q"][start,j],steps,axis=0)[keep]
        def mean(x):
            return np.average(x,axis=0,weights=w)
        info=dict(alive_steps=int(actual.sum()),measured_steps=int(keep.sum()), completed=int((~fail).sum()),
                  completion=float((~fail).mean()),survival=float(actual.mean()),visible_tip_observations=int(2*vis.sum()),
                  hand_joint_reward=float(mean(np.exp(-np.sum(delta.astype(np.float64)**2,axis=1)/.2**2))),
                  hand_mae_rad=mean(abs(delta)).tolist(),hand_rmse_rad=np.sqrt(mean(delta**2)).tolist(),
                  each_joint_p95_rad=[p95(abs(v),w) for v in delta.T],mean_hand_mae_rad=float(mean(abs(delta)).mean()),
                  excursion_rad=mean(abs(q-q0)).tolist(),ref_excursion_rad=mean(abs(a["qref"][keep,j]-ref0)).tolist(),
                  axis_p95_deg=p95(a["axis_deg"][keep,j],w),xy_p95_mm=p95(a["xy_mm"][keep,j],w),
                  body29_rmse_rad=float(np.sqrt(mean(a["body29_mse"][keep,j]))),
                  body14_p95_mm=quant(a["body14_mm"][keep,j],ids),contact_rate=float(mean(a["contact"][keep,j])))
        info["motion_after_half_second"]=motion_after_reset(a["q"][:,j],a["qref"][:,j],keep,source,start,steps)
        for field in ("camera_mm","wrist_mm"):
            v=a[field][keep,j]
            info[field+"_p95"]=quant(v[vis],np.broadcast_to(ids[:,None],vis.shape)[vis])
            info[field+"_by_tip_p95"]=[quant(v[vis[:,h],h,k],ids[vis[:,h]]) for h in range(2) for k in range(2)]
        result[branch]=info
    if a["alive"].shape[1] == 1:
        result["robot"].pop("hand_joint_reward")
        return result
    shared=a["alive"].all(1)
    if common is not None:
        shared &= common.all(1)
    if "decoded" in a:
        from ..runners.hand_metrics import visibility_metrics
        alive=a["alive"] if common is None else a["alive"] & common
        if not np.array_equal(a["visible_now"][:,0],a["visible_now"][:,1]):
            raise ValueError("Both encoder lanes must use the same reference clock")
        def stratify(field):
            return visibility_metrics(a[field][:,0],a[field][:,1],a["qref"][:,0],a["visible_now"][:,0],
                                      a["visible"][:,0],source,alive.T,a["qref"][:,1])
        result["hand_angles"]=dict(decoded_vs_reference=stratify("decoded"),measured_vs_reference=stratify("q"))
        for name in ("robot","human"):
            result[name].pop("hand_joint_reward")
    diff=abs(a["q"][shared,0]-a["q"][shared,1])
    ids=source[shared]
    result["between_encoders"]=dict(shared_frames=int(shared.sum()),
            each_joint_mae_rad=np.average(diff,axis=0,weights=weights(ids)).tolist(),
            mean_abs_rad=float(np.average(diff.mean(-1),weights=weights(ids))),p95_rad=quant(diff,ids))
    return result


def source_body(rows,a,common):
    steps=[r[-1] for r in rows]
    sources,keys=np.unique([r[0] for r in rows],return_inverse=True)
    ids=np.repeat(keys,steps)
    order=np.argsort(ids,kind="stable")
    groups=np.split(order,np.cumsum(np.bincount(ids))[:-1])
    per_branch={}
    for j,branch in enumerate(("robot","human")[:a["alive"].shape[1]]):
        values=[]
        for group in groups:
            ix=group[common[group,j]]
            if not len(ix):
                raise ValueError("No paired starting observation for source")
            values.append([np.sqrt(a["body29_mse"][ix,j].mean()),np.percentile(a["body14_mm"][ix,j],95),
                           np.percentile(a["axis_deg"][ix,j],95),a["alive"][group,j].mean()])
        per_branch[branch]=np.asarray(values)
    return sources,per_branch


def compare(cohorts,entries,out):
    results={}
    intervals={}
    for cohort in cohorts:
        paths=[(label,Path(directory),variant) for label,directory,variant in entries]
        reference_rows=None
        common=None
        # Keep a single variant in memory at a time, including on 60 GiB workstations.
        for _,directory,variant in paths:
            rows,a,names,digest=read(directory,cohort,variant)
            if reference_rows is not None and reference_rows!=rows:
                raise ValueError("Comparisons must match original source, segment, reset and horizon")
            reference_rows=rows
            if common is not None and common.shape != a["alive"].shape:
                raise ValueError("Paired comparisons require the same encoder lanes")
            common=a["alive"].copy() if common is None else common & a["alive"]
            del a
        output={}
        per_source={}
        for label,directory,variant in paths:
            rows,a,names,digest=read(directory,cohort,variant)
            independent=summarize(rows,a)
            paired=independent if np.array_equal(common,a["alive"]) else summarize(rows,a,common)
            output[label]=dict(checkpoint=digest,independent=independent,common=paired)
            sources,per_source[label]=source_body(rows,a,common)
            del a
        results[cohort]=output
        first=paths[0][0]
        draw=np.random.default_rng(1627).integers(len(sources),size=(2000,len(sources)))
        intervals[cohort]={}
        for label,_,_ in paths[1:]:
            diff={}
            for branch in per_source[label]:
                per=per_source[label][branch]-per_source[first][branch]
                lo,hi=np.percentile(per[draw].mean(1),[2.5,97.5],axis=0)
                diff[branch]={k:[float(v),float(l),float(h)] for k,v,l,h in
                    zip(("body29_rmse_rad","within_source_body14_p95_mm","within_source_axis_p95_deg","survival"),
                        per.mean(0),lo,hi)}
            intervals[cohort][label]=dict(relative_to=first,sources=len(sources),difference=diff)
    atomic_json(out,dict(quantile="inverse weighted empirical CDF; equal source; hands require visibility",
                         joint_names=names,tip_order=["L thumb","L index","R thumb","R index"],cohorts=results,
                         source_paired_bootstrap=dict(repetitions=2000,seed=1627,results=intervals)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--series",nargs=3,action="append",required=True,metavar=("LABEL","DIRECTORY","VARIANT"))
    p.add_argument("--cohort",nargs="+",choices=("fixed","holdout","spans"),default=["fixed","holdout"])
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    compare(args.cohort,args.series,args.out)
