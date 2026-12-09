"""Compute exact all-frame quality and tracking coverage for the completed corpus."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from retarget_replica import receipt_name, sha
from tiangong_rehearsal.retarget.pipeline import save
from tiangong_rehearsal.tracking.reference import index as tracking_index


THRESHOLDS = (1, 5, 10, 20)


def inspect(task):
    root,buffer,size,items=task
    values=np.memmap(buffer,dtype=np.float64,mode="r+",shape=(size,))
    counts=Counter()
    peaks=np.zeros(4)
    for name,nframes,nsegments,start,observations in items:
        folder=root/"motion"/name
        report=json.loads((folder/"segments.json").read_bytes())
        if (report["retained_frames"],len(report["segments"]))!=(nframes,nsegments):
            raise ValueError(f"Source coverage mismatch for {name}")
        cursor=start
        for row in report["segments"]:
            with np.load(folder/row["archive"],allow_pickle=False) as z:
                mask=z["hands_valid"] & z["hands_fit_valid"]
                seen=z["metric_tip_camera_mm"][mask].ravel()
                if cursor+len(seen)>start+observations or not np.isfinite(seen).all():
                    raise ValueError(f"Invalid observed fingertip data in {name}")
                values[cursor:cursor+len(seen)]=seen
                cursor+=len(seen)
                counts.update({mm:int(np.count_nonzero(seen<=mm)) for mm in THRESHOLDS})
                peaks=np.maximum(peaks,[np.abs(z["metric_arm_acceleration_rad_s2"]).max(),
                                        row["control_arm_acceleration_peak_rad_s2"],
                                        z["metric_finger_speed_ratio"].max(),z["metric_arm_speed_ratio"].max()])
        if cursor!=start+observations:
            raise ValueError(f"Observation count mismatch for {name}")
    del values
    return counts,peaks


def compute_metrics(root,scratch,census,stats,workers=32,chunk=96):
    size=stats["observations"]
    items=[]
    cursor=0
    for name,(frames,segments) in census.items():
        receipt=json.loads((root/receipt_name(name)).read_bytes())
        count=receipt["stats"]["observations"]
        items.append((name,frames,segments,cursor,count))
        cursor+=count
    if cursor!=size or not size:
        raise ValueError("Different observation totals in receipts and corpus")
    counts=Counter()
    peaks=np.zeros(4)
    with TemporaryDirectory(dir=scratch) as tmp:
        buffer=Path(tmp)/"valid-tip-errors"
        with buffer.open("wb") as out:
            out.truncate(size*np.dtype(np.float64).itemsize)
        jobs=[(root,buffer,size,items[i:i+chunk]) for i in range(0,len(items),chunk)]
        with ProcessPoolExecutor(max_workers=min(workers,len(jobs))) as pool:
            for count,peak in pool.map(inspect,jobs):
                counts.update(count)
                peaks=np.maximum(peaks,peak)
        if any(counts[k]!=stats[f"tips_le_{k}mm"] for k in THRESHOLDS):
            raise ValueError("Full-corpus error counts differ from the published receipts")
        values=np.memmap(buffer,dtype=np.float64,mode="r+",shape=(size,))
        levels=[50,90,95,99,100]
        quantiles=np.percentile(values,levels,overwrite_input=True)
        del values
    return ({str(k):float(v) for k,v in zip(levels,quantiles)},
            {str(k):counts[k]/size for k in THRESHOLDS},peaks)


def main(root,scratch):
    finish=json.loads((root/"completion.json").read_bytes())
    if sha(root/"training.json")!=finish["training_sha256"]:
        raise ValueError("Unexpected training manifest checksum")
    census=json.loads((root/"selection-by-source.json").read_bytes())
    stats=finish["stats"]
    if len(census)!=finish["checked_episodes"] or sum(v[0] for v in census.values())!=stats["retained"]:
        raise ValueError("Complete raw-data census and exported coverage disagree")
    quantiles,fractions,(native,control,finger,arm)=compute_metrics(root,scratch,census,stats)
    if max(native,control)>finish["arm_acceleration_rad_s2"]+2e-6 or finger>1.000002 or arm>.500002:
        raise ValueError("Corpus exceeded a configured actuator limit")
    tracking_index(root,root/"S3")
    counts=json.loads((root/"S3/counts.json").read_bytes())
    save(root/"quality.json",checked_source_episodes=len(census),source_hours=stats["raw"]/108000,
         retained_hours=stats["retained"]/108000,usable_frame_hours=stats["usable"]/108000,
         observations=stats["observations"],tip_percentiles_mm=quantiles,tip_fraction_le_mm=fractions,
         frames_with_any_observed_tip_over_20mm=stats["frames_over_20mm"],
         peaks=dict(arm_speed_rated_fraction=float(arm),finger_speed_rated_fraction=float(finger),
                    arm_acceleration_native_rad_s2=float(native),arm_acceleration_50hz_rad_s2=float(control)),
         windows_by_split=counts["totals"],reference_index_sha256=counts["index_sha256"])


if __name__=="__main__":
    main(*map(Path,sys.argv[1:3]))
