"""Source-disjoint 50 Hz references for calibrating the token kinematics without physics."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..asset import ASSET, DATA, RUNS, sha
from ..reference import OUT as INDEX, OFFSETS, atomic_json, read_source, read_span

OUT=RUNS/"hand_passthrough"
REFERENCE_CODE=Path(__file__).resolve().parents[1]/"reference.py"
CACHE=OUT/"reference_cache"


def build(directory=CACHE,seed=1627):
    directory.mkdir(parents=True,exist_ok=True)
    index=INDEX/"index.json"
    records=[r for r in json.loads(index.read_bytes())["records"] if r["split"]=="train"]
    sources=sorted({r["source"] for r in records if any(s["windows"]>=2 for s in r["spans"])})
    source_ids={s:i for i,s in enumerate(sources)}
    groups=np.zeros(len(sources),dtype=np.uint8)
    rng=np.random.default_rng(seed)
    vendors={r["source"]:r["vendor"] for r in records}
    for vendor in sorted(set(vendors.values())):
        ids=[i for i,s in enumerate(sources) if vendors[s]==vendor]
        reserved=rng.choice(ids,8,replace=False)
        groups[reserved[:4]]=1
        groups[reserved[4:]]=2
    total=sum(s["samples"] for r in records for s in r["spans"] if s["windows"]>=2)
    dims={"q":(43,),"qd":(43,),"root_R":(3,3),"human":(137,)}
    arrays={k:np.lib.format.open_memmap(directory/(k+".npy"),mode="w+",dtype="float32",shape=(total,*shape))
            for k,shape in dims.items()}
    drives=json.loads((ASSET/"asset.json").read_bytes())["drives"]
    pos=0
    spans=[]
    for record in records:
        valid=[s for s in record["spans"] if s["windows"]>=2]
        if not valid:continue
        file=DATA/record["archive"]
        if sha(file)!=record["sha256"]: raise ValueError(f"Source checksum mismatch: {file}")
        raw=read_source(file)
        for s in valid:
            a=read_span(record,s,drives,source=raw,full_hands=True)
            n=s["samples"]
            for k,v in arrays.items():v[pos:pos+n]=a[k]
            spans.append([pos,s["windows"]-1,source_ids[record["source"]]])
            pos+=n
    if pos!=total:raise RuntimeError("Incorrect bank length")
    for v in arrays.values():v.flush()
    atomic_json(directory/"manifest.json",dict(index_sha256=sha(index),seed=seed,sources=sources,
                vendor=[vendors[s] for s in sources],groups=groups.tolist(),spans=spans,samples=total,
                clock_ns=20000000,features=137,reference_code=sha(REFERENCE_CODE)))
    print(total,"reference frames;",len(sources),"sources",flush=True)


class ReferenceWindows:
    def __init__(self,directory,device):
        self.meta=json.loads((directory/"manifest.json").read_bytes())
        if self.meta["index_sha256"]!=sha(INDEX/"index.json") or self.meta["reference_code"]!=sha(REFERENCE_CODE):
            raise ValueError("Stale reconstruction cache")
        self.arr={k:torch.from_numpy(np.load(directory/(k+".npy"),mmap_mode="c")).to(device)
                  for k in ("q","qd","human","root_R")}
        groups=self.meta["groups"]
        self.frames=[]
        self.source=[]
        for group in range(3):
            rows=[(i,n,s) for i,n,s in self.meta["spans"] if groups[s]==group]
            self.frames.append(torch.as_tensor(np.concatenate([np.arange(i,i+n) for i,n,_ in rows]),device=device))
            self.source.append(np.repeat([s for _,_,s in rows],[n for _,n,_ in rows]))
        self.offset=torch.as_tensor(OFFSETS,device=device)

    def window(self,f):
        at=f[:,None]+self.offset
        a=self.arr
        return dict(q=a["q"][at],qd=a["qd"][at],root_R=a["root_R"][at],human=a["human"][f],
                    next_hand=a["q"][f+1,31:],next_visible=a["human"][f+1,-2:].bool(),
                    window_visible=a["human"][at,-2:].bool())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=CACHE)
    args=parser.parse_args()
    build(args.out)
