"""Continuously verify four server copies and one local copy of a partitioned run."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import sqlite3
import subprocess
import tempfile
import time

from retarget_replica import receipt_name, sha, verify, verify_manifest


LAB2, LAB3, LAB4, H20 = "Hi-CVPR-lab2", "Hi-CVPR-lab3", "Hi-CVPR-lab4", "Humanoid-post-train"
NODES = (LAB2, LAB3, LAB4, H20)
PRIMARY = Path("/media/ming/tiangong-rehearsal-data/human1m_1000h_dynamics_v1")
ROOTS = {LAB2: PRIMARY, LAB3: PRIMARY.with_name(PRIMARY.name+"_lab3"),
         LAB4: PRIMARY.with_name(PRIMARY.name+"_lab4"), H20: PRIMARY}
REPO = Path("/home/eai/Documents/code/tiangong-retarget-1000h")
REMOTE_HELPER = REPO/"scripts/retarget_replica.py"
METRICS = ("raw","retained","usable","segments","observations","frames_over_20mm",
           "tips_le_1mm","tips_le_5mm","tips_le_10mm","tips_le_20mm")


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path, value):
    tmp = path.with_name(path.name+".new")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n")
    os.replace(tmp,path)


def call(args, data=None, timeout=1800):
    return subprocess.run(list(map(str,args)),input=data,text=True,stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,timeout=timeout,check=True).stdout


def remote(host,args,data=None,timeout=1800):
    return call(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=12","-o","ServerAliveInterval=25",
                 "-o","ServerAliveCountMax=4",host,shlex.join(list(map(str,args)))],data,timeout)


def helper(host,mode,root,data=None,extra=()):
    return remote(host,["python",REMOTE_HELPER,mode,root,*extra],data)


def copy_rsync(rows,src,dest,work,validator):
    paths = list(dict.fromkeys(name for row in rows for name in row["files"]))
    with tempfile.NamedTemporaryFile(mode="w", dir=work, prefix="transfer-paths-") as file_list:
        file_list.writelines(name+"\n" for name in paths)
        file_list.flush()
        command = ["rsync","-a","--timeout=120","--files-from="+file_list.name,str(src)+"/",str(dest)+"/"]
        call(command)
        try:
            validator()
        except (ValueError,subprocess.SubprocessError):
            call(command[:2]+["--checksum"]+command[2:])
            validator()


class Replicas:
    def __init__(self,work,local,assignment):
        self.work,self.local=work,local
        self.assignment=assignment
        self.sources={s:node for node,part in assignment["nodes"].items() for s in part["sources"]}
        self.db=sqlite3.connect(work/"copies.sqlite")
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS bundles (source TEXT PRIMARY KEY, origin TEXT NOT NULL, record TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS copies (source TEXT NOT NULL, endpoint TEXT NOT NULL, PRIMARY KEY(source,endpoint));
            CREATE INDEX IF NOT EXISTS by_endpoint ON copies(endpoint,source);
        """)

    def mark(self,rows,host):
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO copies VALUES (?,?)",[(r["source"],host) for r in rows])

    def discover(self,origin,limit):
        published=set(helper(origin,"list",PRIMARY).splitlines())
        known={name for name, in self.db.execute("SELECT source FROM bundles WHERE origin=?",(origin,))}
        fresh=sorted(s for s in published-known if s in self.sources and
                     (self.sources[s]==H20)==(origin==H20))[:limit]
        if not fresh:
            return
        rows=json.loads(helper(origin,"records",PRIMARY,"\n".join(fresh)+"\n"))
        if {r["source"] for r in rows}!=set(fresh):
            raise ValueError("Source publication changed during discovery")
        helper(origin,"verify",PRIMARY,json.dumps(rows))
        with self.db:
            self.db.executemany("INSERT INTO bundles VALUES (?,?,?)",
                                [(r["source"],origin,json.dumps(r,separators=(",",":"))) for r in rows])
            self.mark(rows,origin)

    def missing(self,from_host,to_host,limit):
        q="""SELECT b.record FROM bundles b JOIN copies src ON src.source=b.source AND src.endpoint=?
             LEFT JOIN copies dst ON dst.source=b.source AND dst.endpoint=?
             WHERE dst.source IS NULL ORDER BY b.rowid LIMIT ?"""
        return [json.loads(r) for r, in self.db.execute(q,(from_host,to_host,limit))]

    def copy_rows(self,src,dst,rows):
        data=json.dumps(rows,separators=(",",":"))
        if dst=="local":
            copy_rsync(rows,f"{src}:{PRIMARY}",self.local,self.work,lambda:verify(self.local,rows))
        elif src=="local":
            copy_rsync(rows,self.local,f"{dst}:{PRIMARY}",self.work,lambda:helper(dst,"verify",PRIMARY,data))
        else:
            helper(dst,"copy",PRIMARY,data,extra=[ROOTS[dst]])
        return len(rows)

    def transfer_ready(self,pool,routes,attempt):
        pending = {}
        reserved = set()
        # Only previously verified sources are eligible. This lets outbound
        # copies proceed while unrelated incoming bundles are still arriving.
        for src, dst, limit in routes:
            rows = [r for r in self.missing(src,dst,limit) if (dst,r["source"]) not in reserved]
            if rows:
                reserved.update((dst,r["source"]) for r in rows)
                pending[pool.submit(self.copy_rows,src,dst,rows)] = (src,dst,rows)

        # The coordinator alone commits checksums to SQLite. A failed route can
        # be retried independently after the other destination has been verified.
        total = 0
        for future in as_completed(pending):
            src, dst, rows = pending[future]
            if attempt(f"{src} to {dst}",future.result):
                self.mark(rows,dst)
                total += len(rows)
        return total

    def durable_metrics(self):
        fields=",".join(METRICS)
        self.db.execute("CREATE TABLE IF NOT EXISTS measurements (source TEXT PRIMARY KEY,node TEXT,"+
                        ",".join(k+" INTEGER" for k in METRICS)+")")
        outstanding=self.db.execute("""SELECT c.source FROM copies c LEFT JOIN measurements m ON m.source=c.source
                              WHERE c.endpoint='local' AND m.source IS NULL""").fetchall()
        inserts=[]
        for (name,) in outstanding:
            proof=json.loads((self.local/receipt_name(name)).read_bytes())
            inserts.append((name,self.sources[name],*(proof["stats"].get(k,0) for k in METRICS)))
        with self.db:
            self.db.executemany("INSERT INTO measurements(source,node,"+fields+") VALUES ("+
                                ",".join("?" for _ in range(len(METRICS)+2))+")",inserts)
        sums=",".join("sum("+k+")" for k in METRICS)
        return {node:dict(processed_episodes=count,**dict(zip(METRICS,values)))
                for node,count,*values in self.db.execute("SELECT node,count(*),"+sums+" FROM measurements GROUP BY node")}

    def counts(self):
        return dict(self.db.execute("SELECT endpoint,count(*) FROM copies GROUP BY endpoint"))

    def metadata(self,names):
        output=remote(LAB2,["bash","-c",'cd "$1" && shift && sha256sum -- "$@"',
                            "checksums",PRIMARY,*names])
        hashes={line.split(maxsplit=1)[1].strip():line.split()[0] for line in output.splitlines()}
        if set(hashes)!=set(names):
            raise ValueError("Incomplete final metadata")
        record=[dict(source="corpus",files=hashes)]
        data=json.dumps(record)
        copy_rsync(record,f"{LAB2}:{PRIMARY}",self.local,self.work,lambda:verify(self.local,record))
        copy_rsync(record,self.local,f"{H20}:{PRIMARY}",self.work,lambda:helper(H20,"verify",PRIMARY,data))
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda h:helper(h,"copy",PRIMARY,data,extra=[ROOTS[h]]),(LAB3,LAB4)))
        return hashes

    def seal(self):
        names=["batch.json","sources.json","runtime.json","REVISION","solver-identity.json","solver.tar.gz",
               "robot-assets.tar","assignment.json","selection-census.json","selection-by-source.json",
               "export-audit.json","completion.json","training.json","quality.json","S3/index.json","S3/counts.json"]
        if self.assignment.get("dispatch_schedule") == "dispatch-schedule.json":
            names.append("dispatch-schedule.json")
        metadata=self.metadata(names)
        checksum=self.local/"checksums.sha256"
        with checksum.with_suffix(".new").open("w") as stream:
            for data, in self.db.execute("SELECT record FROM bundles ORDER BY source"):
                for name,digest in sorted(json.loads(data)["files"].items()):
                    stream.write(f"{digest}  {name}\n")
            for name,digest in sorted(metadata.items()):
                stream.write(f"{digest}  {name}\n")
        os.replace(checksum.with_suffix(".new"),checksum)
        for node in (LAB2,H20):
            call(["rsync","-a",checksum,f"{node}:{PRIMARY}/"])
        self.metadata(["checksums.sha256"])

        def check(node):
            if node=="local":
                count=verify_manifest(self.local)
            else:
                count=int(remote(node,["python",REMOTE_HELPER,"verify-manifest",ROOTS[node]],timeout=43200))
            return node,count
        with ThreadPoolExecutor(5) as pool:
            checked=dict(pool.map(check,[*NODES,"local"]))
        with checksum.open("rb") as stream:
            file_count=sum(1 for _ in stream)
        if any(count!=file_count for count in checked.values()):
            raise ValueError("Replicas verified different numbers of manifest entries")
        seal=dict(completed_utc=timestamp(),verified_episodes=len(self.sources),verified_files=file_count,sha256=sha(checksum),
                  replicas={n:str(self.local if n=="local" else ROOTS[n]) for n in checked})
        path=self.local/"replicas-verified.json"
        atomic_json(path,seal)
        call(["rsync","-a",path,f"{LAB2}:{PRIMARY}/"])
        self.metadata(["replicas-verified.json"])
        progress_path=self.work.parent/"distributed-progress.json"
        progress=json.loads(progress_path.read_bytes())
        progress.update(status="complete",updated_utc=timestamp(),in_flight=0,
                        verified_replica_episodes={n:len(self.sources) for n in checked})
        atomic_json(progress_path,progress)
        call(["rsync","-a",progress_path,f"{LAB2}:{PRIMARY}/progress.json"])
        atomic_json(self.work/"replicas-verified.json",seal)


def report_progress(task, nodes, stats, errors):
    out=task.work.parent
    replicas=dict(updated_utc=timestamp(),total=len(task.sources),verified={n:stats.get(n,0) for n in (*NODES,"local")},
                  locations={**{h:str(p) for h,p in ROOTS.items()},"local":str(task.local)},errors=errors)
    atomic_json(out/"replication.json",replicas)
    if set(nodes)!=set(NODES):
        return
    # During a pool handover the retiring workers persist verified results independently.
    durable=task.durable_metrics()
    for node,row in nodes.items():
        saved=durable.get(node,{})
        if saved.get("processed_episodes",0)>row["processed_episodes"]:
            row.update(saved)
            row["retained_hours"]=row["retained"]/108000
            row["usable_hours"]=row["usable"]/108000
        row["in_flight"]+=row.get("previous_workers",0)
    sums=Counter()
    for row in nodes.values():
        for k in ("processed_episodes","failed_episodes","ready_inputs","in_flight","source_frames","raw","retained","usable",
                  "segments","observations","frames_over_20mm","tips_le_1mm","tips_le_5mm","tips_le_10mm","tips_le_20mm"):
            sums[k]+=row.get(k,0)
    count=sums["processed_episodes"]
    stage="retargeting" if count<len(task.sources) else "validating_replicas"
    result=dict(status=stage,updated_utc=timestamp(),workers=sum(r["workers"] for r in nodes.values()),
                total_episodes=len(task.sources),**dict(sums),raw_hours_processed=sums["raw"]/108000,
                retained_hours=sums["retained"]/108000,usable_hours=sums["usable"]/108000,
                nodes={n:{k:r.get(k) for k in ("driver_pid","status","workers","total_episodes","processed_episodes",
                      "failed_episodes","retained_hours","usable_hours")} for n,r in nodes.items()},
                verified_replica_episodes=replicas["verified"])
    atomic_json(out/"distributed-progress.json",result)
    call(["rsync","-a",out/"distributed-progress.json",f"{LAB2}:{PRIMARY}/progress.json"])


def run(args):
    work,local=args.work.resolve(),args.local.resolve()
    work.mkdir(parents=True,exist_ok=True)
    local.mkdir(parents=True,exist_ok=True)
    lock=(work/".relay.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    task=Replicas(work,local,json.loads(args.assignment.read_bytes()))
    routes = [
        (LAB2,"local",args.batch), (H20,"local",args.batch),
        ("local",LAB2,args.batch), ("local",H20,args.batch),
        (LAB2,LAB3,2*args.batch), (LAB2,LAB4,2*args.batch),
    ]
    while not (work/"replicas-verified.json").exists():
        errors=[]
        def attempt(label,fn):
            try:
                return fn()
            except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as e:
                message=getattr(e,"stderr","") or str(e)
                errors.append(f"{label}: {message[-650:]}")
                print(timestamp(),errors[-1],flush=True)
        for origin in (LAB2,H20):
            attempt(origin,lambda:task.discover(origin,args.batch))
        with ThreadPoolExecutor(max_workers=len(routes)) as pool:
            activity = task.transfer_ready(pool,routes,attempt)
        counts=task.counts()
        nodes={}
        for node in NODES:
            value=attempt(node+" progress",lambda:remote(node,["cat",PRIMARY/"control"/node/"progress.json"]))
            if value:
                nodes[node]=json.loads(value)
        attempt("publish progress",lambda:report_progress(task,nodes,counts,errors))
        if all(counts.get(n,0)==len(task.sources) for n in (*NODES,"local")):
            if not (work/"final-launched").exists():
                launch=attempt("start catalog",lambda:remote(LAB2,["bash","-c",
                    'cd "$1" && PYTHONPATH="$1/src" nohup setsid "$1/.venv/bin/python" -u "$1/scripts/retarget_replica.py" finalize "$2" > "$2/catalog.log" 2>&1 </dev/null &',
                    "catalog",REPO,PRIMARY]))
                if launch is not None:
                    (work/"final-launched").touch()
            quality=attempt("check final metrics",lambda:remote(LAB2,["bash","-c",'if test -f "$1/quality.json"; then echo ready; fi',"test",PRIMARY]))
            if quality and quality.strip()=="ready":
                attempt("final replica checksums",task.seal)
        if not activity:
            time.sleep(40)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignment",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--local",type=Path,required=True)
    parser.add_argument("--batch",type=int,default=128)
    run(parser.parse_args())
