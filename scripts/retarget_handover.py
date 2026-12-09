"""Release a worker slot only after the previous worker publishes its episode."""
import json
import os
from pathlib import Path
import signal
import time


class Handover:
    def __init__(self, driver, state, root):
        self.driver = driver
        self.group = os.getpgid(driver)
        if self.group == os.getpgrp():
            raise ValueError("The previous dispatcher must be in its own process group")
        argv = (Path("/proc")/str(driver)/"cmdline").read_bytes().split(b"\0")
        status = json.loads((state/"progress.json").read_bytes())
        if (status["driver_pid"] != driver or b"scripts/retarget_corpus.py" not in argv
                or os.fsencode(state.name) not in argv or os.fsencode(str(root)) not in argv):
            raise ValueError("The previous dispatcher does not own this node's corpus")
        self.root = root
        self.receipts = root/"receipts"
        self.last = {}
        self.last_poll = 0.
        self.resident = status["workers"]
        self.quiet = None
        self.done = False
        os.kill(driver,signal.SIGSTOP)

    def slots_in_use(self):
        now = time.monotonic()
        if self.done or now-self.last_poll < 3:
            return self.resident
        self.last_poll = now
        procs = {}
        for p in Path("/proc").glob("[0-9]*"):
            try:
                fields=(p/"stat").read_text().rsplit(")",1)[1].split()
                if int(fields[2])==self.group:
                    procs[int(p.name)]=(int(fields[1]),fields[0],int(fields[11])+int(fields[12]))
            except (FileNotFoundError,ProcessLookupError):
                pass
        managers={pid for pid,(parent,_,_) in procs.items() if parent==self.driver}
        workers={pid for pid,(parent,state,_) in procs.items() if parent in managers and state!="Z"}
        busy = 0
        for pid in workers:
            old_name,old_ticks,since=self.last.get(pid,(None,None,now))
            ticks=procs[pid][2]
            name=None
            for f in (Path("/proc")/str(pid)/"fd").glob("*"):
                try:
                    path=Path(os.readlink(f))
                except (FileNotFoundError,ProcessLookupError):
                    continue
                if path.name==".v01.lock" and path.parent.parent==self.root/"motion":
                    name=path.parent.name
                    break
            if name or old_ticks!=ticks:
                since=now
            self.last[pid]=(name or old_name,ticks,since)
            if name or now-since < 9:
                busy+=1
                continue
            if old_name and (self.receipts/old_name[-2:]/(old_name+".json")).is_file():
                # The result was atomically published. The stopped dispatcher cannot issue fresh work.
                try:
                    os.kill(pid,signal.SIGTERM)
                except ProcessLookupError:
                    pass
        self.resident=len(workers)
        if busy:
            self.quiet=None
        elif self.quiet is None:
            self.quiet=now
        elif now-self.quiet>=20:
            # A result blocked in the executor's return pipe was already persisted by its worker.
            try:
                os.killpg(self.group,signal.SIGTERM)
                os.killpg(self.group,signal.SIGCONT)
            except ProcessLookupError:
                pass
            self.resident=0
            self.done=True
        return self.resident
