from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from threading import Barrier


def test_concurrent_rsync_keeps_each_manifest_for_checksum_retry(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import replicate_retarget as relay

    ready = Barrier(2, timeout=10)
    run = relay.call
    retries = []

    def synchronized(command):
        if "--checksum" in command:
            retries.append(Path(next(s.split("=", 1)[1] for s in command if s.startswith("--files-from="))).read_text())
        else:
            ready.wait()
        return run(command)

    monkeypatch.setattr(relay, "call", synchronized)
    dest = tmp_path / "destination"
    dest.mkdir()
    for name in ("a", "b"):
        src = tmp_path / name
        src.mkdir()
        (src / name).write_text("good")
    stale = dest / "a"
    stale.write_text("FAIL")
    modified = (tmp_path / "a" / "a").stat().st_mtime_ns
    os.utime(stale, ns=(modified, modified))

    def transfer(name):
        def validate():
            if (dest / name).read_text() != "good":
                raise ValueError("bad content")

        relay.copy_rsync([{"files": {name: None}}], tmp_path / name, dest, tmp_path, validate)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(transfer, ("a", "b")))
    assert retries == ["a\n"]
    assert not list(tmp_path.glob("transfer-paths-*"))


def test_parallel_routes_claim_once_and_resume_after_partial_failure(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import replicate_retarget as relay

    task = relay.Replicas(tmp_path, tmp_path, {"nodes": {}})
    for name, origins in (("both", ("a", "b")), ("only-a", ("a",)), ("only-b", ("b",))):
        row = {"source": name, "files": {}}
        task.db.execute("INSERT INTO bundles VALUES (?,?,?)", (name, origins[0], json.dumps(row)))
        for origin in origins:
            task.mark([row], origin)

    failures = []
    jobs = []

    def attempt(label, result):
        try:
            return result()
        except ValueError:
            failures.append(label)

    def copy_rows(src, dst, rows):
        jobs.append((src, dst, tuple(r["source"] for r in rows)))
        if src == "b" and not failures:
            raise ValueError("checksum mismatch")
        return len(rows)

    monkeypatch.setattr(task, "copy_rows", copy_rows)
    with ThreadPoolExecutor(2) as pool:
        routes = [("a", "local", 10), ("b", "local", 10)]
        assert task.transfer_ready(pool, routes, attempt) == 2
        assert task.counts()["local"] == 2
        assert failures == ["b to local"]
        assert sorted(jobs) == [("a", "local", ("both", "only-a")), ("b", "local", ("only-b",))]
        outgoing = [("local", "dest1", 10), ("local", "dest2", 10)]
        # While only-b is arriving, both outgoing routes may already forward the
        # two verified episodes. The newly received episode joins the next pass.
        assert task.transfer_ready(pool, routes + outgoing, attempt) == 5
        assert task.counts()["dest1"] == task.counts()["dest2"] == 2
        assert [row["source"] for row in task.missing("local", "dest1", 10)] == ["only-b"]
        assert task.transfer_ready(pool, routes + outgoing, attempt) == 2
    assert {node: task.counts()[node] for node in ("local", "dest1", "dest2")} == dict.fromkeys(("local", "dest1", "dest2"), 3)
    task.db.close()
