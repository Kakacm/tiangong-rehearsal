import hashlib
import importlib.util
import json
from pathlib import Path
from threading import Barrier, Event, get_ident

import pytest


path=Path(__file__).resolve().parents[1]/"scripts/retarget_replica.py"
spec=importlib.util.spec_from_file_location("retarget_replica_cli",path)
replica=importlib.util.module_from_spec(spec)
spec.loader.exec_module(replica)


def test_replica_is_independent_and_repairs_a_corrupt_destination(tmp_path):
    source,destination=tmp_path/"master",tmp_path/"copy"
    name="episode_d1"
    folder=source/"motion"/name
    folder.mkdir(parents=True)
    model,archive=folder/"robot.xml",folder/"frames.npz"
    model.write_bytes(b"model")
    archive.write_bytes(b"trajectory")
    report=folder/"segments.json"
    report.write_text(json.dumps(dict(source=dict(episode_id=name),model=model.name,model_sha256=replica.sha(model),
                                    segments=[dict(archive=archive.name,archive_sha256=replica.sha(archive))])))
    receipt=source/replica.receipt_name(name)
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps(dict(source=name,report_sha256=replica.sha(report))))
    rows=[replica.record(source,name)]
    replica.copy(source,destination,rows)
    assert replica.verify(destination,rows)==4
    second=destination/archive.relative_to(source)
    assert not archive.samefile(second)
    second.write_bytes(b"damaged")
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==rows[0]["files"][str(archive.relative_to(source))]
    with pytest.raises(ValueError,match="checksum mismatch"):
        replica.verify(destination,rows)
    replica.copy(source,destination,rows)
    assert replica.verify(destination,rows)==4


def test_independent_bundles_copy_in_parallel_and_overlaps_keep_their_order(tmp_path, monkeypatch):
    src, dest = tmp_path/"src", tmp_path/"dest"
    src.mkdir()
    rows = []
    for episode in ("a", "b"):
        files = {}
        for field in ("pose", "receipt"):
            name = f"{episode}-{field}"
            (src/name).write_text(name)
            files[name] = replica.sha(src/name)
        rows.append({"files": files})

    writer = replica.copy_record
    barrier = Barrier(2, timeout=10)

    def together(root, destination, row):
        barrier.wait()
        writer(root, destination, row)

    monkeypatch.setattr(replica, "copy_record", together)
    replica.copy(src, dest, iter(rows))
    assert replica.verify(dest, rows) == 4
    assert all(not (src/name).samefile(dest/name) for row in rows for name in row["files"])

    coordinator = get_ident()
    order = []

    def sequential(root, destination, row):
        assert get_ident() == coordinator
        order.append(tuple(row["files"]))
        writer(root, destination, row)

    monkeypatch.setattr(replica, "copy_record", sequential)
    shared = {"files": {"./a-pose": rows[0]["files"]["a-pose"]}}
    replica.copy(src, dest, [rows[0], shared])
    assert order == [("a-pose", "a-receipt"), ("./a-pose",)]
    (dest/"b-pose").write_text("damaged")
    with pytest.raises(ValueError, match="b-pose"):
        replica.verify(dest, rows)


def test_parallel_read_returns_input_order_even_if_second_record_finishes_first():
    second = Event()

    def read(name):
        if name == "first":
            assert second.wait(5)
        else:
            second.set()
        return name

    assert replica.map_records(read, iter(["first", "second"])) == ["first", "second"]


def test_final_manifest_checks_every_partition_and_rejects_bad_lines(tmp_path):
    manifest = tmp_path / "checksums.sha256"
    files = [tmp_path / f"motion {i}.npz" for i in range(9)]
    for path in files:
        path.write_bytes(path.name.encode())
    lines = [f"{replica.sha(path)}  {path.name}\n" for path in files]
    manifest.write_text("".join(lines))
    assert replica.verify_manifest(tmp_path) == len(files)
    for index in (4, 5, 6, 7, 8):
        path = files[index]
        path.write_bytes(b"corrupt")
        with pytest.raises(ValueError, match=path.name):
            replica.verify_manifest(tmp_path)
        path.write_bytes(path.name.encode())
    manifest.write_text("".join(lines) + "invalid entry\n")
    with pytest.raises(ValueError, match="checksum verification failed"):
        replica.verify_manifest(tmp_path)
    manifest.write_bytes(b"")
    with pytest.raises(ValueError, match="Empty corpus"):
        replica.verify_manifest(tmp_path)
