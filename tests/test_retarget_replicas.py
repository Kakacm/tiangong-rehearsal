import hashlib
import importlib.util
import json
from pathlib import Path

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
