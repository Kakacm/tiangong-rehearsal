from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from ...tracking.asset import sha
from ...tracking.config.task import BODY_V5_NECK_PREVIEW_STEPS
from ..tokenizers.sonic_bridge import SonicBridge
from ..reference import control_joints


class ContractMismatchError(ValueError):
    """The checkpoint, control clock, or hardware profile differs from training."""


@dataclass(frozen=True)
class DeployContract:
    sonic_body_checkpoint_sha256: str
    servo_bounds_sha256: str
    norm_stats_sha256: str
    drive_names: tuple[str, ...]
    schema_version: int = 2
    neck_preview_steps: int = BODY_V5_NECK_PREVIEW_STEPS
    control_hz: int = 50
    action_horizon: int = 50
    dt_ns: int = 20_000_000
    unified_sonic_checkpoint_sha256: str | None = None

    def __post_init__(self):
        if (self.schema_version, self.control_hz, self.dt_ns) != (2, 50, 20_000_000) or self.action_horizon not in (
            50,
            80,
        ):
            raise ContractMismatchError("Unsupported deployment schema or control clock")
        if self.neck_preview_steps != BODY_V5_NECK_PREVIEW_STEPS:
            raise ContractMismatchError("Unexpected body_v5 neck preview")
        if tuple(self.drive_names) != control_joints():
            raise ContractMismatchError("Tiangong drive order differs")
        for key, value in asdict(self).items():
            if key == "unified_sonic_checkpoint_sha256" and value is None:
                continue
            if key.endswith("_sha256") and not re.fullmatch("[0-9a-f]{64}", value):
                raise ContractMismatchError(f"Invalid {key}")

    @classmethod
    def from_files(cls, body, stats, unified=None):
        return cls(
            sha(body),
            SonicBridge().bounds_sha256,
            sha(stats),
            control_joints(),
            unified_sonic_checkpoint_sha256=sha(unified) if unified else None,
        )

    def verify(self, actual):
        for key, value in asdict(self).items():
            if value != getattr(actual, key):
                raise ContractMismatchError(f"Mismatch in {key}")

    @classmethod
    def from_dict(cls, data):
        if data.get("schema_version") != 2:
            raise ContractMismatchError("Deployment requires the 78D direct-servo action contract (v2)")
        return cls(**(data | {"drive_names": tuple(data["drive_names"])}))

    @classmethod
    def read(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    def write(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "deploy_contract.json"
        with NamedTemporaryFile(dir=directory, suffix=".tmp", mode="w", delete=False) as f:
            json.dump(asdict(self), f, sort_keys=True, indent=2)
            f.flush()
            os.fsync(f.fileno())
        try:
            try:
                os.link(f.name, path)  # publish only if absent, including concurrent writers
            except FileExistsError:
                self.verify(self.read(path))
        finally:
            Path(f.name).unlink()
