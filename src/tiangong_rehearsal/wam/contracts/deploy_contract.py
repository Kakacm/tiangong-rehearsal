from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from ...tracking.asset import sha
from ..reference import control_joints


class ContractMismatchError(ValueError):
    """The checkpoint, control clock, or hardware profile differs from training."""


@dataclass(frozen=True)
class DeployContract:
    sonic_body_checkpoint_sha256: str
    head_hand_checkpoint_sha256: str
    norm_stats_sha256: str
    drive_names: tuple[str, ...]
    schema_version: int = 1
    control_hz: int = 50
    action_horizon: int = 50
    dt_ns: int = 20_000_000
    unified_sonic_checkpoint_sha256: str | None = None

    def __post_init__(self):
        if (self.schema_version, self.control_hz, self.dt_ns) != (1, 50, 20_000_000) or self.action_horizon not in (
            50,
            80,
        ):
            raise ContractMismatchError("Unsupported deployment schema or control clock")
        if tuple(self.drive_names) != control_joints():
            raise ContractMismatchError("Tiangong drive order differs")
        for key, value in asdict(self).items():
            if key == "unified_sonic_checkpoint_sha256" and value is None:
                continue
            if key.endswith("_sha256") and not re.fullmatch("[0-9a-f]{64}", value):
                raise ContractMismatchError(f"Invalid {key}")

    @classmethod
    def from_files(cls, body, head_hand, stats, unified=None):
        return cls(
            sha(body),
            sha(head_hand),
            sha(stats),
            control_joints(),
            unified_sonic_checkpoint_sha256=sha(unified) if unified else None,
        )

    def verify(self, actual):
        for key, value in asdict(self).items():
            if value != getattr(actual, key):
                raise ContractMismatchError(f"Mismatch in {key}")

    @classmethod
    def read(cls, path):
        data = json.loads(Path(path).read_text())
        data["drive_names"] = tuple(data["drive_names"])
        return cls(**data)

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
