"""Read frozen v2 instances for dashboard playback without migrating them."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from eos.base.models import (
    Candidate, Instance, Satellite, Task, instance_config_hash, instance_from_dict,
)


@dataclass(frozen=True)
class LegacySceneInstance:
    """Scene-only v2 data with its original identity and no persistence methods."""

    instance_id: str
    family_id: str
    seed: int
    generator_version: str
    horizon_s: float
    step_s: float
    earth_radius_m: float
    gravitational_parameter_m3_s2: float
    earth_rotation_rad_s: float
    theta0_rad: float
    min_elevation_deg: float
    max_off_nadir_deg: float
    preparation_s: float
    satellites: tuple[Satellite, ...]
    tasks: tuple[Task, ...]
    candidates: tuple[Candidate, ...]
    environment_config: dict[str, Any]
    forbidden_windows: dict[str, Any]
    source_schema: str
    source_hash: str

    def candidate_by_id(self) -> dict[int, Candidate]:
        return {item.candidate_id: item for item in self.candidates}

    def task_by_id(self) -> dict[str, Task]:
        return {item.task_id: item for item in self.tasks}

    def satellite_by_id(self) -> dict[str, Satellite]:
        return {item.satellite_id: item for item in self.satellites}


def load_scene_instance(path: str | Path) -> Instance | LegacySceneInstance:
    """Validate source content and load only the schemas supported by playback."""
    path = Path(path)
    if path.is_dir():
        path = path / "instance.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    schema = payload.get("schema_version")
    if schema == "eos-observation-v3":
        return instance_from_dict(payload)
    if schema != "eos-observation-v2":
        raise ValueError("Unsupported scene instance schema; expected eos-observation-v2 or eos-observation-v3")

    # Saved v2 hashes cover the original JSON, excluding only these two fields.
    # Keep schema and legacy configuration intact instead of hashing a v3 object.
    content = {key: value for key, value in payload.items()
               if key not in ("instance_id", "config_hash")}
    digest = hashlib.sha256(json.dumps(
        content, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    expected_hash = payload.get("config_hash")
    if expected_hash is not None and expected_hash != digest:
        raise ValueError("config_hash in instance.json is inconsistent with content")

    scalar_fields = (
        "instance_id", "family_id", "seed", "generator_version", "horizon_s",
        "step_s", "earth_radius_m", "gravitational_parameter_m3_s2",
        "earth_rotation_rad_s", "theta0_rad", "min_elevation_deg",
        "max_off_nadir_deg", "preparation_s",
    )
    return LegacySceneInstance(
        **{key: payload[key] for key in scalar_fields},
        satellites=tuple(Satellite(**item) for item in payload["satellites"]),
        tasks=tuple(Task(**item) for item in payload["tasks"]),
        candidates=tuple(Candidate(**item) for item in payload["candidates"]),
        environment_config=dict(payload.get("environment_config", {})),
        forbidden_windows=dict(payload.get("forbidden_windows", {})),
        source_schema=schema,
        source_hash=digest,
    )


def scene_instance_hash(instance: Instance | LegacySceneInstance) -> str:
    """Use the source v2 hash for scene identity and recorded-schedule checks."""
    if isinstance(instance, LegacySceneInstance):
        return instance.source_hash
    return instance_config_hash(instance)
