"""Shared scheduling types, planner protocols, artifacts, and instance persistence.

The execution phase only reads instance data saved here and does not import orbit propagation modules.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from .versioned_list import VersionedList


@dataclass(frozen=True)
class Satellite:
    satellite_id: str  # 卫星唯一标识符
    radius_m: float  # 卫星到地心的距离，单位：米
    inclination_rad: float  # 轨道倾角，单位：弧度
    raan_rad: float  # 升交点赤经，单位：弧度
    phase_rad: float  # 初始相位角，单位：弧度
    #==============================================================
    plane_index: Optional[int] = None  # 卫星所属轨道面编号
    satellite_index: Optional[int] = None  # 卫星在该轨道面中的编号
    semi_major_axis_m: Optional[float] = None  # 轨道半长轴，单位：米
    eccentricity: Optional[float] = None  # 轨道离心率
    argument_of_perigee_rad: Optional[float] = None  # 近地点幅角，单位：弧度
    mean_anomaly_rad: Optional[float] = None  # 平均近点角，单位：弧度
    storage_capacity_mb: Optional[float] = None  # 卫星存储容量，单位：MB
    energy_capacity_wh: Optional[float] = None  # 卫星可用能量容量，单位：Wh
    supported_modes: Optional[Tuple[str, ...]] = None  # 卫星支持的成像/工作模式列表
    supported_bands: Optional[Tuple[str, ...]] = None  # 卫星支持的频段列表


@dataclass(frozen=True)
class Task:
    """A ground observation target; revisit_count indicates the allowed/required number of observations in this cycle."""

    task_id: str
    latitude_deg: float
    longitude_deg: float
    release_s: float
    deadline_s: float
    duration_s: float
    profit: float
    anchor_satellite_id: str
    anchor_time_s: float
    revisit_count: int = 1
    priority: Optional[int] = None
    data_mb: Optional[float] = None
    energy_wh: Optional[float] = None
    required_mode: Optional[str] = None
    required_band: Optional[str] = None
    optimal_window_start_s: Optional[float] = None
    optimal_window_end_s: Optional[float] = None
    min_quality: Optional[float] = None


@dataclass(frozen=True)
class Candidate:
    """A continuous observation window option, not including a fixed shooting start time."""
    candidate_id: int
    satellite_id: str
    task_id: str
    window_id: str
    window_start_s: float
    window_end_s: float
    duration_s: float
    min_elevation_deg: float
    max_off_nadir_deg: float
    orbit_index: Optional[int] = None
    quality_score: Optional[float] = None
    pointing_angle_deg: Optional[float] = None
    look_side: Optional[int] = None
    # 卫星姿态参数：用于描述观测时刻对应的三轴姿态角；参考时间用于区分静态姿态模型与随时间变化的姿态模型。
    roll_deg: Optional[float] = None  # 卫星滚转角，单位：度
    pitch_deg: Optional[float] = None  # 卫星俯仰角，单位：度
    yaw_deg: Optional[float] = None  # 卫星偏航角，单位：度
    attitude_reference_time_s: Optional[float] = None  # 姿态参数对应的参考时刻，单位：秒


@dataclass
class Instance:
    """Own mutable record lists; edits must use the instance's collections."""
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
    satellites: List[Satellite]
    tasks: List[Task]
    candidates: List[Candidate]
    environment_config: Dict[str, Any] = field(default_factory=dict)
    forbidden_windows: Dict[str, List[Tuple[float, float]]] = field(default_factory=dict)

    def __setattr__(self, name, value):
        if name in ('candidates', 'tasks', 'satellites'):
            # Preserve augmented assignment on the owned collection, but do not
            # share a caller's mutable list when constructing or replacing rows.
            if value is not getattr(self, name, None):
                value = VersionedList(value)
        object.__setattr__(self, name, value)

    def candidate_by_id(self) -> Dict[int, Candidate]:
        return {candidate.candidate_id: candidate for candidate in self.candidates}

    def task_by_id(self) -> Dict[str, Task]:
        return {task.task_id: task for task in self.tasks}

    def satellite_by_id(self) -> Dict[str, Satellite]:
        return {satellite.satellite_id: satellite for satellite in self.satellites}

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        # Old MVP instances should not have empty fields due to newly added optional capabilities; when extension configuration is enabled,
        # non-empty fields are saved with the frozen instance.
        for collection_name in ("satellites", "tasks", "candidates"):
            collection = payload[collection_name]
            payload[collection_name] = [
                {key: value for key, value in item.items() if value is not None}
                for item in collection
            ]
        if not self.environment_config:
            payload.pop("environment_config", None)
        if not self.forbidden_windows:
            payload.pop("forbidden_windows", None)
        # Uniformly normalize readable instances to JSON types, especially tuples in extension configuration,
        # ensuring consistency between in-memory objects and to_dict() of objects after save/load.
        payload = json.loads(json.dumps(payload, ensure_ascii=False))
        payload["schema_version"] = "eos-observation-v3"
        return payload


@dataclass(frozen=True)
class PlanningState:
    """一次调度过程的通用状态，不绑定具体环境框架。"""

    selected_candidate_ids: Tuple[int, ...] = ()
    start_times_s: Mapping[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PlacementResult:
    """单次候选插入的结果。"""

    accepted: bool
    state: PlanningState
    start_s: Optional[float] = None
    errors: Tuple[str, ...] = ()
    validation: Optional[ValidationResult] = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Schedule:
    selected_candidate_ids: List[int]
    method: str
    seed: int = 0
    status: str = "ok"
    backend: str = ""
    start_times_s: Dict[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    errors: List[str]
    selected_profit: float
    visits_by_task: Dict[str, int]


@dataclass(frozen=True)
class Metrics:
    instance_id: str
    method: str
    valid: bool
    total_profit: float
    normalized_profit: float
    runtime_s: float
    selected_count: int
    requested_visits: int
    revisit_completion_rate: float
    relative_to_milp: float
    status: str
    backend: str
    error_count: int


def _canonical_json(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def instance_config_hash(instance: Instance) -> str:
    """Calculates instance content hash independent of file order and compression timestamps."""
    payload = instance.to_dict()
    payload.pop("instance_id", None)
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def save_instance(instance: Instance, directory: str) -> Dict[str, str]:
    """Saves readable JSON and array NPZ, returning two file paths."""
    import numpy as np
    os.makedirs(directory, exist_ok=True)
    payload = instance.to_dict()
    payload["config_hash"] = instance_config_hash(instance)
    json_path = os.path.join(directory, "instance.json")
    npz_path = os.path.join(directory, "instance.npz")

    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    candidates = instance.candidates
    np.savez_compressed(
        npz_path,
        candidate_id=np.asarray([item.candidate_id for item in candidates], dtype=np.int64),
        satellite_id=np.asarray([item.satellite_id for item in candidates], dtype="U32"),
        task_id=np.asarray([item.task_id for item in candidates], dtype="U32"),
        window_start_s=np.asarray([item.window_start_s for item in candidates], dtype=np.float64),
        window_end_s=np.asarray([item.window_end_s for item in candidates], dtype=np.float64),
        duration_s=np.asarray([item.duration_s for item in candidates], dtype=np.float64),
    )
    return {"json": json_path, "npz": npz_path}


def _load_dataclass_list(cls: Any, values: Sequence[Dict[str, Any]]) -> List[Any]:
    """Construct current-schema records without discarding unknown fields."""
    return [cls(**value) for value in values]


def load_instance(directory_or_json: str) -> Instance:
    """Reads frozen data from an instance directory or instance.json.

    This only parses JSON/NPZ and does not call any orbit or geometry calculation functions.
    """
    json_path = directory_or_json
    if os.path.isdir(json_path):
        json_path = os.path.join(json_path, "instance.json")
    with open(json_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    return instance_from_dict(payload)


def instance_from_dict(payload: Mapping[str, Any]) -> Instance:
    """Decode the same schema and hash contract for files and worker requests."""

    if payload.get("schema_version") != "eos-observation-v3":
        raise ValueError("Unsupported instance schema; generate new eos-observation-v3 instances")

    instance = Instance(
        instance_id=payload["instance_id"],
        family_id=payload["family_id"],
        seed=int(payload["seed"]),
        generator_version=payload["generator_version"],
        horizon_s=float(payload["horizon_s"]),
        step_s=float(payload["step_s"]),
        earth_radius_m=float(payload["earth_radius_m"]),
        gravitational_parameter_m3_s2=float(payload["gravitational_parameter_m3_s2"]),
        earth_rotation_rad_s=float(payload["earth_rotation_rad_s"]),
        theta0_rad=float(payload["theta0_rad"]),
        min_elevation_deg=float(payload["min_elevation_deg"]),
        max_off_nadir_deg=float(payload["max_off_nadir_deg"]),
        preparation_s=float(payload["preparation_s"]),
        satellites=_load_dataclass_list(Satellite, payload["satellites"]),
        tasks=_load_dataclass_list(Task, payload["tasks"]),
        candidates=_load_dataclass_list(Candidate, payload["candidates"]),
        environment_config=dict(payload.get("environment_config", {})),
        forbidden_windows={
            str(key): [tuple(interval) for interval in value]
            for key, value in payload.get("forbidden_windows", {}).items()
        },
    )

    expected_hash = payload.get("config_hash")
    schema_version = payload["schema_version"]
    if (
        expected_hash
        and schema_version == "eos-observation-v3"
        and expected_hash != instance_config_hash(instance)
    ):
        raise ValueError("config_hash in instance.json is inconsistent with content")
    return instance


@dataclass(frozen=True)
class SolveOptions:
    """Algorithm execution options, extensible as needed, without writing algorithm parameters into the environment."""

    seed: int = 0
    time_limit_s: float = 60.0
    config: Any = None


class PlanningProblemPort(Protocol):
    """Interface for planning problems available to algorithms."""

    @property
    def snapshot(self) -> Any:
        """Read-only problem snapshot, e.g., Instance."""
        ...

    def candidates(self) -> Sequence[Any]:
        ...

    def initial_state(self) -> Any:
        ...

    def feasible_candidates(self, state: Any) -> Sequence[int]:
        """Returns the IDs of currently insertable candidates."""
        ...

    def candidate_features(self, state: Any, candidate_id: int) -> Mapping[str, float]:
        """Returns environmental features of candidates; algorithms can only read, not modify."""
        ...

    def earliest_feasible_start(self, selected_candidate_ids, start_times_s, candidate_id):
        ...

    def place(self, state, candidate_id: int, start_s: Optional[float] = None) -> Any:
        ...

    def validate(self, schedule: Schedule) -> ValidationResult:
        ...




class DestroyOperator(Protocol):
    """Operator in ALNS that removes some observations from the current solution."""

    name: str

    def destroy(
        self, problem: PlanningProblemPort, state: Any, seed: int = 0
    ) -> Tuple[int, ...]:
        ...


class RepairOperator(Protocol):
    """Operator in ALNS that re-inserts observations into the state."""

    name: str

    def repair(
        self,
        problem: PlanningProblemPort,
        state: Any,
        candidate_ids: Sequence[int],
        seed: int = 0,
    ) -> Any:
        ...




class Planner(Protocol):
    """Unified entry point for all evaluable algorithms."""

    name: str

    def solve(self, problem: PlanningProblemPort, options: SolveOptions) -> Schedule:
        ...


@dataclass(frozen=True)
class AlgorithmArtifact:
    """Unified index for automated design artifacts.

    ``source`` stores source code for code artifacts and normalized JSON for model artifacts. Component relationships are explicitly recorded by
    ``parent_ids``, avoiding hiding composable algorithms in untyped metadata.
    """

    artifact_id: str
    method_family: str
    source: str
    source_sha256: str
    model: str = ""
    prompt_sha256: str = ""
    status: str = "generated"
    metadata: Dict[str, object] = field(default_factory=dict)
    kind: str = "complete_algorithm"
    version: int = 1
    entrypoint: str = ""
    parent_ids: List[str] = field(default_factory=list)
    input_schema: Dict[str, object] = field(default_factory=dict)
    output_schema: Dict[str, object] = field(default_factory=dict)


@dataclass
class DesignTrace:
    """Records the multi-round, multi-Agent algorithm search process to facilitate experiment reproduction."""

    workflow: str
    seed: int = 0
    events: List[Dict[str, object]] = field(default_factory=list)
    artifact_ids: List[str] = field(default_factory=list)
    error: Optional[str] = None

    def add_event(self, event: Dict[str, object]) -> None:
        self.events.append(dict(event))


def assert_disjoint_instance_splits(
    splits: Mapping[str, Sequence[object]],
    require_family_disjoint: bool = False,
) -> None:
    """Rejects duplicate instances across splits; optionally requires family_id to also be independent."""
    seen = {}
    seen_families = {}
    for split_name, values in splits.items():
        split_name = str(split_name)
        for value in values:
            instance = getattr(value, "snapshot", value)
            if not isinstance(instance, Instance):
                continue
            if require_family_disjoint:
                previous_split = seen_families.get(instance.family_id)
                if previous_split is not None and previous_split != split_name:
                    raise ValueError(
                        "Data split family overlap: instance %s with family_id=%s appears in both %s and %s"
                        % (
                            instance.instance_id,
                            instance.family_id,
                            previous_split,
                            split_name,
                        )
                    )
                seen_families[instance.family_id] = split_name
            identities = (
                ("id", instance.instance_id),
                ("content", instance_config_hash(instance)),
            )
            for identity_kind, identity_value in identities:
                key = (identity_kind, identity_value)
                previous_split = seen.get(key)
                if previous_split is not None:
                    raise ValueError(
                        "Data split overlap: %s of instance %s appears in both %s and %s"
                        % (instance.instance_id, identity_kind, previous_split, split_name)
                    )
                seen[key] = split_name
