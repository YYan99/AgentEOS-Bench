"""统一场景生成入口：配置、领域模型、物理内核和执行规则各自独立。"""
from __future__ import annotations
import math
import os
import random
from dataclasses import replace
from typing import Any, Dict, List, Tuple, Sequence
import numpy as np
from ...base.models import Instance, Satellite, Task, Candidate, save_instance
from .physics import EARTH_RADIUS_M, GRAVITATIONAL_PARAMETER_M3_S2, EARTH_ROTATION_RAD_S, THETA0_RAD
from .configuration import (FIXED_GENERATION_VALUES, DEFAULT_CONFIG, PROFILE_CONFIGS, DEFAULT_SCENARIO,
    SCENARIO_CONFIGS, SCENARIO_LABELS, SCENARIO_DESCRIPTIONS, SCENARIO_ALIASES,
    DEFAULT_SCENARIO_CONFIG, resolve_scenario_name, available_scenarios, scenario_choices,
    config_for_scenario, config_for_profile, load_config, _apply_profile,
    normalize_generation_config, resolved_counts, resolved_ood_modes, effective_values, validate_config)
from .physics import satellite_positions_eci, target_positions_eci
from .windows import _windows_for_task

def _build_satellites(config: Dict[str, Any]) -> List[Satellite]:
    _, sat_count, plane_count = resolved_counts(config)
    effective = effective_values(config)
    inclination = float(effective["effective_inclination_deg"])
    per_plane = int(math.ceil(float(sat_count) / float(plane_count)))
    satellites: List[Satellite] = []
    for index in range(sat_count):
        if str(config["constellation_type"]).lower() == "uniform":
            plane_index = 0
            satellite_index = index
            raan = config["raan_deg"] + 360.0 * index / max(1, sat_count)
            phase = config["mean_anomaly_deg"] + 360.0 * index / max(1, sat_count)
        else:
            plane_index = index // per_plane
            satellite_index = index % per_plane
            actual_plane_count = max(1, plane_count)
            raan = config["raan_deg"] + 360.0 * plane_index / actual_plane_count
            phase = config["mean_anomaly_deg"] + 360.0 * satellite_index / per_plane
            phase += 360.0 * config["walker_phasing"] * plane_index / max(1, sat_count)
        satellites.append(
            Satellite(
                satellite_id="SAT-%03d" % (index + 1),
                plane_index=plane_index,
                satellite_index=satellite_index,
                semi_major_axis_m=config["semi_major_axis_m"],
                eccentricity=config["eccentricity"],
                radius_m=config["semi_major_axis_m"],
                inclination_rad=math.radians(inclination),
                argument_of_perigee_rad=math.radians(config["argument_of_perigee_deg"]),
                raan_rad=math.radians(raan % 360.0),
                mean_anomaly_rad=math.radians(phase % 360.0),
                phase_rad=math.radians(phase % 360.0),
                storage_capacity_mb=config["storage_capacity_mb"],
                energy_capacity_wh=config["energy_capacity_wh"],
                supported_modes=tuple(config["satellite_supported_modes"]),
                supported_bands=tuple(config["satellite_supported_bands"]),
            )
        )
    return satellites


def _ood_enabled(config: Dict[str, Any], mode: str) -> bool:
    return mode in resolved_ood_modes(config)


def _sample_task_location(rng: np.random.RandomState, config: Dict[str, Any]) -> Tuple[float, float]:
    if str(config["task_distribution"]).lower() in {"hotspot", "clustered"} or _ood_enabled(config, "task_density"):
        if rng.rand() < float(config["ood_hotspot_fraction"]):
            center_lat = (config["task_lat_min_deg"] + config["task_lat_max_deg"]) / 2.0
            center_lon = (config["task_lon_min_deg"] + config["task_lon_max_deg"]) / 2.0
            lat = rng.normal(center_lat, config["task_hotspot_lat_std_deg"])
            lon = rng.normal(center_lon, config["task_hotspot_lon_std_deg"])
            return (
                float(np.clip(lat, config["task_lat_min_deg"], config["task_lat_max_deg"])),
                float(np.clip(lon, config["task_lon_min_deg"], config["task_lon_max_deg"])),
            )
    return (
        float(rng.uniform(config["task_lat_min_deg"], config["task_lat_max_deg"])),
        float(rng.uniform(config["task_lon_min_deg"], config["task_lon_max_deg"])),
    )


def _build_tasks(
    config: Dict[str, Any],
    satellites: Sequence[Satellite],
    rng: np.random.RandomState,
) -> List[Task]:
    task_count, _, _ = resolved_counts(config)
    required_modes = tuple(config["task_required_modes"])
    required_bands = tuple(config["task_required_bands"])
    tasks: List[Task] = []
    for index in range(task_count):
        latitude, longitude = _sample_task_location(rng, config)
        duration = float(rng.uniform(config["task_duration_min_s"], config["task_duration_max_s"]))
        release_s = float(rng.uniform(config["task_release_min_s"], config["task_release_max_s"]))
        deadline_min = config["task_deadline_min_s"]
        deadline_max = config["task_deadline_max_s"]
        if deadline_min is None:
            deadline_min = config["horizon_s"]
        if deadline_max is None:
            deadline_max = config["horizon_s"]
        deadline_s = float(rng.uniform(deadline_min, max(deadline_min, deadline_max)))
        deadline_s = max(deadline_s, release_s + duration)
        deadline_s = min(config["horizon_s"], deadline_s)
        priority = int(rng.randint(config["task_priority_min"], config["task_priority_max"] + 1))
        reward = float(priority)
        optimal_center = float(rng.uniform(0.0, config["horizon_s"]))
        optimal_half_width = min(config["horizon_s"] * config["task_optimal_half_width_max_fraction"], max(config["task_optimal_half_width_min_s"], config["horizon_s"] * config["task_optimal_half_width_horizon_fraction"]))
        tasks.append(
            Task(
                task_id="TASK-%05d" % (index + 1),
                latitude_deg=latitude,
                longitude_deg=longitude,
                release_s=release_s,
                deadline_s=deadline_s,
                duration_s=duration,
                priority=priority,
                profit=reward,
                anchor_satellite_id="",
                anchor_time_s=0.0,
                data_mb=float(rng.uniform(config["task_data_min_mb"], config["task_data_max_mb"])),
                energy_wh=float(rng.uniform(config["task_energy_min_wh"], config["task_energy_max_wh"])),
                revisit_count=int(rng.randint(config["task_revisit_count_min"], config["task_revisit_count_max"] + 1)),
                required_mode=str(required_modes[int(rng.randint(0, len(required_modes)))]),
                required_band=str(required_bands[int(rng.randint(0, len(required_bands)))]),
                optimal_window_start_s=max(0.0, optimal_center - optimal_half_width),
                optimal_window_end_s=min(config["horizon_s"], optimal_center + optimal_half_width),
                min_quality=config["min_imaging_quality"] if config["enable_quality_constraints"] else 0.0,
            )
        )
    return tasks


def _forbidden_windows(
    config: Dict[str, Any],
    satellites: Sequence[Satellite],
    rng: np.random.RandomState,
) -> Dict[str, List[Tuple[float, float]]]:
    if not config["enable_forbidden_windows"] or config["forbidden_window_count"] <= 0:
        return {satellite.satellite_id: [] for satellite in satellites}
    result: Dict[str, List[Tuple[float, float]]] = {}
    for satellite in satellites:
        intervals: List[Tuple[float, float]] = []
        for _ in range(int(config["forbidden_window_count"])):
            duration = min(float(config["forbidden_window_duration_s"]), config["horizon_s"] / 4.0)
            start = float(rng.uniform(0.0, max(1.0, config["horizon_s"] - duration)))
            intervals.append((start, start + duration))
        result[satellite.satellite_id] = sorted(intervals)
    return result


def _generate_core(config: Dict[str, Any]) -> Instance:
    """使用统一领域模型生成确定性的场景实例。"""
    validate_config(config)
    rng = np.random.RandomState(int(config["seed"]))
    satellites = _build_satellites(config)
    tasks = _build_tasks(config, satellites, rng)
    forbidden = _forbidden_windows(config, satellites, rng)

    # 每颗卫星只传播一次；目标轨迹逐任务复用后释放。
    times = np.arange(0, math.floor(config["horizon_s"]) + 1, dtype=np.int64)
    satellite_series = {sat.satellite_id: satellite_positions_eci(sat, times) for sat in satellites}
    generated: List[Candidate] = []
    generated_tasks: List[Task] = []
    for task in tasks:
        target_series = target_positions_eci(task.latitude_deg, task.longitude_deg, times)
        task_windows: List[Candidate] = []
        for satellite in satellites:
            task_windows.extend(
                _windows_for_task(config, satellite, task, forbidden.get(satellite.satellite_id, ()),
                                  times, satellite_series[satellite.satellite_id], target_series)
            )
        generated_tasks.append(task)
        generated.extend(task_windows)

    windows: List[Candidate] = []
    for candidate_id, item in enumerate(generated):
        windows.append(
            replace(
                item,
                candidate_id=candidate_id,
                window_id="W-%s-%s-%03d" % (item.satellite_id, item.task_id, candidate_id),
            )
        )
    effective = effective_values(config)
    return Instance(
        instance_id=config["instance_id"],
        family_id=str(config.get("family_id") or "satellite-scheduling-llm-%s-v1" % config["profile"].replace("_", "-")),
        seed=int(config["seed"]), generator_version="eos-parameterized-v3",
        horizon_s=float(config["horizon_s"]), step_s=float(config["step_s"]),
        earth_radius_m=EARTH_RADIUS_M, gravitational_parameter_m3_s2=GRAVITATIONAL_PARAMETER_M3_S2,
        earth_rotation_rad_s=EARTH_ROTATION_RAD_S, theta0_rad=THETA0_RAD,
        min_elevation_deg=float(config["min_elevation_deg"]),
        max_off_nadir_deg=float(config["max_off_nadir_deg"]), preparation_s=float(config["preparation_s"]),
        satellites=satellites, tasks=generated_tasks, candidates=windows,
        environment_config=effective, forbidden_windows=forbidden,
    )


def _apply_deadline_quantile(instance: Instance, config: Dict[str, Any]) -> Instance:
    """按照各任务的可见机会分位数设置截止期并裁剪窗口。"""
    quantile_min = config.get("scenario_deadline_quantile_min")
    quantile_max = config.get("scenario_deadline_quantile_max")
    if quantile_min is None and quantile_max is None:
        return instance
    if quantile_min is None or quantile_max is None:
        raise ValueError("截止期分位数必须同时提供最小值和最大值")
    quantile_min = float(quantile_min)
    quantile_max = float(quantile_max)
    if not 0.0 <= quantile_min <= quantile_max <= 1.0:
        raise ValueError("截止期分位数须满足 0 <= 最小值 <= 最大值 <= 1")

    candidates_by_task: Dict[str, List[Any]] = {
        task.task_id: [] for task in instance.tasks
    }
    for candidate in instance.candidates:
        candidates_by_task.setdefault(candidate.task_id, []).append(candidate)

    seed = int(config.get("seed", instance.seed))
    rng = random.Random(seed + int(config.get("scenario_deadline_seed_offset", DEFAULT_CONFIG["scenario_deadline_seed_offset"])))
    deadlines: Dict[str, float] = {}
    for task in instance.tasks:
        choices = candidates_by_task.get(task.task_id, [])
        if not choices:
            deadlines[task.task_id] = float(task.deadline_s)
            continue
        first_start = min(
            max(float(item.window_start_s), float(task.release_s))
            for item in choices
        )
        last_end = max(float(item.window_end_s) for item in choices)
        quantile = rng.uniform(quantile_min, quantile_max)
        deadline = first_start + quantile * max(0.0, last_end - first_start)
        deadlines[task.task_id] = min(
            float(instance.horizon_s),
            max(math.ceil(first_start + float(task.duration_s)), deadline),
        )

    instance.tasks = [
        replace(task, deadline_s=deadlines[task.task_id]) for task in instance.tasks
    ]
    task_by_id = instance.task_by_id()
    clipped_candidates = []
    for candidate in instance.candidates:
        task = task_by_id[candidate.task_id]
        start = math.ceil(max(0.0, candidate.window_start_s, task.release_s))
        end = math.floor(min(instance.horizon_s, candidate.window_end_s, task.deadline_s))
        if end - start >= float(task.duration_s) - 1e-6:
            clipped_candidates.append(
                replace(candidate, window_start_s=start, window_end_s=end)
            )
    instance.candidates = clipped_candidates
    environment = dict(instance.environment_config or {})
    environment.update(
        scenario_deadline_mode="visible_opportunity_quantile",
        scenario_deadline_quantile_min=quantile_min,
        scenario_deadline_quantile_max=quantile_max,
        scenario_deadline_seed_offset=int(
            config.get("scenario_deadline_seed_offset", DEFAULT_CONFIG["scenario_deadline_seed_offset"])
        ),
    )
    instance.environment_config = environment
    return instance


def _generate_configured_instance(config: Dict[str, Any]) -> Instance:
    effective = normalize_generation_config(config)
    instance = _generate_core(effective)
    if effective.get("transition_model") == "three_axis_piecewise_static":
        instance.environment_config["transition_model"] = "three_axis_piecewise_static"
        instance.environment_config["attitude_approximation"] = "Window midpoint static roll angle; pitch and yaw set to zero; three-axis model varying with start time not yet established"
        instance.candidates = [replace(c,
            roll_deg=float(c.pointing_angle_deg or 0.0) * float(c.look_side or 1),
            pitch_deg=0.0, yaw_deg=0.0,
            attitude_reference_time_s=(c.window_start_s + c.window_end_s) / 2.0)
            for c in instance.candidates]
    if effective.get("energy_model") == "duration_plus_fixed_transition":
        instance.environment_config.update({"energy_model": effective["energy_model"],
            "transition_energy_wh": float(effective["transition_energy_wh"]),
            "observation_energy_wh_per_s": float(effective["observation_energy_wh_per_s"]),
            "observation_storage_mb_per_s": float(effective["observation_storage_mb_per_s"]),
            "resource_parameter_source": "Public paper does not specify capacity/consumption rate; values are explicit reconstruction parameters"})
        instance.tasks = [replace(task,
            energy_wh=task.duration_s * float(effective["observation_energy_wh_per_s"]),
            data_mb=task.duration_s * float(effective["observation_storage_mb_per_s"])) for task in instance.tasks]
    # 场景名称作为元数据保存，供筛选与复现实验使用。
    if effective.get("scenario"):
        instance.environment_config = dict(instance.environment_config or {})
        instance.environment_config["scenario"] = resolve_scenario_name(
            str(effective["scenario"])
        )
        instance.environment_config["scenario_label"] = SCENARIO_LABELS[
            instance.environment_config["scenario"]
        ]
    return instance


def generate_instance(config: Dict[str, Any]) -> Instance:
    """通过唯一参数化核心生成实例，圆轨道与椭圆轨道共用同一流程。"""
    explicit = dict(config)
    for suffix in ("min", "max"):
        old_key = "revisit_count_" + suffix
        new_key = "task_revisit_count_" + suffix
        if old_key in explicit and (new_key not in explicit or explicit[new_key] == DEFAULT_CONFIG[new_key]):
            explicit[new_key] = explicit[old_key]
    effective = dict(DEFAULT_CONFIG)
    effective.update(_apply_profile(explicit))
    effective.update(FIXED_GENERATION_VALUES)
    instance = _generate_configured_instance(effective)
    return _apply_deadline_quantile(instance, effective)


def generate_and_save(config: Dict[str, Any], output_root: str) -> Tuple[Instance, Dict[str, str]]:
    instance = generate_instance(config)
    directory = os.path.join(output_root, instance.instance_id)
    paths = save_instance(instance, directory)
    return instance, paths
