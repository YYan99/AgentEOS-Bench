"""依据统一物理内核生成可见窗口。"""
from __future__ import annotations
import math
from typing import Any, Dict, List, Tuple, Sequence, Optional
import numpy as np
from ...base.models import Satellite, Task, Candidate
from .physics import GRAVITATIONAL_PARAMETER_M3_S2
from .configuration import effective_values
from .physics import satellite_positions_eci, target_positions_eci, geometry_from_positions

def _subtract_intervals(
    intervals: Sequence[Tuple[float, float]], forbidden: Sequence[Tuple[float, float]]
) -> List[Tuple[float, float]]:
    remaining = [(float(start), float(end)) for start, end in intervals if end > start]
    for forbidden_start, forbidden_end in forbidden:
        updated: List[Tuple[float, float]] = []
        for start, end in remaining:
            if forbidden_end <= start or forbidden_start >= end:
                updated.append((start, end))
                continue
            if forbidden_start > start:
                updated.append((start, min(end, forbidden_start)))
            if forbidden_end < end:
                updated.append((max(start, forbidden_end), end))
        remaining = updated
    return [(start, end) for start, end in remaining if end > start]


def _intervals_from_mask(times_s: np.ndarray, visible: np.ndarray) -> List[Tuple[float, float]]:
    intervals: List[Tuple[float, float]] = []
    start_index: Optional[int] = None
    values = visible.tolist()
    for index, flag in enumerate(values):
        if flag and start_index is None:
            start_index = index
        if (not flag or index == len(values) - 1) and start_index is not None:
            end_index = index if flag and index == len(values) - 1 else index - 1
            start = int(times_s[start_index])
            end = int(times_s[end_index])
            if end > start:
                intervals.append((max(0, start), min(int(times_s[-1]), end)))
            start_index = None
    return intervals


def _windows_for_task(
    config: Dict[str, Any],
    satellite: Satellite,
    task: Task,
    forbidden: Sequence[Tuple[float, float]],
    times: Optional[np.ndarray] = None,
    satellite_positions: Optional[np.ndarray] = None,
    target_positions: Optional[np.ndarray] = None,
) -> List[Candidate]:
    if config["enable_capability_constraints"]:
        if task.required_mode not in satellite.supported_modes or task.required_band not in satellite.supported_bands:
            return []
    if times is None:
        times = np.arange(0, math.floor(config["horizon_s"]) + 1, dtype=np.int64)
    if satellite_positions is None:
        satellite_positions = satellite_positions_eci(satellite, times)
    if target_positions is None:
        target_positions = target_positions_eci(task.latitude_deg, task.longitude_deg, times)
    elevations, off_nadir = geometry_from_positions(satellite_positions, target_positions)
    effective = effective_values(config)
    visible = (elevations >= config["min_elevation_deg"]) & (
        off_nadir <= float(effective["effective_max_off_nadir_deg"])
    )
    if config["enable_quality_constraints"]:
        quality = np.exp(-off_nadir / max(float(config["max_off_nadir_deg"]), 1e-6))
        visible &= quality >= max(task.min_quality, config["min_imaging_quality"])
    intervals = _intervals_from_mask(times, visible)
    if config["enable_forbidden_windows"]:
        intervals = _subtract_intervals(intervals, forbidden)

    period_s = 2.0 * math.pi / math.sqrt(
        GRAVITATIONAL_PARAMETER_M3_S2 / satellite.semi_major_axis_m ** 3
    )
    windows: List[Candidate] = []
    for index, (start, end) in enumerate(intervals[: config["max_windows_per_satellite_task"]]):
        # 向内取整并裁至规划时域，避免扩张真实可见区间。
        feasible_start = math.ceil(max(0.0, start, task.release_s))
        feasible_end = math.floor(min(config["horizon_s"], end, task.deadline_s))
        if feasible_end - feasible_start < task.duration_s:
            continue
        midpoint = np.asarray([(feasible_start + feasible_end) // 2])
        mid_satellite = satellite_positions_eci(satellite, midpoint)
        mid_target = target_positions_eci(task.latitude_deg, task.longitude_deg, midpoint)
        mid_elevation, mid_off_nadir = geometry_from_positions(mid_satellite, mid_target)
        quality_score = float(math.exp(-float(mid_off_nadir[0]) / max(config["max_off_nadir_deg"], 1e-6)))
        cross_track = float(np.cross(mid_satellite[0], mid_target[0])[2])
        windows.append(
            Candidate(
                candidate_id=-1,
                window_id="",
                satellite_id=satellite.satellite_id,
                task_id=task.task_id,
                orbit_index=int(math.floor(feasible_start / period_s)),
                window_start_s=feasible_start,
                window_end_s=feasible_end,
                duration_s=task.duration_s,
                min_elevation_deg=float(np.min(elevations[(times >= feasible_start) & (times <= feasible_end)])) if np.any(visible) else float(mid_elevation[0]),
                max_off_nadir_deg=float(np.max(off_nadir[(times >= feasible_start) & (times <= feasible_end)])) if np.any(visible) else float(mid_off_nadir[0]),
                quality_score=quality_score,
                pointing_angle_deg=float(mid_off_nadir[0]),
                look_side=1 if cross_track >= 0.0 else -1,
            )
        )
    return windows
