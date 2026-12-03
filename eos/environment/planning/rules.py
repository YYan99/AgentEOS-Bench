"""Observation satellite continuous-time scheduling kernel and independent validator.

This file does not import environment.scenario.physics, so orbit propagation is not executed during the running phase.
Candidate represents a continuous visible window; the algorithm separately provides the start time within the window.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from numbers import Integral, Real
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from ...base.models import Candidate, Instance, Schedule, Task, ValidationResult

# 时间窗、转移与禁用区间共用 1 毫秒容差；构造器也在此容差内寻找起点。
TIME_TOLERANCE_S = 1e-3


def _environment_config(instance: Instance) -> Mapping[str, object]:
    return instance.environment_config or {}


def _is_extended(instance: Instance, key: str) -> bool:
    return bool(_environment_config(instance).get(key, False))


def task_visit_limit(instance: Instance, task: Task) -> int:
    """单次观测开关启用时最多观测一次，否则按任务的重访次数限制。"""
    config = _environment_config(instance)
    if bool(config.get("enforce_single_observation", False)):
        return 1
    return max(1, int(task.revisit_count))


def _transition_time(instance: Instance, previous: Candidate, current: Candidate) -> float:
    """Return the preparation/attitude transition time between adjacent candidates of the same satellite based on instance configuration."""
    if previous.satellite_id != current.satellite_id:
        return 0.0
    if _environment_config(instance).get("transition_model") == "fixed_transition_10s":
        return 10.0
    if _environment_config(instance).get("transition_model") == "three_axis_piecewise_static":
        before = (previous.roll_deg, previous.pitch_deg, previous.yaw_deg)
        after = (current.roll_deg, current.pitch_deg, current.yaw_deg)
        if any(value is None for value in before + after):
            raise ValueError("The three-axis transition model requires explicit attitude input")
        delta = sum(abs(float(a) - float(b)) for a, b in zip(before, after))
        if delta <= 10.0:
            return 11.66
        if delta <= 30.0:
            return 5.0 + delta / 1.5
        if delta <= 60.0:
            return 10.0 + delta / 2.0
        if delta <= 90.0:
            return 16.0 + delta / 2.5
        return 22.0 + delta / 3.0
    preparation = float(instance.preparation_s)
    previous_angle = previous.pointing_angle_deg
    current_angle = current.pointing_angle_deg
    rate = float(_environment_config(instance).get("transition_rate_deg_s", 0.0) or 0.0)
    if previous_angle is None or current_angle is None or rate <= 0.0:
        return preparation
    delta = abs(float(previous_angle) - float(current_angle))
    if previous.look_side is not None and current.look_side is not None:
        if int(previous.look_side) != int(current.look_side):
            delta += min(180.0, delta + 15.0)
    return preparation + delta / rate


def _transition_reader(instance, indexes):
    """Use problem-local memoization without changing the independent validator."""
    if indexes is None:
        return lambda previous, current: _transition_time(instance, previous, current)
    return indexes.transition_reader(instance)


def _task_resource(task, name: str, default: float = 0.0) -> float:
    value = getattr(task, name, None)
    return float(default if value is None else value)


def _resource_errors(
    instance: Instance,
    selected_candidate_ids: Sequence[int],
    start_times_s: Mapping[int, float],
    *, indexes=None,
) -> List[str]:
    """Calculate orbit-level energy/storage accumulation for extended instances and return limit-exceeded errors."""
    if not (_is_extended(instance, "enable_energy_constraints") or _is_extended(instance, "enable_storage_constraints")):
        return []
    config = _environment_config(instance)
    lookup = indexes.refresh(instance) if indexes is not None else instance
    by_id = lookup.candidate_by_id()
    task_by_id = lookup.task_by_id()
    satellite_by_id = lookup.satellite_by_id()
    reset_per_orbit = bool(config.get("resource_reset_per_orbit", True))
    usage: Dict[Tuple[str, int], Tuple[float, float]] = {}
    previous_by_satellite: Dict[str, Candidate] = {}
    transition_time = _transition_reader(instance, indexes)
    ordered = sorted(
        (by_id[item] for item in selected_candidate_ids if item in by_id),
        key=lambda item: (item.satellite_id, float(start_times_s.get(item.candidate_id, item.window_start_s))),
    )
    errors: List[str] = []
    for candidate in ordered:
        task = task_by_id[candidate.task_id]
        previous = previous_by_satellite.get(candidate.satellite_id)
        transition = transition_time(previous, candidate) if previous is not None else 0.0
        rate = float(config.get("transition_rate_deg_s", 0.0) or 0.0)
        preparation = float(instance.preparation_s)
        slew_degrees = max(0.0, transition - preparation) * rate
        if config.get("energy_model") == "duration_plus_fixed_transition":
            maneuver_energy = float(config.get("transition_energy_wh", 0.0)) if previous is not None else 0.0
        else:
            maneuver_energy = slew_degrees * float(config.get("maneuver_energy_wh_per_degree", 0.0) or 0.0)
        energy_value = _task_resource(task, "energy_wh") + maneuver_energy
        storage_value = _task_resource(task, "data_mb")
        orbit_index = int(candidate.orbit_index or 0) if reset_per_orbit else -1
        key = (candidate.satellite_id, orbit_index)
        old_energy, old_storage = usage.get(key, (0.0, 0.0))
        new_energy = old_energy + energy_value
        new_storage = old_storage + storage_value
        usage[key] = (new_energy, new_storage)
        satellite = satellite_by_id[candidate.satellite_id]
        energy_capacity = float(
            satellite.energy_capacity_wh
            if satellite.energy_capacity_wh is not None
            else config.get("energy_capacity_wh", float("inf"))
        )
        storage_capacity = float(
            satellite.storage_capacity_mb
            if satellite.storage_capacity_mb is not None
            else config.get("storage_capacity_mb", float("inf"))
        )
        if config.get("enable_energy_constraints", False) and new_energy > energy_capacity + TIME_TOLERANCE_S:
            errors.append("Satellite %s energy limit exceeded in orbit %d" % (candidate.satellite_id, orbit_index))
        if config.get("enable_storage_constraints", False) and new_storage > storage_capacity + TIME_TOLERANCE_S:
            errors.append("Satellite %s storage limit exceeded in orbit %d" % (candidate.satellite_id, orbit_index))
        previous_by_satellite[candidate.satellite_id] = candidate
    return errors


def _contains_forbidden(intervals, start_s: float, end_s: float) -> bool:
    return any(
        start_s < float(end) - TIME_TOLERANCE_S
        and end_s > float(start) + TIME_TOLERANCE_S
        for start, end in intervals
    )


def _effective_profit(instance: Instance, task, start_s: float) -> float:
    profit = float(task.profit)
    if not _is_extended(instance, "enable_time_dependent_profit"):
        return profit
    if task.optimal_window_start_s is None or task.optimal_window_end_s is None:
        return profit
    if float(task.optimal_window_start_s) <= start_s <= float(task.optimal_window_end_s):
        return profit
    distance = min(
        abs(start_s - float(task.optimal_window_start_s)),
        abs(start_s - float(task.optimal_window_end_s)),
    )
    decay_rate = float(_environment_config(instance).get("priority_decay_rate", 0.0) or 0.0)
    return profit * math.exp(-decay_rate * distance)


def _capability_mismatch(instance: Instance, candidate: Candidate, task, satellite) -> bool:
    if not _is_extended(instance, "enable_capability_constraints"):
        return False
    supported_modes = satellite.supported_modes
    supported_bands = satellite.supported_bands
    if task.required_mode is not None and supported_modes is not None:
        if task.required_mode not in supported_modes:
            return True
    if task.required_band is not None and supported_bands is not None:
        if task.required_band not in supported_bands:
            return True
    return False


def _placement_conflict(
    first: Candidate,
    first_start_s: float,
    second: Candidate,
    second_start_s: float,
    preparation_s: float,
) -> bool:
    if first.satellite_id != second.satellite_id:
        return False
    first_end = first_start_s + first.duration_s
    second_end = second_start_s + second.duration_s
    first_before_second = first_end + preparation_s <= second_start_s + TIME_TOLERANCE_S
    second_before_first = second_end + preparation_s <= first_start_s + TIME_TOLERANCE_S
    return not (first_before_second or second_before_first)


def _duration(candidate: Candidate, task_by_id: Mapping[str, Task]) -> float:
    """Read duration from the caller's existing task index to avoid rebuilding tables in hot loops."""
    return task_by_id[candidate.task_id].duration_s


def feasible_start_segments(
    instance: Instance,
    selected_candidate_ids: Sequence[int],
    start_times_s: Mapping[int, float],
    candidate_id: int,
    *, indexes=None,
) -> List[Tuple[float, float]]:
    """计算窗口、已安排观测和禁用时段共同允许的起始时间片段。"""
    try:
        candidate_id = parse_candidate_id(candidate_id)
    except ValueError:
        return []
    lookup = indexes.refresh(instance) if indexes is not None else instance
    by_id = lookup.candidate_by_id()
    candidate = by_id.get(candidate_id)
    if candidate is None or candidate_id in selected_candidate_ids:
        return []
    task_by_id = lookup.task_by_id()
    task = task_by_id.get(candidate.task_id)
    satellite = lookup.satellite_by_id().get(candidate.satellite_id)
    if task is None or satellite is None or _capability_mismatch(instance, candidate, task, satellite):
        return []
    if sum(by_id[item].task_id == candidate.task_id for item in selected_candidate_ids if item in by_id) >= task_visit_limit(instance, task):
        return []
    if _is_extended(instance, "enable_quality_constraints") and candidate.quality_score is not None and task.min_quality is not None:
        if float(candidate.quality_score) + TIME_TOLERANCE_S < float(task.min_quality):
            return []
    lower = max(float(candidate.window_start_s), float(task.release_s))
    upper = min(float(candidate.window_end_s), float(task.deadline_s)) - float(task.duration_s)
    if not math.isfinite(lower) or not math.isfinite(upper) or upper < lower - TIME_TOLERANCE_S:
        return []
    segments = [(lower, upper)]
    transition_time = _transition_reader(instance, indexes)

    def subtract(left: float, right: float) -> None:
        nonlocal segments
        remaining = []
        for start, end in segments:
            if right <= start or left >= end:
                remaining.append((start, end))
            else:
                if left >= start:
                    remaining.append((start, min(left, end)))
                if right <= end:
                    remaining.append((max(right, start), end))
        segments = remaining

    for item_id in selected_candidate_ids:
        item = by_id.get(item_id)
        if item is None or item.satellite_id != candidate.satellite_id:
            continue
        if item_id not in start_times_s or not math.isfinite(float(start_times_s[item_id])):
            return []
        item_start = float(start_times_s[item_id])
        item_end = item_start + task_by_id[item.task_id].duration_s
        subtract(
            item_start - task.duration_s - transition_time(candidate, item) + TIME_TOLERANCE_S,
            item_end + transition_time(item, candidate) - TIME_TOLERANCE_S,
        )
    if _is_extended(instance, "enable_forbidden_windows"):
        for start, end in instance.forbidden_windows.get(candidate.satellite_id, ()):
            subtract(float(start) - task.duration_s + TIME_TOLERANCE_S, float(end) - TIME_TOLERANCE_S)
    return [(start, end) for start, end in segments if start <= end + TIME_TOLERANCE_S]


def find_earliest_feasible_start(
    instance: Instance,
    selected_candidate_ids: Sequence[int],
    start_times_s: Dict[int, float],
    candidate_id: int,
    *, indexes=None,
) -> Optional[float]:
    """按可行片段查找最早起点，并在该片段内验证资源占用。"""
    try:
        candidate_id = parse_candidate_id(candidate_id)
    except ValueError:
        return None
    for lower, upper in feasible_start_segments(
        instance, selected_candidate_ids, start_times_s, candidate_id, indexes=indexes
    ):
        for start in (lower, upper):
            if (_is_extended(instance, "enable_energy_constraints") or _is_extended(instance, "enable_storage_constraints")):
                starts = dict(start_times_s)
                starts[candidate_id] = start
                if _resource_errors(instance, list(selected_candidate_ids) + [candidate_id], starts,
                                    indexes=indexes):
                    continue
            return float(start)
    return None


def is_candidate_feasible(
    instance: Instance,
    selected_candidate_ids: Sequence[int],
    candidate_id: int,
    start_times_s: Optional[Dict[int, float]] = None,
) -> bool:
    """Check if a candidate can be continuously inserted within its window."""
    starts = start_times_s if start_times_s is not None else {}
    return find_earliest_feasible_start(
        instance, selected_candidate_ids, starts, candidate_id
    ) is not None


def parse_candidate_id(value: object) -> int:
    """接受整数、整数值浮点数和十进制整数字符串，拒绝截断与布尔值。"""
    if isinstance(value, bool):
        raise ValueError("候选编号不能是布尔值")
    if isinstance(value, str):
        text = value.strip()
        digits = text[1:] if text[:1] in ("+", "-") else text
        if not digits or not digits.isascii() or not digits.isdecimal():
            raise ValueError("候选编号必须是整数")
        return int(text)
    if not isinstance(value, (Integral, Real)):
        raise ValueError("候选编号必须是整数标量")
    try:
        result = int(value)
        if value != result:
            raise ValueError("候选编号必须是整数")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("候选编号必须是有限整数") from exc
    return result


def parse_start_time(value: object) -> float:
    """接受有限实数标量和数值字符串，拒绝布尔值、数组及隐式转换对象。"""
    if isinstance(value, bool) or not isinstance(value, (Real, str)):
        raise ValueError("开始时间必须为实数标量")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("开始时间必须为有限数值") from exc
    if not math.isfinite(result):
        raise ValueError("Non-finite continuous start time")
    return result


def validate_schedule(instance: Instance, schedule: Schedule, *, indexes=None,
                      _validated_prefix=0) -> ValidationResult:
    """Independently check algorithm output, without using masks or conflict tables generated during algorithm execution."""
    errors: List[str] = []
    lookup = indexes.refresh(instance) if indexes is not None else instance
    by_id = lookup.candidate_by_id()
    task_by_id = lookup.task_by_id()
    satellite_by_id = lookup.satellite_by_id()
    visits_by_task: Dict[str, int] = {}
    placements: List[Tuple[Candidate, float]] = []
    seen_ids = set()
    raw_starts = getattr(schedule, "start_times_s", None)
    raw_ids = getattr(schedule, "selected_candidate_ids", None)
    if not isinstance(raw_starts, Mapping) or not isinstance(raw_ids, (list, tuple)):
        return ValidationResult(False, ["排程必须提供候选编号列表和开始时间映射"], 0.0, {})
    start_times_s = {}
    for raw_id, raw_start in raw_starts.items():
        try:
            candidate_id = parse_candidate_id(raw_id)
            if candidate_id in start_times_s:
                errors.append("开始时间映射包含重复候选编号：%d" % candidate_id)
                continue
            start = parse_start_time(raw_start)
            start_times_s[candidate_id] = start
        except (TypeError, ValueError, OverflowError) as exc:
            errors.append("开始时间条目无效：候选编号=%r，开始时间=%r；%s" % (raw_id, raw_start, exc))

    for raw_id in raw_ids:
        try:
            candidate_id = parse_candidate_id(raw_id)
        except ValueError:
            errors.append("候选编号不是有限整数：%r" % (raw_id,))
            continue
        if candidate_id in seen_ids:
            errors.append("Duplicate selection candidate_id=%d" % candidate_id)
            continue
        seen_ids.add(candidate_id)
        candidate = by_id.get(candidate_id)
        if candidate is None:
            errors.append("candidate_id does not exist: %d" % candidate_id)
            continue
        task = task_by_id.get(candidate.task_id)
        if task is None:
            errors.append("Candidate references unknown task: candidate_id=%d" % candidate_id)
            continue
        if candidate.satellite_id not in satellite_by_id:
            errors.append("Candidate references unknown satellite: candidate_id=%d" % candidate_id)
            continue
        if _capability_mismatch(instance, candidate, task, satellite_by_id[candidate.satellite_id]):
            errors.append("Satellite capabilities do not meet task requirements: candidate_id=%d" % candidate_id)
        visits_by_task[candidate.task_id] = visits_by_task.get(candidate.task_id, 0) + 1
        visit_limit = task_visit_limit(instance, task)
        if visits_by_task[candidate.task_id] > visit_limit:
            errors.append(
                "Task revisit count exceeded: %s, required=%d, actual=%d"
                % (
                    candidate.task_id,
                    int(task.revisit_count),
                    visits_by_task[candidate.task_id],
                )
            )

        if candidate_id not in start_times_s:
            errors.append("Missing continuous start time: candidate_id=%d" % candidate_id)
            continue
        start_s = float(start_times_s[candidate_id])
        if not math.isfinite(start_s):
            errors.append("Non-finite continuous start time: candidate_id=%d" % candidate_id)
            continue
        end_s = start_s + task.duration_s
        lower = max(candidate.window_start_s, task.release_s)
        upper = min(candidate.window_end_s - task.duration_s, task.deadline_s - task.duration_s)
        if start_s < lower - TIME_TOLERANCE_S or start_s > upper + TIME_TOLERANCE_S:
            errors.append(
                "Start time not in continuous window: candidate_id=%d, start=%.6f, range=[%.6f, %.6f]"
                % (candidate_id, start_s, lower, upper)
            )
        if end_s <= start_s + TIME_TOLERANCE_S:
            errors.append("Invalid candidate time interval: candidate_id=%d" % candidate_id)
        if _is_extended(instance, "enable_forbidden_windows"):
            if _contains_forbidden(
                instance.forbidden_windows.get(candidate.satellite_id, ()), start_s, end_s
            ):
                errors.append("Hit satellite disabled window: candidate_id=%d" % candidate_id)
        if _is_extended(instance, "enable_quality_constraints"):
            if candidate.quality_score is not None and task.min_quality is not None:
                if float(candidate.quality_score) + TIME_TOLERANCE_S < float(task.min_quality):
                    errors.append("Insufficient imaging quality: candidate_id=%d" % candidate_id)
        placements.append((candidate, start_s))

    # Preserve original pair/error order while avoiding unrelated satellites.
    by_satellite = {}
    for index, placement in enumerate(placements):
        by_satellite.setdefault(placement[0].satellite_id, []).append(index)
    transition_time = _transition_reader(instance, indexes)
    for left_index, (first, first_start) in enumerate(placements):
        positions = by_satellite[first.satellite_id]
        for right_index in positions[bisect_left(positions, max(left_index + 1, _validated_prefix)):]:
            second, second_start = placements[right_index]
            if first_start <= second_start:
                first_end = first_start + _duration(first, task_by_id)
                conflict = first_end + transition_time(first, second) > second_start + TIME_TOLERANCE_S
            else:
                second_end = second_start + _duration(second, task_by_id)
                conflict = second_end + transition_time(second, first) > first_start + TIME_TOLERANCE_S
            if conflict:
                errors.append(
                    "Satellite %s time conflict: candidate %d and %d"
                    % (first.satellite_id, first.candidate_id, second.candidate_id)
                )

    if not errors and (_is_extended(instance, "enable_energy_constraints") or _is_extended(instance, "enable_storage_constraints")):
        errors.extend(_resource_errors(instance, [item.candidate_id for item, _ in placements],
                                       start_times_s, indexes=indexes))
    selected_profit = sum(
        _effective_profit(instance, task_by_id[item.task_id], start_s)
        for item, start_s in placements
    )
    return ValidationResult(
        valid=not errors,
        errors=errors,
        selected_profit=float(selected_profit),
        visits_by_task=visits_by_task,
    )
