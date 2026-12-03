"""排程的单步编辑与有限起点查询。"""

from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence, Tuple

from ...base.models import PlacementResult, PlanningState
from .rules import feasible_start_segments
from .state_validation import remember


def start_options(problem, state: PlanningState, candidate_id: int,
                  preferred_start_s: Optional[float] = None) -> Tuple[float, ...]:
    """Return the start times of validated placements in their original order."""
    return tuple(result.start_s for result in placement_options(
        problem, state, candidate_id, preferred_start_s))


def placement_options(problem, state: PlanningState, candidate_id: int,
                      preferred_start_s: Optional[float] = None) -> Tuple[PlacementResult, ...]:
    """Retain each trial's state and report so callers need not validate it again."""
    return tuple(_placements(problem, state, candidate_id, preferred_start_s))


def first_placement(problem, state: PlanningState, candidate_id: int,
                    preferred_start_s: Optional[float] = None) -> Optional[PlacementResult]:
    """Validate in selection order and stop at the first accepted placement."""
    return next(_placements(problem, state, candidate_id, preferred_start_s), None)


def _placements(problem, state, candidate_id, preferred_start_s):
    indexes = getattr(problem, '_indexes', None)
    lookup = indexes.refresh(problem.snapshot) if indexes is not None else problem.snapshot
    segments = feasible_start_segments(problem.snapshot, state.selected_candidate_ids,
                                       state.start_times_s, int(candidate_id), indexes=indexes)
    candidate = lookup.candidate_by_id().get(int(candidate_id))
    if candidate is None:
        return
    task = lookup.task_by_id()[candidate.task_id]
    preferred = () if preferred_start_s is None else (float(preferred_start_s),)
    optimal = tuple(float(value) for value in
                    (task.optimal_window_start_s, task.optimal_window_end_s) if value is not None)
    options = set()
    for lower, upper in segments:
        points = (lower, upper, (lower + upper) / 2.0) + preferred + optimal
        for point in points:
            point = min(upper, max(lower, point))
            if not math.isfinite(point) or point in options:
                continue
            options.add(point)
    if preferred_start_s is not None:
        ordered = sorted(options, key=lambda point: (abs(point - preferred_start_s), point))
    else:
        ordered = sorted(options)
    for point in ordered:
        result = problem.place(state, candidate_id, point)
        if result.accepted:
            yield result


def edit_schedule(problem, state: PlanningState, remove_ids: Iterable[int] = (),
                  additions: Sequence[Tuple[int, float]] = (),
                  fixed_state: Optional[PlanningState] = None) -> PlacementResult:
    """一次性验证编辑后的完整计划，失败时保持原状态。"""
    removed = set(int(item) for item in remove_ids)
    if fixed_state is not None and removed.intersection(fixed_state.selected_candidate_ids):
        return PlacementResult(False, state, errors=("Fixed observation cannot be removed",))
    selected = [item for item in state.selected_candidate_ids if item not in removed]
    starts = {item: state.start_times_s[item] for item in selected if item in state.start_times_s}
    for raw_id, raw_start in additions:
        candidate_id = int(raw_id)
        if fixed_state is not None and candidate_id in fixed_state.selected_candidate_ids:
            if candidate_id not in selected or raw_start != fixed_state.start_times_s[candidate_id]:
                return PlacementResult(False, state, errors=("Fixed observation cannot be moved",))
        if candidate_id not in selected:
            selected.append(candidate_id)
        starts[candidate_id] = float(raw_start)
    if fixed_state is not None and any(
        item not in selected or starts.get(item) != fixed_state.start_times_s[item]
        for item in fixed_state.selected_candidate_ids
    ):
        return PlacementResult(False, state, errors=("Fixed observation cannot be changed",))
    trial = PlanningState(tuple(selected), starts)
    report = problem.validate(problem.to_schedule(trial, method="edit_trial"))
    if not report.valid:
        return PlacementResult(False, state, errors=tuple(report.errors))
    return PlacementResult(True, remember(problem, trial), validation=report)
