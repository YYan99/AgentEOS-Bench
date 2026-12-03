"""Incremental append-only GA decoding; final schedules are fully validated."""
import math
from eos.base.models import PlanningState, PlacementResult
from eos.environment.planning.problem import PlanningProblem, _DEFAULT_VALIDATE
from eos.environment.planning.rules import (
    feasible_start_segments, _resource_errors, _contains_forbidden, TIME_TOLERANCE_S,
)
from eos.algorithms._search_insertion import first_insertion


def insert_decoded_candidate(problem, state, candidate_id, preferred_start_s=None):
    """Check the appended observation without re-parsing the validated prefix.

    Used only by the decoder, which starts with an empty or validated fixed state.
    Never use this helper to validate externally supplied schedules.
    """
    if (type(problem) is not PlanningProblem or
            getattr(problem.validate, '__func__', None) is not _DEFAULT_VALIDATE):
        return first_insertion(problem, state, candidate_id, preferred_start_s)
    segments = feasible_start_segments(problem.snapshot, state.selected_candidate_ids,
        state.start_times_s, candidate_id, indexes=problem._indexes)
    if not segments:
        return None
    lookup = problem._indexes.refresh(problem.snapshot)
    candidate = lookup.candidate_by_id()[candidate_id]
    task = lookup.task_by_id()[candidate.task_id]
    if not math.isfinite(task.duration_s) or task.duration_s <= TIME_TOLERANCE_S:
        return None
    extra = (() if preferred_start_s is None else (preferred_start_s,)) + tuple(
        x for x in (task.optimal_window_start_s, task.optimal_window_end_s) if x is not None)
    points = {min(hi, max(lo, x)) for lo, hi in segments
              for x in (lo, hi, (lo + hi) / 2) + extra}
    ordered = sorted(points, key=(None if preferred_start_s is None else
                                  lambda x: (abs(x - preferred_start_s), x)))
    selected = tuple(state.selected_candidate_ids) + (candidate_id,)
    config = problem.snapshot.environment_config
    for start in ordered:
        if problem.remaining_time_s() <= 0:
            break
        if not math.isfinite(start):
            continue
        if config.get('enable_forbidden_windows', False) and _contains_forbidden(
                problem.snapshot.forbidden_windows.get(candidate.satellite_id, ()),
                start, start + task.duration_s):
            continue
        starts = dict(state.start_times_s)
        starts[candidate_id] = start
        if _resource_errors(problem.snapshot, selected, starts, indexes=problem._indexes):
            continue
        return PlacementResult(True, PlanningState(selected, starts), start_s=start)
    return None
