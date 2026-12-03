"""Fast append checks for solver-owned, already valid partial schedules."""
import math
from eos.base.models import PlanningState, PlacementResult
from eos.environment.planning.problem import PlanningProblem, _DEFAULT_VALIDATE
from eos.environment.planning.rules import feasible_start_segments, validate_schedule


def first_insertion(problem, state, candidate_id, preferred_start_s=None):
    """Preserve placement ordering without copying validation receipts per trial.

    Callers must start with a validated state and only retain accepted edits.
    Final candidate schedules still receive independent complete validation.
    """
    if (type(problem) is not PlanningProblem or
            getattr(problem.validate, '__func__', None) is not _DEFAULT_VALIDATE):
        return problem.first_placement(state, candidate_id, preferred_start_s)
    segments = feasible_start_segments(problem.snapshot, state.selected_candidate_ids,
        state.start_times_s, candidate_id, indexes=problem._indexes)
    if not segments:
        return None
    candidate = problem.snapshot.candidate_by_id()[candidate_id]
    task = problem.snapshot.task_by_id()[candidate.task_id]
    extra = (() if preferred_start_s is None else (preferred_start_s,)) + tuple(
        x for x in (task.optimal_window_start_s, task.optimal_window_end_s) if x is not None)
    points = {min(hi, max(lo, x)) for lo, hi in segments
              for x in (lo, hi, (lo + hi) / 2) + extra}
    ordered = sorted(points, key=(None if preferred_start_s is None else
                                  lambda x: (abs(x - preferred_start_s), x)))
    for start in ordered:
        if problem.remaining_time_s() <= 0:
            break
        if not math.isfinite(start):
            continue
        starts = dict(state.start_times_s)
        starts[candidate_id] = start
        trial = PlanningState(tuple(state.selected_candidate_ids) + (candidate_id,), starts)
        report = validate_schedule(problem.snapshot, problem.to_schedule(trial, 'search_trial'),
            indexes=problem._indexes, _validated_prefix=len(state.selected_candidate_ids))
        if report.valid:
            return PlacementResult(True, trial, start_s=start, validation=report)
    return None
