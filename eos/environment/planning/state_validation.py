"""Evidence for unchanged, valid internal states used by append-only checks."""

from copy import deepcopy
from ...base.models import Satellite


def _snapshot(value):
    if type(value) in (str, int, float, bool, type(None)):
        return value
    if type(value) is dict:
        return {key: _snapshot(item) for key, item in value.items()}
    if type(value) is list:
        return [_snapshot(item) for item in value]
    if type(value) is tuple:
        return tuple(_snapshot(item) for item in value)
    return deepcopy(value)


def instance_key(instance):
    satellites = tuple((row, _snapshot(row.supported_modes), _snapshot(row.supported_bands))
                       if type(row) is Satellite else deepcopy(row) for row in instance.satellites)
    return (tuple(instance.candidates), tuple(instance.tasks), satellites,
            instance.preparation_s, _snapshot(instance.environment_config),
            _snapshot(instance.forbidden_windows))


def state_key(state):
    return (type(state.selected_candidate_ids),
            tuple((type(item), item) for item in state.selected_candidate_ids),
            type(state.start_times_s),
            tuple((type(key), key, type(value), value) for key, value in state.start_times_s.items()))


def remember(problem, state):
    # Private evidence never replaces the public independent final validator.
    # Small schedules cost less to validate than to snapshot for reuse.
    if len(state.selected_candidate_ids) < 16:
        return state
    from .problem import PlanningProblem, _DEFAULT_VALIDATE
    if type(problem) is not PlanningProblem or getattr(problem.validate, '__func__', None) is not _DEFAULT_VALIDATE:
        return state
    try:
        receipt = (problem, instance_key(problem.snapshot), state_key(state))
    except Exception:
        # Unsupported custom metadata must not prevent authoritative validation.
        return state
    object.__setattr__(state, '_planning_validation', receipt)
    return state


def unchanged(problem, state):
    receipt = getattr(state, '_planning_validation', None)
    if not isinstance(receipt, tuple) or len(receipt) != 3 or receipt[0] is not problem:
        return False
    try:
        return receipt[1] == instance_key(problem.snapshot) and receipt[2] == state_key(state)
    except Exception:
        return False
