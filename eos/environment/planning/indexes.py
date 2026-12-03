"""Problem-local lookup tables and lazily computed static candidate features."""

from collections import Counter, defaultdict
from copy import deepcopy

from ...base.versioned_list import VersionedList
from ...base.models import Candidate

from .features import build_candidate_features


class PlanningIndexes:
    """Refresh when mutable instance collections change; never cache validation."""

    def __init__(self):
        self._rows = None
        self._horizon = None
        self._features = {}
        self._transition_key = None
        self._transitions = {}

    def refresh(self, instance):
        collections = (instance.candidates, instance.tasks, instance.satellites)
        if all(type(rows) is VersionedList for rows in collections):
            rows = tuple((id(items), items.revision) for items in collections)
        else:
            # Custom instance implementations may still expose ordinary lists.
            rows = tuple(tuple(items) for items in collections)
        if rows != self._rows:
            self._candidates = instance.candidate_by_id()
            self._tasks = instance.task_by_id()
            self._satellites = instance.satellite_by_id()
            task_candidates = defaultdict(Counter)
            for candidate in instance.candidates:
                task_candidates[candidate.task_id][candidate.candidate_id] += 1
            self._task_candidates = task_candidates
            self._features.clear()
            self._transitions.clear()
            # Retain replaced collections to prevent object-ID reuse.
            self._collections = collections
            # Publish the key only after every table is ready for concurrent readers.
            self._rows = rows
        if instance.horizon_s != self._horizon:
            self._horizon = instance.horizon_s
            self._features.clear()
        return self

    def candidate_by_id(self):
        return self._candidates

    def task_by_id(self):
        return self._tasks

    def satellite_by_id(self):
        return self._satellites

    def transition_reader(self, instance):
        """Cache directed attitude pairs, bounded to 8192 entries per problem."""
        from .rules import _transition_time
        config = instance.environment_config or {}
        key = (instance.preparation_s, config.get('transition_model'),
               config.get('transition_rate_deg_s'))
        if key != self._transition_key:
            self._transition_key = deepcopy(key)
            self._transitions.clear()
        if config.get('transition_model') == 'fixed_transition_10s':
            return lambda first, second: 10.0 if first.satellite_id == second.satellite_id else 0.0
        if config.get('transition_model') != 'three_axis_piecewise_static' and not config.get('transition_rate_deg_s'):
            return lambda first, second: float(instance.preparation_s) if first.satellite_id == second.satellite_id else 0.0
        def read(first, second):
            if type(first) is not Candidate or type(second) is not Candidate:
                return _transition_time(instance, first, second)
            pair = (id(first), id(second))
            try:
                return self._transitions[pair][2]
            except KeyError:
                value = _transition_time(instance, first, second)
                if len(self._transitions) >= 8192:
                    self._transitions.clear()
                # Retain frozen records so object IDs cannot be recycled.
                self._transitions[pair] = (first, second, value)
                return value
        return read

    def candidate_features(self, instance, candidate, selected):
        """Copy static values and retain duplicate-record visit-count semantics."""
        static = self._features.get(candidate)
        if static is None:
            static = build_candidate_features(instance, candidate)
            self._features[candidate] = static
        values = static.copy()
        multiplicities = self._task_candidates[candidate.task_id]
        visits = sum(multiplicities.get(item, 0) for item in set(map(int, selected or ())))
        values['scheduled_visit_count'] = float(visits)
        values['remaining_visit_count'] = float(max(0, values['revisit_count'] - visits))
        return values
