"""Planning problem adaptation layer for algorithms.

The physical generator is only responsible for generating the Instance; algorithms access the instance, perform
candidate insertion, and legality checks through the interfaces provided in this file. No specific algorithms are included here.
"""

from __future__ import annotations

import time
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

from ...base.models import Instance, Schedule, ValidationResult, PlanningState, PlacementResult
from .indexes import PlanningIndexes
from .state_validation import remember, unchanged
from .rules import find_earliest_feasible_start, parse_candidate_id, parse_start_time, task_visit_limit, validate_schedule


class PlanningProblem:
    """Wrap the frozen instance into a problem interface usable by algorithms, isolated from the physical implementation."""

    def __init__(self, instance: Instance):
        self._instance = instance
        self._deadline = None
        self._indexes = PlanningIndexes()

    def set_deadline(self, deadline: float) -> None:
        self._deadline = float(deadline)

    def remaining_time_s(self) -> float:
        return float("inf") if self._deadline is None else max(0.0, self._deadline - time.perf_counter())

    def start_options(self, state: PlanningState, candidate_id: int,
                      preferred_start_s: Optional[float] = None) -> Sequence[float]:
        from .moves import start_options
        return start_options(self, state, candidate_id, preferred_start_s)

    def placement_options(self, state: PlanningState, candidate_id: int,
                          preferred_start_s: Optional[float] = None) -> Sequence[PlacementResult]:
        """Return validated trial states in the same order as start_options."""
        from .moves import placement_options
        return placement_options(self, state, candidate_id, preferred_start_s)

    def edit(self, state: PlanningState, remove_ids: Iterable[int] = (),
             additions: Sequence[Tuple[int, float]] = (),
             fixed_state: Optional[PlanningState] = None) -> PlacementResult:
        from .moves import edit_schedule
        return edit_schedule(self, state, remove_ids, additions, fixed_state)

    def first_placement(self, state: PlanningState, candidate_id: int,
                        preferred_start_s: Optional[float] = None) -> Optional[PlacementResult]:
        """Return the first validated option without evaluating later options."""
        from .moves import first_placement
        return first_placement(self, state, candidate_id, preferred_start_s)

    def profit(self, state: PlanningState) -> float:
        report = self.validate(self.to_schedule(state, method="profit_query"))
        if not report.valid:
            raise ValueError("Invalid schedule: %s" % "; ".join(report.errors))
        return float(report.selected_profit)

    @property
    def snapshot(self) -> Instance:
        """Return the frozen instance; algorithms should not modify the data within it."""
        return self._instance

    def candidates(self) -> Sequence:
        return tuple(self._instance.candidates)

    def initial_state(self) -> PlanningState:
        return PlanningState()

    def task_visit_counts(
        self, selected_candidate_ids: Sequence[int]
    ) -> Dict[str, int]:
        """Count the number of observations already scheduled for each task in the current state."""
        by_id = self._indexes.refresh(self._instance).candidate_by_id()
        counts: Dict[str, int] = {}
        for raw_id in selected_candidate_ids:
            candidate = by_id.get(int(raw_id))
            if candidate is not None:
                counts[candidate.task_id] = counts.get(candidate.task_id, 0) + 1
        return counts

    def remaining_visits(self, state: PlanningState, task_id: str) -> int:
        """Return the number of observations still allowed to be scheduled for a task."""
        task = self._indexes.refresh(self._instance).task_by_id().get(str(task_id))
        if task is None:
            return 0
        used = self.task_visit_counts(state.selected_candidate_ids).get(str(task_id), 0)
        return max(0, task_visit_limit(self._instance, task) - used)

    def feasible_candidates(self, state: PlanningState) -> Sequence[int]:
        """Return candidates that have at least one feasible continuous start time in the current state."""
        return tuple(
            candidate.candidate_id
            for candidate in self._instance.candidates
            if self.earliest_feasible_start(
                state.selected_candidate_ids,
                state.start_times_s,
                candidate.candidate_id,
            )
            is not None
        )

    def candidate_features(
        self, state: PlanningState, candidate_id: int
    ) -> Dict[str, float]:
        """Provide a read-only feature for a candidate in the current state for the algorithm."""
        indexes = self._indexes.refresh(self._instance)
        candidate = indexes.candidate_by_id().get(int(candidate_id))
        if candidate is None:
            raise KeyError("Unknown candidate_id=%s" % candidate_id)
        return indexes.candidate_features(self._instance, candidate, state.selected_candidate_ids)

    def earliest_feasible_start(
        self,
        selected_candidate_ids: Sequence[int],
        start_times_s: Mapping[int, float],
        candidate_id: int,
    ) -> Optional[float]:
        return find_earliest_feasible_start(
            self._instance,
            selected_candidate_ids,
            dict(start_times_s),
            candidate_id,
            indexes=self._indexes,
        )

    def feasible_start_range(
        self,
        state: PlanningState,
        candidate_id: int,
    ) -> Optional[Tuple[float, float]]:
        """返回包含最早合法起点的首个连续片段，不跨越占用或禁用区间。"""
        from .rules import feasible_start_segments
        earliest = self.earliest_feasible_start(
            state.selected_candidate_ids,
            state.start_times_s,
            candidate_id,
        )
        if earliest is None:
            return None
        for lower, upper in feasible_start_segments(self._instance,
                state.selected_candidate_ids, state.start_times_s, candidate_id,
                indexes=self._indexes):
            if lower - 1e-6 <= earliest <= upper + 1e-6:
                return float(earliest), float(upper)
        return None

    def place(
        self,
        state: PlanningState,
        candidate_id: int,
        start_s: Optional[float] = None,
    ) -> PlacementResult:
        """Attempt to add a candidate to the state; does not modify the original state, suitable for shared use by greedy and RL."""
        try:
            candidate_id = parse_candidate_id(candidate_id)
            selected = [parse_candidate_id(value) for value in state.selected_candidate_ids]
            starts = {}
            for key, value in state.start_times_s.items():
                key = parse_candidate_id(key)
                if key in starts:
                    raise ValueError("状态包含重复编号或无效开始时间")
                starts[key] = parse_start_time(value)
            if start_s is None:
                start_s = self.earliest_feasible_start(selected, starts, candidate_id)
            else:
                start_s = parse_start_time(start_s)
        except (TypeError, ValueError, OverflowError, AttributeError):
            return PlacementResult(False, state, errors=("候选编号、开始时间或排程状态格式无效",))

        if start_s is None:
            return PlacementResult(False, state, errors=("Candidate is currently not insertable",))

        selected.append(candidate_id)
        starts[candidate_id] = float(start_s)
        schedule = Schedule(
            selected_candidate_ids=selected,
            method="environment_transition",
            start_times_s=starts,
        )
        use_prefix = (type(self) is PlanningProblem
                      and getattr(self.validate, '__func__', None) is _DEFAULT_VALIDATE
                      and candidate_id not in state.selected_candidate_ids
                      and unchanged(self, state))
        validation = (validate_schedule(self._instance, schedule, indexes=self._indexes,
                          _validated_prefix=len(state.selected_candidate_ids))
                      if use_prefix else self.validate(schedule))
        if not validation.valid:
            return PlacementResult(
                False, state, start_s=float(start_s), errors=tuple(validation.errors)
            )
        return PlacementResult(
            True,
            remember(self, PlanningState(tuple(selected), dict(starts))),
            start_s=float(start_s),
            validation=validation,
        )

    def to_schedule(
        self,
        state: PlanningState,
        method: str,
        seed: int = 0,
        status: str = "ok",
        backend: str = "",
    ) -> Schedule:
        return Schedule(
            selected_candidate_ids=list(state.selected_candidate_ids),
            method=method,
            seed=seed,
            status=status,
            backend=backend,
            start_times_s=dict(state.start_times_s),
        )

    def validate(self, schedule: Schedule) -> ValidationResult:
        return validate_schedule(self._instance, schedule, indexes=self._indexes)


_DEFAULT_VALIDATE = PlanningProblem.validate


def ensure_problem(value: Union[Instance, PlanningProblem]) -> PlanningProblem:
    """Compatible with old calls: allows algorithms to receive Instance, but passing PlanningProblem is recommended."""
    if isinstance(value, PlanningProblem):
        return value
    if isinstance(value, Instance):
        return PlanningProblem(value)
    raise TypeError("Instance or PlanningProblem required")
