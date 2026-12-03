"""基于连续时间可行插入的贪心求解器。"""

from __future__ import annotations
from typing import Dict, List, Tuple
from eos.base.models import Candidate, Instance, Schedule
from eos.environment.planning.problem import ensure_problem


def solve_greedy(instance: Instance, rule: str = "profit", seed: int = 0) -> Schedule:
    """Sort by task priority, and find the earliest feasible start time in continuous windows."""
    problem = ensure_problem(instance)
    instance = problem.snapshot
    task_by_id = instance.task_by_id()

    def key(candidate: Candidate) -> Tuple[float, float, float, int]:
        task = task_by_id[candidate.task_id]
        if rule == "profit":
            primary = task.profit
        elif rule == "profit_per_second":
            primary = task.profit / max(candidate.duration_s, 1e-12)
        else:
            raise ValueError("Unknown greedy rule: %s" % rule)
        # Fixed tie-breaking order; start times are calculated by the continuous inserter, not pre-fixed.
        return (-primary, candidate.window_start_s, candidate.window_end_s, candidate.candidate_id)

    selected: List[int] = []
    start_times_s: Dict[int, float] = {}
    for candidate in sorted(instance.candidates, key=key):
        start_s = problem.earliest_feasible_start(
            selected, start_times_s, candidate.candidate_id
        )
        if start_s is not None:
            selected.append(candidate.candidate_id)
            start_times_s[candidate.candidate_id] = start_s
    return Schedule(
        selected_candidate_ids=selected,
        method="greedy_%s" % rule,
        seed=seed,
        status="ok",
        backend="python_continuous",
        start_times_s=start_times_s,
    )

