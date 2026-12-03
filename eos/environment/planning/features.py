"""Shared feature constructor for Earth observation satellite scheduling.

Features are read-only information provided by the environment to the algorithm. No sorting strategy is implemented here, so manual algorithms,
LLM operators, and subsequent evolutionary algorithms can use the same set of inputs. The current version explicitly does not include storage, energy, and
data volume features.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

from ...base.models import Candidate, Instance


FEATURE_NAMES = (
    "profit",
    "duration_s",
    "profit_per_second",
    "window_start_fraction",
    "window_end_fraction",
    "window_length_s",
    "window_slack_s",
    "window_length_fraction",
    "deadline_slack_s",
    "deadline_slack_fraction",
    "revisit_count",
    "scheduled_visit_count",
    "remaining_visit_count",
    "revisit_opportunity_ratio",
    "task_opportunity_count",
    "task_satellite_count",
    "satellite_candidate_count",
    "satellite_unique_task_count",
    "same_satellite_overlap_count",
    "same_satellite_overlap_fraction",
)


def build_candidate_features(
    instance: Instance,
    candidate: Candidate,
    selected_candidate_ids: Optional[Sequence[int]] = None,
    start_times_s: Optional[Mapping[int, float]] = None,
) -> Dict[str, float]:
    """Construct static and current state features for a candidate.

    When ``selected_candidate_ids`` is empty, returns static features available during the search phase; after passing the current
    state, it will additionally correctly reflect the number of completed observations and remaining revisit counts for that task.
    ``start_times_s`` is retained in the interface to facilitate adding time features related to current sorting in the future.
    """
    del start_times_s  # The current version does not need to read the timetable, but the interface is retained for extension.
    task = instance.task_by_id()[candidate.task_id]
    selected = set(int(item) for item in (selected_candidate_ids or ()))
    task_candidate_count = satellite_candidate_count = other_satellite_count = 0
    scheduled_visit_count = overlap_count = 0
    unique_satellites = set()
    unique_tasks = set()
    # 单次遍历统计候选记录；重复编号仍按原有逐条记录的语义计数。
    for item in instance.candidates:
        if item.task_id == candidate.task_id:
            task_candidate_count += 1
            unique_satellites.add(item.satellite_id)
            if item.candidate_id in selected:
                scheduled_visit_count += 1
        if item.satellite_id == candidate.satellite_id:
            satellite_candidate_count += 1
            unique_tasks.add(item.task_id)
            if item.candidate_id != candidate.candidate_id:
                other_satellite_count += 1
                if (item.window_start_s <= candidate.window_end_s
                        and candidate.window_start_s <= item.window_end_s):
                    overlap_count += 1
    revisit_count = max(1, int(task.revisit_count))
    remaining_visit_count = max(0, revisit_count - scheduled_visit_count)
    window_length_s = max(0.0, candidate.window_end_s - candidate.window_start_s)
    window_slack_s = max(0.0, window_length_s - candidate.duration_s)
    horizon = max(float(instance.horizon_s), 1e-12)
    duration_s = max(float(candidate.duration_s), 1e-12)
    deadline_slack_s = max(0.0, float(task.deadline_s) - candidate.window_end_s)
    return {
        "profit": float(task.profit),
        "duration_s": float(duration_s),
        "profit_per_second": float(task.profit / duration_s),
        "window_start_fraction": float(candidate.window_start_s / horizon),
        "window_end_fraction": float(candidate.window_end_s / horizon),
        "window_length_s": float(window_length_s),
        "window_slack_s": float(window_slack_s),
        "window_length_fraction": float(window_length_s / horizon),
        "deadline_slack_s": float(deadline_slack_s),
        "deadline_slack_fraction": float(deadline_slack_s / horizon),
        "revisit_count": float(revisit_count),
        "scheduled_visit_count": float(scheduled_visit_count),
        "remaining_visit_count": float(remaining_visit_count),
        "revisit_opportunity_ratio": float(task_candidate_count / revisit_count),
        "task_opportunity_count": float(task_candidate_count),
        "task_satellite_count": float(len(unique_satellites)),
        "satellite_candidate_count": float(satellite_candidate_count),
        "satellite_unique_task_count": float(len(unique_tasks)),
        "same_satellite_overlap_count": float(overlap_count),
        "same_satellite_overlap_fraction": float(
            overlap_count / max(1, other_satellite_count)
        ),
    }
