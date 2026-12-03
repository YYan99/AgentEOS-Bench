"""Execute and validate solvers, calculate metrics, and aggregate evaluation records."""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, Optional

from eos.base.models import Instance, Metrics, PlanningProblemPort, Schedule, ValidationResult
from eos.environment.planning.problem import PlanningProblem
from .validation import retained_validation


EvaluationRecord = dict[str, Any]
EvaluationResult = tuple[float, float, list[EvaluationRecord], str]


def source_fingerprints() -> dict[str, str]:
    """Return evaluation source hashes for workflow checkpoint identities."""
    root = Path(__file__).parents[1]
    paths = [Path(__file__), root / "evaluation/execution.py", root / "evaluation/validation.py",
             root / "evaluation/instance_transport.py", root / "base/models.py",
             root / "base/versioned_list.py",
             *sorted((root / "algorithms").glob("*/evaluation.py"))]
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def validate_schedule(
    problem: PlanningProblemPort, schedule: Schedule,
) -> ValidationResult:
    """Validate a submitted schedule before any evaluation reward is accepted.

    Args:
        problem: Environment exposing the authoritative constraint validator.
        schedule: Candidate schedule returned by a solver.

    Returns:
        The environment report, marking nonfinite validated profit as invalid.
    """
    # A custom problem validator may enforce additional constraints.
    standard_validator = getattr(problem.validate, '__func__', None) is PlanningProblem.validate
    report = retained_validation(problem.snapshot, schedule) if standard_validator else None
    if report is None:
        report = problem.validate(schedule)
    if report.valid and not math.isfinite(float(report.selected_profit)):
        return replace(report, valid=False, selected_profit=0.0,
                       errors=[*report.errors, "Profit is not a finite value"])
    return report


def evaluate_instance(
    problem: PlanningProblemPort,
    program: Any,
    *,
    execute: Callable[[Any, Any, int], Schedule],
    seed: int,
    index: int,
    split: str,
    objective: str = "normalized",
    schedule_format: str = "compact",
) -> EvaluationRecord:
    """Execute a candidate, validate its schedule, then calculate its reward.

    Args:
        problem: Problem supplying the independent schedule validator.
        program: Compiled candidate passed unchanged to the executor.
        execute: Algorithm-owned execution adapter with its runtime limit.
        seed: Exact execution seed, already adjusted by the caller.
        index: Instance index used for the fallback identifier.
        split: Dataset role recorded with the evaluation.
        objective: Either normalized profit or raw profit ("raw").
        schedule_format: "compact", "full", or "none" schedule evidence.

    Returns:
        A record containing validated rewards, schedule evidence, and errors.
        Execution failures and invalid schedules receive zero reward.
    """
    if objective not in {"normalized", "raw"}:
        raise ValueError("Unknown evaluation objective: %s" % objective)
    if schedule_format not in {"compact", "full", "none"}:
        raise ValueError("Unknown schedule format: %s" % schedule_format)
    started = time.perf_counter()
    raw_reward = reward = 0.0
    backend = ""
    selected_count = 0
    schedule_record = None
    try:
        schedule = execute(problem, program, seed)
        validation = validate_schedule(problem, schedule)
        valid = bool(validation.valid)
        error = "" if valid else "; ".join(validation.errors)
        backend = schedule.backend
        selected_count = len(schedule.selected_candidate_ids)
        if schedule_format != "none":
            by_id = problem.snapshot.candidate_by_id()
            schedule_record = {
                "method": schedule.method,
                "selected_candidate_ids": list(schedule.selected_candidate_ids),
                "start_times_s": dict(schedule.start_times_s),
                "observations": [
                    {
                        "candidate_id": cid,
                        "task_id": by_id[cid].task_id if cid in by_id else None,
                        "satellite_id": by_id[cid].satellite_id if cid in by_id else None,
                        "start_s": schedule.start_times_s.get(cid),
                        "end_s": (
                            schedule.start_times_s[cid] + by_id[cid].duration_s
                            if cid in by_id and cid in schedule.start_times_s else None
                        ),
                    }
                    for cid in schedule.selected_candidate_ids
                ],
            }
            if schedule_format == "full":
                schedule_record = {**asdict(schedule),
                                   "observations": schedule_record["observations"]}
        if valid:
            raw_reward = float(validation.selected_profit)
            reward = (normalized_profit(problem.snapshot, raw_reward)
                      if objective == "normalized" else raw_reward)
            if not math.isfinite(raw_reward) or not math.isfinite(reward):
                valid = False
                raw_reward = reward = 0.0
                error = "Profit is not a finite value"
    except Exception as exc:
        valid = False
        raw_reward = reward = 0.0
        error = "%s: %s" % (type(exc).__name__, exc)
    return {
        "instance_id": str(
            getattr(problem.snapshot, "instance_id", "training-%d" % index)
        ),
        "split": split,
        "valid": valid,
        "reward": reward,
        "raw_reward": raw_reward,
        "runtime_s": time.perf_counter() - started,
        "backend": backend,
        "selected_count": selected_count,
        "schedule": schedule_record,
        "error": error,
    }


def aggregate_records(rows: list[EvaluationRecord]) -> EvaluationResult:
    """Aggregate completed records in their supplied instance order.

    Args:
        rows: Validated instance records, including zero rewards for failures.

    Returns:
        Mean reward, legality rate, original records, and no
        compilation error. Per-instance errors remain in their records.
    """
    count = max(1, len(rows))
    return (
        sum(row["reward"] for row in rows) / count,
        sum(bool(row["valid"]) for row in rows) / count,
        rows,
        "",
    )


def evaluate_program(
    source: str,
    problems: Sequence[PlanningProblemPort],
    *,
    compile_program: Callable[[str], Any],
    evaluate_one: Callable[[Any, Any, int], EvaluationRecord],
    workflow: str,
    split: str,
    record_event: Callable[[dict], None] | None = None,
) -> EvaluationResult:
    """Compile once and evaluate instances in order through supplied adapters.

    Args:
        source: Candidate program source.
        problems: Explicitly selected training or validation problems.
        compile_program: Algorithm-owned compiler or source validator.
        evaluate_one: Instance evaluator preserving the caller's budget policy.
        workflow: Workflow identifier for execution events.
        split: Dataset role for execution events.
        record_event: Optional callback for the existing event recorder.

    Returns:
        Aggregate rewards and instance records, or a compilation error.

    Raises:
        Exception: Budget or recorder failures propagate to the coordinator.
    """
    try:
        program = compile_program(source)
    except Exception as exc:
        return 0.0, 0.0, [], "Generated program invalid: %s" % exc
    rows = []
    for index, problem in enumerate(problems):
        row = evaluate_one(problem, program, index)
        rows.append(row)
        if record_event is not None:
            record_event({
                "type": "instance_execution",
                "workflow": workflow,
                "split": split,
                "instance_id": row["instance_id"],
                "valid": row["valid"],
                "runtime_s": row["runtime_s"],
            })
    return aggregate_records(rows)


def normalized_profit(instance: Instance, profit: float) -> float:
    """Ratio relative to the total profit of all tasks with continuous observation windows."""
    tasks_with_candidates = {candidate.task_id for candidate in instance.candidates}
    denominator = sum(
        task.profit * int(task.revisit_count)
        for task in instance.tasks
        if task.task_id in tasks_with_candidates
    )
    return float(profit / denominator) if denominator > 0.0 else 0.0


def metrics_from_validation(
    instance: Instance,
    schedule: Schedule,
    validation: ValidationResult,
    runtime_s: float,
    milp_profit: Optional[float] = None,
) -> Metrics:
    """Compute metrics from an independently validated schedule."""
    profit = validation.selected_profit if validation.valid else 0.0
    relative = profit / milp_profit if milp_profit and milp_profit > 0.0 else 0.0
    requested_visits = sum(int(task.revisit_count) for task in instance.tasks)
    completed_visits = sum(validation.visits_by_task.values()) if validation.valid else 0
    return Metrics(
        instance_id=instance.instance_id,
        method=schedule.method,
        valid=validation.valid,
        total_profit=float(profit),
        normalized_profit=normalized_profit(instance, profit),
        runtime_s=float(runtime_s),
        selected_count=len(schedule.selected_candidate_ids),
        requested_visits=requested_visits,
        revisit_completion_rate=(
            float(completed_visits / requested_visits)
            if requested_visits > 0
            else 0.0
        ),
        relative_to_milp=float(relative),
        status=schedule.status,
        backend=schedule.backend,
        error_count=len(validation.errors),
    )


def metrics_for_schedule(
    instance: Instance,
    schedule: Schedule,
    runtime_s: float,
    milp_profit: Optional[float] = None,
) -> Metrics:
    """Validate a schedule and aggregate its metrics."""
    return metrics_from_validation(
        instance, schedule, validate_schedule(PlanningProblem(instance), schedule),
        runtime_s, milp_profit,
    )


def metrics_to_dict(metrics: Metrics) -> Dict[str, object]:
    return {
        "instance_id": metrics.instance_id,
        "method": metrics.method,
        "valid": metrics.valid,
        "total_profit": metrics.total_profit,
        "normalized_profit": metrics.normalized_profit,
        "runtime_s": metrics.runtime_s,
        "selected_count": metrics.selected_count,
        "requested_visits": metrics.requested_visits,
        "revisit_completion_rate": metrics.revisit_completion_rate,
        "relative_to_milp": metrics.relative_to_milp,
        "status": metrics.status,
        "backend": metrics.backend,
        "error_count": metrics.error_count,
    }
