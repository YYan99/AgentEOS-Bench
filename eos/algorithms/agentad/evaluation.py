"""Adapt AgentAD reports to the shared complete-program evaluator."""

import hashlib
import statistics
from typing import Any, Dict, List

from eos.evaluation.evaluator import evaluate_instance
from eos.evaluation.execution import compile_complete_program, execute_complete_program


def evaluate_agentad(
    problems,
    source: str,
    *,
    seed: int,
    timeout_s: float,
    check_time,
    record_evaluation,
    allowed_imports=("math",),
):
    """Evaluate AgentAD programs with unchanged seed and per-instance budgets."""
    program = compile_complete_program(source, allowed_imports=allowed_imports)
    rows: List[Dict[str, Any]] = []

    def execute(problem, program, seed):
        return execute_complete_program(problem, program, seed, timeout_s)

    for problem in problems:
        check_time()
        record = evaluate_instance(
            problem, program, execute=execute, seed=seed, index=len(rows),
            split="train", objective="normalized",
        )
        valid = record["valid"]
        errors = [record["error"]] if record["error"] else []
        profit, normalized = record["raw_reward"], record["reward"]
        completed_ids = {
            item["task_id"] for item in record["schedule"]["observations"]
        } if valid else set()
        completed_tasks = [item for item in problem.snapshot.tasks if item.task_id in completed_ids]
        rows.append({
            "instance_id": problem.snapshot.instance_id,
            "valid": valid,
            "profit": float(profit),
            "normalized_profit": float(normalized),
            "completed_tasks": len(completed_ids),
            "completion_rate": len(completed_ids) / max(1, len(problem.snapshot.tasks)),
            "priority_sum": sum(item.priority for item in completed_tasks) if all(item.priority is not None for item in completed_tasks) else None,
            "runtime_s": float(record["runtime_s"]),
            "errors": errors[:10],
        })
        record_evaluation({
            "candidate": "agentad_complete_algorithm",
            "instance_id": problem.snapshot.instance_id,
            "valid": valid,
            "normalized_profit": rows[-1]["normalized_profit"],
            "runtime_s": rows[-1]["runtime_s"],
            "errors": rows[-1]["errors"],
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            "profit": rows[-1]["profit"],
            "priority_sum": rows[-1]["priority_sum"],
            "completed_tasks": rows[-1]["completed_tasks"],
            "completion_rate": rows[-1]["completion_rate"],
        })
    valid_rate = sum(1 for row in rows if row["valid"]) / float(max(1, len(rows)))
    fitness = statistics.mean(row["normalized_profit"] for row in rows) if rows else 0.0
    return {"fitness": float(fitness), "valid_rate": valid_rate, "instances": rows}

