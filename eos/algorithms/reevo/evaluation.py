"""Apply ReEvo objectives and stopping rules to shared candidate evaluation."""

import time

from eos.evaluation.evaluator import evaluate_instance
from eos.evaluation.execution import compile_complete_program, execute_complete_program


def evaluate_reevo(
    source, problems, workflow_name, *, seed, time_limit_s,
    remaining_time, check_time, split="train",
):
    """Measure raw feasible profit without owning search counters or state."""
    check_time()
    rows = []
    error = ""
    try:
        program = compile_complete_program(source)
    except (ValueError, SyntaxError) as exc:
        program = None
        error = str(exc)
    for index, problem in (
        enumerate(problems) if program is not None else ()
    ):
        started = time.perf_counter()
        remaining = remaining_time()
        if remaining <= 0:
            error = "Design time budget expired during evaluation"
            break
        row = evaluate_instance(
            problem, program, seed=seed + index, index=index,
            split=split, objective="raw", schedule_format="none",
            execute=lambda problem, program, seed: execute_complete_program(
                problem, program, seed,
                min(time_limit_s, remaining),
                method=workflow_name),
        )
        row["runtime_s"] = time.perf_counter() - started
        rows.append(row)
    count = len(problems)
    legality = sum(row["valid"] for row in rows) / count
    mean_reward = sum(row["reward"] for row in rows) / count
    valid = not error and len(rows) == count and legality == 1.0
    if not valid and not error:
        error = "; ".join(row["error"] for row in rows if not row["valid"])
    result = {
        "mean_reward": mean_reward,
        "legality_rate": legality,
        "valid": valid,
        "per_instance": rows,
        "error": error,
    }
    return result
