"""Extensible ALNS base solver.

The solver provides standard destroy/repair operator boundaries, and uses continuous-time inserters and independent validators as
the sole source of feasibility. Default operators adopt random removal and profit repair; design workflows can inject model
-generated operators without modifying the environment and evaluator.
"""

from __future__ import annotations

import random
import math
import time
import json
import os
from typing import Dict
from typing import Iterable
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple

from eos.base.models import (
    Schedule,
    instance_config_hash,
    DestroyOperator,
    RepairOperator,
)
from eos.environment.planning.problem import PlanningProblem
from eos.environment.planning.problem import PlanningState
from eos.environment.planning.problem import ensure_problem
from eos.algorithms.greedy.solver import solve_greedy
from eos.algorithms._search_insertion import first_insertion


def _checkpoint_state(state: PlanningState) -> Dict:
    return {
        "selected_candidate_ids": list(state.selected_candidate_ids),
        "start_times_s": {str(key): float(value) for key, value in state.start_times_s.items()},
    }


def _restore_checkpoint_state(payload: Dict) -> PlanningState:
    return PlanningState(
        tuple(int(item) for item in payload["selected_candidate_ids"]),
        {int(key): float(value) for key, value in payload["start_times_s"].items()},
    )


def _tuple_tree(value):
    return tuple(_tuple_tree(item) for item in value) if isinstance(value, list) else value


def _write_checkpoint(path: str, payload: Dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = "%s.%s.tmp" % (path, os.getpid())
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def _state_from_ids(problem: PlanningProblem, candidate_ids: Sequence[int], fixed_state=None) -> PlanningState:
    """Reinsert candidates in the given order to obtain a legal partial state."""
    state = fixed_state or problem.initial_state()
    for candidate_id in candidate_ids:
        if int(candidate_id) in state.selected_candidate_ids:
            continue
        state = _append_if_feasible(problem, state, int(candidate_id))
    return state


def _append_if_feasible(
    problem: PlanningProblem, state: PlanningState, candidate_id: int
) -> PlanningState:
    """Insert a single candidate; final complete validation is handled by ALNS objective evaluation."""
    placement = first_insertion(problem, state, candidate_id)
    if placement is None:
        return state
    return placement.state if placement.accepted else state


def _profit(problem: PlanningProblem, state: PlanningState) -> float:
    schedule = problem.to_schedule(state, method="alns_score")
    validation = problem.validate(schedule)
    return validation.selected_profit if validation.valid else float("-inf")


def _repair_by_profit(
    problem: PlanningProblem,
    state: PlanningState,
    candidate_ids: Iterable[int],
) -> PlanningState:
    current = state
    by_id = problem.snapshot.candidate_by_id()
    task_by_id = problem.snapshot.task_by_id()
    ordered = sorted(
        set(int(item) for item in candidate_ids),
        key=lambda item: (
            -task_by_id[by_id[item].task_id].profit,
            by_id[item].window_end_s,
            item,
        ),
    )
    for candidate_id in ordered:
        if problem.remaining_time_s() <= 0:
            break
        current = _append_if_feasible(problem, current, candidate_id)
    return current


def _repair_dynamic(problem, state: PlanningState, candidate_ids: Iterable[int],
                    mode: int) -> PlanningState:
    """按真实收益、机会稀缺或错失代价逐步插入任务。"""
    current = state
    by_id = problem.snapshot.candidate_by_id()
    pool = set(int(item) for item in candidate_ids)
    tasks = problem.snapshot.task_by_id()
    static_profit = not problem.snapshot.environment_config.get("enable_time_dependent_profit", False)
    while pool and problem.remaining_time_s() > 0:
        baseline = _profit(problem, current)
        choices = {}
        # Bound exact placement work to 16 promising tasks per insertion.
        # Infeasible shortlists are discarded before trying the next batch.
        scan_pool = tuple(pool)
        if static_profit:
            ranked_tasks = sorted({by_id[item].task_id for item in pool},
                                  key=lambda task_id: (-tasks[task_id].profit, task_id))
            shortlist = set(ranked_tasks[:16])
            scan_pool = tuple(sorted(item for item in pool if by_id[item].task_id in shortlist))
        for candidate_id in scan_pool:
            if problem.remaining_time_s() <= 0:
                break
            candidate = by_id[candidate_id]
            if problem.remaining_visits(current, candidate.task_id) <= 0:
                continue
            if not problem.snapshot.environment_config.get("enable_time_dependent_profit", False):
                placement = first_insertion(problem, current, candidate_id)
                placements = () if placement is None else (placement,)
            else:
                placements = problem.placement_options(current, candidate_id)
            for placement in placements:
                start = placement.start_s
                gain = placement.validation.selected_profit - baseline
                cost = max(0.0, start - candidate.window_start_s) + candidate.duration_s
                choices.setdefault(candidate.task_id, []).append((gain, cost, candidate_id, placement.state))
        if not choices:
            pool.difference_update(scan_pool)
            continue
        ranked = []
        for task_id, alternatives in choices.items():
            alternatives.sort(key=lambda item: (-item[0], item[1], item[2]))
            best = alternatives[0]
            distinct = {}
            for item in alternatives:
                distinct.setdefault(item[2], item)
            if mode == 0:
                priority = (best[0], -best[1])
            elif mode == 1:
                priority = (-len(distinct), best[0])
            else:
                costs = sorted(item[1] - item[0] for item in distinct.values())
                regret = (costs[1] - costs[0]) if len(costs) > 1 else float("inf")
                priority = (regret, best[0])
            ranked.append((priority, task_id, best))
        _, _, selected = max(ranked, key=lambda item: (item[0], item[1]))
        current = selected[3]
        pool.remove(selected[2])
    return current


def _local_improve(problem, state: PlanningState, rng: random.Random,
                   fixed_state: Optional[PlanningState], attempts: int = 2) -> PlanningState:
    by_id = problem.snapshot.candidate_by_id()
    fixed = set(fixed_state.selected_candidate_ids) if fixed_state else set()
    current = state
    for _ in range(attempts):
        if problem.remaining_time_s() <= 0:
            break
        movable = [item for item in current.selected_candidate_ids if item not in fixed]
        if not movable:
            break
        old = rng.choice(movable)
        removed = problem.edit(current, remove_ids=(old,), fixed_state=fixed_state)
        if not removed.accepted:
            continue
        alternatives = [item.candidate_id for item in problem.snapshot.candidates
                        if item.task_id == by_id[old].task_id]
        rng.shuffle(alternatives)
        improved = current
        improved_profit = _profit(problem, current)
        for item in alternatives[:12]:
            if problem.remaining_time_s() <= 0:
                break
            for trial in problem.placement_options(removed.state, item)[:4]:
                if problem.remaining_time_s() <= 0:
                    break
                if fixed_state is not None and any(
                    candidate_id not in trial.state.selected_candidate_ids
                    or trial.state.start_times_s.get(candidate_id) != fixed_state.start_times_s[candidate_id]
                    for candidate_id in fixed_state.selected_candidate_ids
                ):
                    continue
                if trial.accepted:
                    pending = (candidate.candidate_id for candidate in problem.snapshot.candidates
                               if candidate.candidate_id not in trial.state.selected_candidate_ids)
                    repaired = _repair_dynamic(problem, trial.state, pending, 0)
                    value = _profit(problem, repaired)
                    if value > improved_profit + 1e-9:
                        improved, improved_profit = repaired, value
        current = improved
    return current


def _destroy_random(
    state: PlanningState, destroy_fraction: float, rng: random.Random
) -> Tuple[int, ...]:
    selected = list(state.selected_candidate_ids)
    if not selected:
        return ()
    remove_count = max(1, int(round(len(selected) * float(destroy_fraction))))
    remove_count = min(remove_count, len(selected))
    return tuple(rng.sample(selected, remove_count))


def _call_destroy_operator(
    operator: DestroyOperator, problem: PlanningProblem, state: PlanningState, seed: int
) -> Sequence[int]:
    method = getattr(operator, "destroy", None)
    if callable(method):
        return method(problem, state, seed=seed)
    if callable(operator):
        return operator(problem, state, seed=seed)
    raise TypeError("destroy_operator must implement destroy(problem, state, seed)")


def _call_repair_operator(
    operator: RepairOperator,
    problem: PlanningProblem,
    state: PlanningState,
    candidate_ids: Sequence[int],
    seed: int,
) -> PlanningState:
    method = getattr(operator, "repair", None)
    if callable(method):
        return method(problem, state, candidate_ids, seed=seed)
    if callable(operator):
        return operator(problem, state, candidate_ids, seed=seed)
    raise TypeError("repair_operator must implement repair(problem, state, candidate_ids, seed)")


def solve_alns(
    instance,
    iterations: int = 100,
    destroy_fraction: float = 0.2,
    time_limit_s: float = 60.0,
    seed: int = 0,
    destroy_operator: Optional[DestroyOperator] = None,
    repair_operator: Optional[RepairOperator] = None,
    fixed_state: Optional[PlanningState] = None,
    initial_state: Optional[PlanningState] = None,
    adaptive: bool = True,
    trace: Optional[List[Dict]] = None,
    checkpoint_path: Optional[str] = None,
) -> Schedule:
    """Run ALNS; optional operators implement destroy/repair protocol and receive deterministic seed."""
    if not math.isfinite(float(time_limit_s)) or (time_limit_s < 0 and time_limit_s != -1):
        raise ValueError("ALNS 运行时限必须为有限的非负数，或用 -1 表示无限制")
    problem = PlanningProblem(ensure_problem(instance).snapshot)
    rng = random.Random(seed)
    run_started = time.perf_counter()
    if time_limit_s != -1:
        problem.set_deadline(run_started + float(time_limit_s))
    if checkpoint_path is not None and (
        fixed_state is not None or initial_state is not None
        or destroy_operator is not None or repair_operator is not None or not adaptive
    ):
        raise ValueError("检查点仅支持默认自适应 ALNS 搜索")
    checkpoint_spec = {
        "instance_hash": instance_config_hash(problem.snapshot),
        "seed": int(seed),
        "iterations": max(0, int(iterations)),
        "destroy_fraction": float(destroy_fraction),
    } if checkpoint_path is not None else None
    resume_payload = None
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as handle:
            resume_payload = json.load(handle)
        if resume_payload.get("spec") != checkpoint_spec:
            raise ValueError("ALNS 检查点与当前实例或搜索参数不匹配")
    if fixed_state is not None:
        if not problem.validate(problem.to_schedule(fixed_state, method="fixed_history")).valid:
            raise ValueError("ALNS fixed historical schedule is invalid")
    if resume_payload is not None:
        current_state = _restore_checkpoint_state(resume_payload["current_state"])
        best_state = _restore_checkpoint_state(resume_payload["best_state"])
        if not problem.validate(problem.to_schedule(current_state, "checkpoint_current")).valid:
            raise ValueError("ALNS 检查点中的当前排程无效")
        if not problem.validate(problem.to_schedule(best_state, "checkpoint_best")).valid:
            raise ValueError("ALNS 检查点中的最优排程无效")
        destroy_weights = [float(value) for value in resume_payload["destroy_weights"]]
        repair_weights = [float(value) for value in resume_payload["repair_weights"]]
        current_profit = float(resume_payload["current_profit"])
        best_profit = float(resume_payload["best_profit"])
        temperature = float(resume_payload["temperature"])
        next_iteration = int(resume_payload["next_iteration"])
        elapsed_before_s = float(resume_payload["elapsed_s"])
        rng.setstate(_tuple_tree(resume_payload["rng_state"]))
    elif initial_state is not None:
        if not problem.validate(problem.to_schedule(initial_state, method="initial_state")).valid:
            raise ValueError("ALNS initial schedule is invalid")
        if fixed_state is not None and any(
            item not in initial_state.selected_candidate_ids or initial_state.start_times_s[item] != fixed_state.start_times_s[item]
            for item in fixed_state.selected_candidate_ids
        ):
            raise ValueError("ALNS initial schedule changes fixed history")
        best_state = initial_state
        if not initial_state.selected_candidate_ids and iterations > 0:
            best_state = _repair_by_profit(problem, initial_state,
                (item.candidate_id for item in problem.snapshot.candidates))
    elif fixed_state is not None:
        best_state = _repair_dynamic(problem, fixed_state,
                                     (item.candidate_id for item in problem.snapshot.candidates
                                      if item.candidate_id not in fixed_state.selected_candidate_ids), 0)
    else:
        best_state = _repair_by_profit(problem, problem.initial_state(),
                                       (item.candidate_id for item in problem.snapshot.candidates))
    if resume_payload is None:
        current_state = best_state
        destroy_weights = [1.0] * 5
        repair_weights = [1.0, 1.0, 1.0]
        current_profit = _profit(problem, current_state)
        best_profit = current_profit
        temperature = max(1.0, abs(current_profit) * 0.05)
        next_iteration = 0
        elapsed_before_s = 0.0
    all_candidate_ids = [item.candidate_id for item in problem.snapshot.candidates]
    candidates_by_id = problem.snapshot.candidate_by_id()
    tasks_by_id = problem.snapshot.task_by_id()

    def save_checkpoint(completed_iterations: int) -> None:
        if checkpoint_path is None:
            return
        _write_checkpoint(checkpoint_path, {
            "spec": checkpoint_spec,
            "next_iteration": completed_iterations,
            "current_state": _checkpoint_state(current_state),
            "best_state": _checkpoint_state(best_state),
            "destroy_weights": destroy_weights,
            "repair_weights": repair_weights,
            "current_profit": current_profit,
            "best_profit": best_profit,
            "temperature": temperature,
            "rng_state": rng.getstate(),
            "elapsed_s": elapsed_before_s + time.perf_counter() - run_started,
        })

    if resume_payload is None:
        save_checkpoint(0)

    for iteration in range(next_iteration, max(0, int(iterations))):
        if problem.remaining_time_s() <= 0:
            break
        iteration_started = time.perf_counter()
        selected = list(current_state.selected_candidate_ids)
        if not selected:
            break
        destroy_index = repair_index = 0
        if adaptive and destroy_operator is None:
            movable = [item for item in selected if fixed_state is None or item not in fixed_state.selected_candidate_ids]
            if not movable:
                break
            count = min(len(movable), max(1, int(round(len(movable) * destroy_fraction))))
            destroy_index = rng.choices(range(len(destroy_weights)), weights=destroy_weights)[0]
            if destroy_index == 0:
                removed = set(rng.sample(movable, count))
            elif destroy_index == 1:
                def marginal_loss(item):
                    trial = problem.edit(current_state, remove_ids=(item,), fixed_state=fixed_state)
                    return (current_profit - _profit(problem, trial.state)) if trial.accepted else float("inf")
                removed = set(sorted(movable, key=marginal_loss)[:count])
            elif destroy_index == 2:
                unfinished = [item for item in problem.snapshot.tasks if problem.remaining_visits(current_state, item.task_id) > 0]
                if unfinished:
                    target = rng.choice(unfinished)
                    windows = [candidate for candidate in problem.snapshot.candidates if candidate.task_id == target.task_id]
                    blockers = [item for item in movable if any(
                        candidates_by_id[item].satellite_id == candidate.satellite_id
                        and candidates_by_id[item].window_start_s < candidate.window_end_s
                        and candidate.window_start_s < candidates_by_id[item].window_end_s
                        for candidate in windows)]
                    removed = set(rng.sample(blockers, min(count, len(blockers)))) if blockers else set(rng.sample(movable, count))
                else:
                    removed = set(rng.sample(movable, count))
            elif destroy_index == 3:
                anchor = rng.choice(movable)
                removed = set(sorted(movable, key=lambda item: (
                    candidates_by_id[item].satellite_id != candidates_by_id[anchor].satellite_id,
                    abs(current_state.start_times_s[item] - current_state.start_times_s[anchor])))[:count])
            else:
                # 释放资源压力较大的观测，让修复阶段尝试更高收益的替代任务。
                removed = set(sorted(movable, key=lambda item: -(
                    float(tasks_by_id[candidates_by_id[item].task_id].energy_wh or 0.0) +
                    float(tasks_by_id[candidates_by_id[item].task_id].data_mb or 0.0)))[:count])
        elif destroy_operator is None:
            removed = set(_destroy_random(current_state, destroy_fraction, rng))
        else:
            removed = {
                int(candidate_id)
                for candidate_id in _call_destroy_operator(
                    destroy_operator, problem, current_state, seed + iteration
                )
                if int(candidate_id) in selected
            }
        if fixed_state is not None:
            removed.difference_update(fixed_state.selected_candidate_ids)
        if not removed:
            break
        partial = problem.edit(current_state, remove_ids=removed, fixed_state=fixed_state)
        if not partial.accepted:
            save_checkpoint(iteration + 1)
            continue
        kept = [item for item in selected if item not in removed]
        candidate_pool = [item for item in all_candidate_ids if item not in kept]
        partial_state = partial.state
        destroy_s = time.perf_counter() - iteration_started
        repair_started = time.perf_counter()
        if adaptive and repair_operator is None:
            repair_index = rng.choices(range(3), weights=repair_weights)[0]
            trial_state = _repair_dynamic(problem, partial_state, candidate_pool, repair_index)
        elif repair_operator is None:
            trial_state = _repair_dynamic(problem, partial_state, candidate_pool, 0)
        else:
            trial_state = _call_repair_operator(
                repair_operator, problem, partial_state, candidate_pool, seed + iteration
            )
        repair_s = time.perf_counter() - repair_started
        if fixed_state is not None and any(
            candidate_id not in trial_state.selected_candidate_ids
            or trial_state.start_times_s.get(candidate_id) != fixed_state.start_times_s[candidate_id]
            for candidate_id in fixed_state.selected_candidate_ids
        ):
            raise ValueError("Repair operator modified the fixed historical schedule")
        local_started = time.perf_counter()
        if repair_operator is None:
            trial_state = _local_improve(problem, trial_state, rng, fixed_state)
        local_s = time.perf_counter() - local_started
        score_started = time.perf_counter()
        trial_profit = _profit(problem, trial_state)
        delta = trial_profit - current_profit
        accepted = delta >= 0 or (adaptive and math.isfinite(trial_profit) and rng.random() < math.exp(max(-700.0, delta / temperature)))
        reward = 5.0 if trial_profit > best_profit else 2.0 if delta > 0 else 1.0 if accepted else 0.0
        if accepted:
            current_state = trial_state
            current_profit = trial_profit
        if current_profit > best_profit:
            best_state = current_state
            best_profit = current_profit
        if adaptive:
            # Original text did not publish reaction coefficients, scores, and cooling parameters; here we explicitly adopt reconstruction default values.
            destroy_weights[destroy_index] = max(0.05, 0.8 * destroy_weights[destroy_index] + 0.2 * reward)
            repair_weights[repair_index] = max(0.05, 0.8 * repair_weights[repair_index] + 0.2 * reward)
            temperature = max(1e-9, temperature * 0.95)
            if trace is not None:
                trace.append({"iteration": iteration, "destroy": destroy_index, "repair": repair_index,
                              "reward": reward, "accepted": accepted, "temperature": temperature,
                              "trial_profit": trial_profit, "best_profit": best_profit,
                              "destroy_s": destroy_s, "repair_s": repair_s, "local_s": local_s,
                              "score_s": time.perf_counter()-score_started,
                              "elapsed_s": time.perf_counter()-run_started,
                              "budget_exhausted": problem.remaining_time_s() <= 0,
                              "destroy_weights": list(destroy_weights), "repair_weights": list(repair_weights)})
        save_checkpoint(iteration + 1)

    return problem.to_schedule(
        best_state,
        method="alns",
        seed=seed,
        backend="python_adaptive_alns" if adaptive else "python_alns_destroy_repair",
    )
