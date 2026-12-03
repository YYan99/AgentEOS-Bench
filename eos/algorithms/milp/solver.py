"""混合整数规划建模与有界 CBC 求解器。"""

from __future__ import annotations
import os
import math
import subprocess
from typing import Dict, List, Tuple
from eos.base.models import Candidate, Instance, Schedule
from eos.environment.planning.problem import ensure_problem
from eos.environment.planning.rules import (
    _transition_time, feasible_start_segments, task_visit_limit,
)


def _add_resource_constraints(model, pulp, instance, candidates, selected, starts):
    """Model resource use along the actual observation sequence on each satellite.

    A directed path identifies immediate predecessors. Maneuver energy is charged
    to the destination observation's orbit, matching the environment validator.
    """
    config = instance.environment_config or {}
    if not (config.get("enable_energy_constraints") or config.get("enable_storage_constraints")):
        return
    tasks = instance.task_by_id()
    reset = config.get("resource_reset_per_orbit", True)
    for satellite in instance.satellites:
        items = [c for c in candidates if c.satellite_id == satellite.satellite_id]
        if not items:
            continue
        first = {c.candidate_id: pulp.LpVariable(f"first_{c.candidate_id}", cat="Binary") for c in items}
        last = {c.candidate_id: pulp.LpVariable(f"last_{c.candidate_id}", cat="Binary") for c in items}
        arcs, costs = {}, {}
        for before in items:
            for after in items:
                if before.candidate_id == after.candidate_id:
                    continue
                transition = _transition_time(instance, before, after)
                duration = tasks[before.task_id].duration_s
                key = (before.candidate_id, after.candidate_id)
                arc = pulp.LpVariable(f"next_{key[0]}_{key[1]}", cat="Binary")
                arcs[key] = arc
                big_m = instance.horizon_s + duration + transition + 1.0
                model += starts[key[0]] + duration + transition <= starts[key[1]] + big_m * (1 - arc)
                if config.get("energy_model") == "duration_plus_fixed_transition":
                    costs[key] = float(config.get("transition_energy_wh", 0.0))
                else:
                    costs[key] = (
                        max(0.0, transition - instance.preparation_s)
                        * float(config.get("transition_rate_deg_s", 0.0) or 0.0)
                        * float(config.get("maneuver_energy_wh_per_degree", 0.0) or 0.0)
                    )
        for item in items:
            cid = item.candidate_id
            model += first[cid] + pulp.lpSum(a for (u, v), a in arcs.items() if v == cid) == selected[cid]
            model += last[cid] + pulp.lpSum(a for (u, v), a in arcs.items() if u == cid) == selected[cid]
        model += pulp.lpSum(first.values()) <= 1
        model += pulp.lpSum(last.values()) == pulp.lpSum(first.values())
        groups = {int(c.orbit_index or 0) if reset else -1 for c in items}
        for orbit in groups:
            group = [c for c in items if (int(c.orbit_index or 0) if reset else -1) == orbit]
            ids = {c.candidate_id for c in group}
            energy_cap = satellite.energy_capacity_wh
            storage_cap = satellite.storage_capacity_mb
            if energy_cap is None:
                energy_cap = float(config.get("energy_capacity_wh", float("inf")))
            if storage_cap is None:
                storage_cap = float(config.get("storage_capacity_mb", float("inf")))
            if config.get("enable_energy_constraints") and math.isfinite(energy_cap):
                energy = pulp.lpSum(float(tasks[c.task_id].energy_wh or 0.0) * selected[c.candidate_id] for c in group)
                energy += pulp.lpSum(costs[key] * arc for key, arc in arcs.items() if key[1] in ids)
                model += energy <= energy_cap
            if config.get("enable_storage_constraints") and math.isfinite(storage_cap):
                model += pulp.lpSum(float(tasks[c.task_id].data_mb or 0.0) * selected[c.candidate_id] for c in group) <= storage_cap


def _solve_with_bounded_cbc(problem, pulp, time_limit_s: float):
    """Run CBC, and use wall-clock timeout to catch CBC internal time limit failure or hanging."""

    class BoundedCBC(pulp.PULP_CBC_CMD):
        def __init__(self):
            super().__init__(
                msg=False,
                timeLimit=max(0.001, float(time_limit_s)),
                threads=1,
            )
            self.wall_timeout_s = max(0.001, float(time_limit_s)) + 5.0
            self.wall_timed_out = False

        def solve_CBC(self, lp, use_mps=True):
            if not self.executable(self.path):
                raise pulp.PulpSolverError("Cannot run CBC: %s" % self.path)
            tmp_lp, tmp_mps, tmp_sol, tmp_mst = self.create_tmp_files(
                lp.name, "lp", "mps", "sol", "mst"
            )
            try:
                if not use_mps:
                    raise ValueError("The CBC backend only uses MPS input")
                variables, variable_names, constraint_names, _ = lp.writeMPS(
                    tmp_mps, rename=1
                )
                command = [self.path, tmp_mps]
                if lp.sense == pulp.LpMaximize:
                    command.append("-max")
                if self.timeLimit is not None:
                    command.extend(["-sec", str(self.timeLimit)])
                for option in self.options + self.getOptions():
                    parts = option.split()
                    if parts:
                        command.append("-" + parts[0])
                        command.extend(parts[1:])
                command.append("-branch" if self.mip else "-initialSolve")
                command.extend(["-printingOptions", "all", "-solution", tmp_sol])

                kwargs = {
                    "stdin": subprocess.DEVNULL,
                    "stdout": subprocess.DEVNULL,
                    "stderr": subprocess.DEVNULL,
                }
                if os.name == "nt":
                    startupinfo = subprocess.STARTUPINFO()
                    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                    kwargs["startupinfo"] = startupinfo
                process = subprocess.Popen(command, **kwargs)
                try:
                    process.communicate(timeout=self.wall_timeout_s)
                except subprocess.TimeoutExpired:
                    self.wall_timed_out = True
                    process.kill()
                    process.communicate()

                if self.wall_timed_out and not os.path.exists(tmp_sol):
                    lp.assignStatus(pulp.LpStatusNotSolved)
                    return pulp.LpStatusNotSolved
                if process.returncode != 0 and not self.wall_timed_out:
                    raise pulp.PulpSolverError("CBC process exited abnormally, code=%s" % process.returncode)
                if not os.path.exists(tmp_sol):
                    lp.assignStatus(pulp.LpStatusNotSolved)
                    return pulp.LpStatusNotSolved

                status, values, reduced_costs, shadow_prices, slacks, solution_status = (
                    self.readsol_MPS(
                        tmp_sol, lp, variables, variable_names, constraint_names
                    )
                )
                lp.assignVarsVals(values)
                lp.assignVarsDj(reduced_costs)
                lp.assignConsPi(shadow_prices)
                lp.assignConsSlack(slacks, activity=True)
                lp.assignStatus(status, solution_status)
                return status
            finally:
                self.delete_tmp_files(tmp_lp, tmp_mps, tmp_sol, tmp_mst)

    solver = BoundedCBC()
    status = problem.solve(solver)
    return status, solver.wall_timed_out


def solve_milp(
    instance: Instance, time_limit_s: float = 60.0, seed: int = 0
) -> Schedule:
    """Solve continuous window model: window selection is binary variable, start time is continuous variable.

    Add a precedence binary variable for each pair of same-satellite, different-task observation options, using Big-M
    constraints to express "if both are selected, preparation time must be satisfied". MILP optimality is only for the current
    visible window boundaries and this discrete task set, not implying that the continuous visible boundaries themselves have no numerical approximation.
    """
    instance = ensure_problem(instance).snapshot
    try:
        import pulp
    except ImportError as exc:
        raise RuntimeError(
            "连续时间 MILP 需要 PuLP/CBC，请先执行： python -m pip install -r requirements.txt"
        ) from exc

    problem = pulp.LpProblem("eos_continuous", pulp.LpMaximize)
    candidates = instance.candidates
    task_by_id = instance.task_by_id()
    variables = {
        candidate.candidate_id: pulp.LpVariable(
            "y_%d" % candidate.candidate_id, lowBound=0, upBound=1, cat=pulp.LpBinary
        )
        for candidate in candidates
    }
    starts = {
        candidate.candidate_id: pulp.LpVariable(
            "t_%d" % candidate.candidate_id, lowBound=0.0, upBound=instance.horizon_s
        )
        for candidate in candidates
    }

    problem += pulp.lpSum(
        task_by_id[candidate.task_id].profit * variables[candidate.candidate_id]
        for candidate in candidates
    )

    task_groups: Dict[str, List[Candidate]] = {}
    start_bounds: Dict[int, Tuple[float, float]] = {}
    for candidate in candidates:
        task_groups.setdefault(candidate.task_id, []).append(candidate)

        task = task_by_id[candidate.task_id]
        lower = max(candidate.window_start_s, task.release_s)
        upper = min(candidate.window_end_s - task.duration_s, task.deadline_s - task.duration_s)
        start_bounds[candidate.candidate_id] = (lower, upper)
        # When not selected y=0, t still has an irrelevant feasible value; when selected t is clamped within the continuous window.
        problem += starts[candidate.candidate_id] >= lower * variables[candidate.candidate_id]
        problem += starts[candidate.candidate_id] <= (
            upper * variables[candidate.candidate_id]
            + instance.horizon_s * (1.0 - variables[candidate.candidate_id])
        )
        segments = feasible_start_segments(instance, (), {}, candidate.candidate_id)
        if not segments:
            problem += variables[candidate.candidate_id] == 0
        elif len(segments) == 1:
            lo, hi = segments[0]
            problem += starts[candidate.candidate_id] >= lo * variables[candidate.candidate_id]
            problem += starts[candidate.candidate_id] <= hi * variables[candidate.candidate_id] + instance.horizon_s * (1 - variables[candidate.candidate_id])
        else:
            pieces = []
            for index, (lo, hi) in enumerate(segments):
                piece = pulp.LpVariable(f"segment_{candidate.candidate_id}_{index}", cat="Binary")
                pieces.append(piece)
                problem += starts[candidate.candidate_id] >= lo * piece
                problem += starts[candidate.candidate_id] <= hi + instance.horizon_s * (1 - piece)
            problem += pulp.lpSum(pieces) == variables[candidate.candidate_id]

    for task_candidates in task_groups.values():
        task = task_by_id[task_candidates[0].task_id]
        problem += pulp.lpSum(variables[item.candidate_id] for item in task_candidates) <= (
            task_visit_limit(instance, task)
        )

    max_duration = max((item.duration_s for item in candidates), default=0.0)
    for left_index, first in enumerate(candidates):
        for second in candidates[left_index + 1 :]:
            if first.satellite_id != second.satellite_id:
                continue
            first_task = task_by_id[first.task_id]
            second_task = task_by_id[second.task_id]
            first_lower, first_upper = start_bounds[first.candidate_id]
            second_lower, second_upper = start_bounds[second.candidate_id]
            if first_upper < first_lower or second_upper < second_lower:
                continue
            first_to_second = _transition_time(instance, first, second)
            second_to_first = _transition_time(instance, second, first)
            big_m = (
                instance.horizon_s
                + max_duration
                + max(first_to_second, second_to_first)
                + 1.0
            )
            first_before_feasible = (
                max(second_lower, first_lower + first_task.duration_s + first_to_second)
                <= second_upper + 1e-3
            )
            second_before_feasible = (
                max(first_lower, second_lower + second_task.duration_s + second_to_first)
                <= first_upper + 1e-3
            )
            relaxation = 2.0 - variables[first.candidate_id] - variables[second.candidate_id]
            if not first_before_feasible and not second_before_feasible:
                problem += variables[first.candidate_id] + variables[second.candidate_id] <= 1
                continue
            if first_before_feasible and not second_before_feasible:
                problem += (
                    starts[first.candidate_id] + first_task.duration_s + first_to_second
                    <= starts[second.candidate_id] + big_m * relaxation
                )
                continue
            if second_before_feasible and not first_before_feasible:
                problem += (
                    starts[second.candidate_id] + second_task.duration_s + second_to_first
                    <= starts[first.candidate_id] + big_m * relaxation
                )
                continue
            first_before_second = pulp.LpVariable(
                "order_%d_%d" % (first.candidate_id, second.candidate_id),
                lowBound=0,
                upBound=1,
                cat=pulp.LpBinary,
            )
            both_unselected_relaxation = relaxation
            problem += (
                starts[first.candidate_id] + first_task.duration_s + first_to_second
                <= starts[second.candidate_id]
                + big_m * (1.0 - first_before_second)
                + big_m * both_unselected_relaxation
            )
            problem += (
                starts[second.candidate_id] + second_task.duration_s + second_to_first
                <= starts[first.candidate_id]
                + big_m * first_before_second
                + big_m * both_unselected_relaxation
            )

    _add_resource_constraints(problem, pulp, instance, candidates, variables, starts)
    try:
        _, wall_timed_out = _solve_with_bounded_cbc(problem, pulp, time_limit_s)
    except Exception as exc:
        raise RuntimeError("PuLP/CBC continuous-time model solving failed: %s" % exc) from exc

    selected: List[int] = []
    start_times_s: Dict[int, float] = {}
    for candidate in candidates:
        value = variables[candidate.candidate_id].value()
        if value is not None and value > 0.5:
            selected.append(candidate.candidate_id)
            start_value = starts[candidate.candidate_id].value()
            start_times_s[candidate.candidate_id] = (
                float(start_value) if start_value is not None else candidate.window_start_s
            )
    status = (
        "TimeLimit"
        if wall_timed_out
        else pulp.LpStatus.get(problem.status, str(problem.status))
    )
    if (instance.environment_config or {}).get("enable_time_dependent_profit") and float((instance.environment_config or {}).get("priority_decay_rate", 0.0) or 0.0) > 0 and status == "Optimal":
        status = "FeasibleRawProfitObjective"
    schedule = Schedule(
        selected_candidate_ids=sorted(selected),
        method="milp",
        seed=seed,
        status=status,
        backend="pulp_cbc_continuous",
        start_times_s=start_times_s,
    )
    report = ensure_problem(instance).validate(schedule)
    if not report.valid:
        raise RuntimeError("MILP returned an invalid incumbent: " + "; ".join(report.errors))
    return schedule

