"""MILP 算法的统一规划器接口。"""

from __future__ import annotations
from eos.base.models import SolveOptions
from eos.algorithms.milp.solver import solve_milp


class MilpPlanner:
    name = "milp"

    def solve(self, problem, options: SolveOptions):
        return solve_milp(
            problem,
            time_limit_s=options.time_limit_s,
            seed=options.seed,
        )

