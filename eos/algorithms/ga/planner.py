"""GA 算法的统一规划器接口。"""

from __future__ import annotations
from eos.base.models import SolveOptions
from eos.algorithms.ga.solver import solve_ga
from eos.base.algorithms import planner_config


class GAPlanner:
    """Continuous-time genetic algorithm under the unified Planner interface."""

    name = "ga"

    def solve(self, problem, options: SolveOptions):
        config = planner_config('ga', options.config)
        return solve_ga(problem, **config, time_limit_s=options.time_limit_s, seed=options.seed)

