"""GREEDY 算法的统一规划器接口。"""

from __future__ import annotations
from eos.base.models import SolveOptions
from eos.algorithms.greedy.solver import solve_greedy


class GreedyProfitPlanner:
    name = "greedy_profit"

    def solve(self, problem, options: SolveOptions):
        return solve_greedy(problem, rule="profit", seed=options.seed)

