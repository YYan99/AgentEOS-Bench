"""ALNS 算法的统一规划器接口。"""

from __future__ import annotations
from eos.base.models import SolveOptions
from eos.algorithms.alns.solver import solve_alns
from eos.base.algorithms import planner_config


class AlnsPlanner:
    """默认启用自适应搜索，允许通过配置关闭。"""

    name = "alns"

    def solve(self, problem, options: SolveOptions):
        config = planner_config('alns', options.config)
        config.setdefault('adaptive', True)
        return solve_alns(problem, **config, time_limit_s=options.time_limit_s, seed=options.seed)

