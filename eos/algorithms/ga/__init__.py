"""ga 算法公共入口；按需加载实现以避免交叉导入。"""

from importlib import import_module

_EXPORTS = {'solve_ga': 'solver', 'GAPlanner': 'planner'}
__all__ = list(_EXPORTS)


def __getattr__(name):
    """首次访问公共入口时加载对应实现。"""
    if name not in _EXPORTS:
        raise AttributeError("模块 %s 没有属性 %s" % (__name__, name))
    value = getattr(import_module("." + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value

from eos.base.algorithm_contract import AlgorithmSpec, ParamSpec


ALGORITHM = AlgorithmSpec(
    'ga',
    'GA',
    'metaheuristic',
    'planner',
    planner='ga',
    planner_class='GAPlanner',
    description='Evolve candidate orderings and decode them with feasible insertion.',
    aliases=('遗传算法', '遗传', 'GA', '遗传搜索'),
    default_order=1,
    planner_parameters={
        'population_size': ParamSpec('int', 'Retained population size', min_value=1),
        'generations': ParamSpec('int', 'Genetic search generations', min_value=0),
        'elite_size': ParamSpec('int', 'Elite parent count', min_value=1),
        'mutation_rate': ParamSpec('number', 'Mutation probability', min_value=0, max_value=1),
        'crossover_rate': ParamSpec('number', 'Crossover probability', min_value=0, max_value=1),
        'time_mutation_rate': ParamSpec(
            'number',
            'Time-gene mutation probability',
            min_value=0,
            max_value=1,
        ),
        'local_repair_attempts': ParamSpec('int', 'Local repair attempts', min_value=1),
    },
    optional_planner_fields=('time_mutation_rate', 'local_repair_attempts'),
)
