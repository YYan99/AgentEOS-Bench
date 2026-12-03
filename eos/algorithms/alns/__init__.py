"""alns 算法公共入口；按需加载实现以避免交叉导入。"""

from importlib import import_module

_EXPORTS = {'solve_alns': 'solver', 'AlnsPlanner': 'planner'}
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
    'alns',
    'ALNS',
    'metaheuristic',
    'planner',
    planner='alns',
    planner_class='AlnsPlanner',
    description='Adapt destroy and repair operators with simulated-annealing acceptance.',
    aliases=('自适应大邻域搜索', '大邻域搜索', 'ALNS'),
    default_order=2,
    planner_parameters={
        'iterations': ParamSpec('int', 'Neighborhood search iterations', min_value=0),
        'destroy_fraction': ParamSpec('number', 'Removal fraction', min_value=0, max_value=1),
        'adaptive': ParamSpec('bool', 'Adapt operator weights'),
    },
    optional_planner_fields=(),
)
