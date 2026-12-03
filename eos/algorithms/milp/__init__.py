"""milp 算法公共入口；按需加载实现以避免交叉导入。"""

from importlib import import_module

_EXPORTS = {'solve_milp': 'solver', 'MilpPlanner': 'planner'}
__all__ = list(_EXPORTS)


def __getattr__(name):
    """首次访问公共入口时加载对应实现。"""
    if name not in _EXPORTS:
        raise AttributeError("模块 %s 没有属性 %s" % (__name__, name))
    value = getattr(import_module("." + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value

from eos.base.algorithm_contract import AlgorithmSpec


ALGORITHM = AlgorithmSpec(
    'milp',
    'MILP',
    'exact',
    'planner',
    planner='milp',
    planner_class='MilpPlanner',
    description='Solve supported scheduling constraints through mixed-integer optimization.',
    aliases=(),
)
