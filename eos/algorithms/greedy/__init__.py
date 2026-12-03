"""greedy 算法公共入口；按需加载实现以避免交叉导入。"""

from importlib import import_module

_EXPORTS = {'solve_greedy': 'solver', 'GreedyProfitPlanner': 'planner'}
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
    'greedy',
    'Greedy',
    'classical',
    'planner',
    planner='greedy_profit',
    planner_class='GreedyProfitPlanner',
    description='Order observations by profit and insert them at feasible continuous start times.',
    aliases=('贪婪', '贪婪算法', 'greedy_profit', 'greedy-profit'),
    default_order=0,
)
