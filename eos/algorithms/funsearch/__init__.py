"""funsearch 算法公共入口；按需加载实现以避免交叉导入。"""

from importlib import import_module
import hashlib
from pathlib import Path

_EXPORTS = {
    'FunSearchAlgorithm': 'algorithm',
    'FunSearch': 'funsearch',
    'FunSearchProfiler': 'profiler',
    'ProgramsDatabaseConfig': 'programs_database',
    'resume_funsearch': 'profiler',
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    """首次访问公共入口时加载对应实现。"""
    if name not in _EXPORTS:
        raise AttributeError("模块 %s 没有属性 %s" % (__name__, name))
    value = getattr(import_module("." + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def verify_local_funsearch():
    """计算本地搜索、适配、恢复模块及配置文件的源码哈希。"""
    root = Path(__file__).resolve().parent
    files = sorted(path for path in root.rglob('*')
                   if path.suffix in {'.py', '.yaml', '.json'})
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files}

from eos.base.algorithm_contract import AlgorithmSpec, ParamSpec


ALGORITHM = AlgorithmSpec(
    'funsearch',
    'FunSearch',
    'llm_aad',
    'workflow',
    workflow='funsearch',
    algorithm_class='FunSearchAlgorithm',
    artifact_kinds=('complete_algorithm',),
    description='Search complete scheduling programs with an island program database.',
    aliases=('FunSearch',),
    default_order=4,
    parameters={
        'funsearch_cluster_temperature': ParamSpec(
            'number',
            'Initial score-cluster sampling temperature',
            min_value=0,
            exclusive_min=True,
        ),
        'funsearch_functions_per_prompt': ParamSpec(
            'int',
            'Function examples sampled with replacement from score clusters',
            min_value=1,
        ),
        'funsearch_num_islands': ParamSpec(
            'int',
            'Number of program database islands',
            min_value=1,
        ),
        'funsearch_reset_period': ParamSpec(
            'number',
            'Weak-island reset check interval in seconds',
            min_value=0,
            exclusive_min=True,
        ),
        'funsearch_samples_per_prompt': ParamSpec(
            'int',
            'Candidate samples generated from each prompt batch',
            min_value=1,
        ),
        'funsearch_temperature_period': ParamSpec(
            'int',
            'Temperature period in registrations per island',
            min_value=1,
        ),
    },
    frozen_loader='eos.evaluation.frozen_design:build_complete_solver',
)
