"""Public AgentAD entry point and workflow registration."""

from importlib import import_module

_EXPORTS = {'AgentADAlgorithm': 'algorithm'}
__all__ = list(_EXPORTS)


def __getattr__(name):
    """Load the requested implementation lazily."""
    if name not in _EXPORTS:
        raise AttributeError("Module %s has no attribute %s" % (__name__, name))
    value = getattr(import_module("." + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value

from eos.base.algorithm_contract import AlgorithmSpec, ParamSpec


ALGORITHM = AlgorithmSpec(
    'agentad',
    'AgentAD',
    'llm_aad',
    'workflow',
    workflow='agentad',
    algorithm_class='AgentADAlgorithm',
    artifact_kinds=('complete_algorithm',),
    description='Generate, test, repair, and select complete scheduling programs with agent roles.',
    aliases=('AgentAD',),
    default_order=8,
    parameters={
        'agentad_max_optimization_rounds': ParamSpec('int', 'Maximum completed three-direction optimization rounds', min_value=1),
        'agentad_disabled_components': ParamSpec('string', 'Comma-separated disabled components'),
        'agentad_paper_experiment': ParamSpec(
            'string',
            'Paper experiment variant',
            choices=('comparison', 'workflow_statistics'),
        ),
        'agentad_paper_mode': ParamSpec('bool', 'Use the paper workflow'),
    },
    frozen_loader='eos.algorithms.agentad.artifacts:build_solver',
)
