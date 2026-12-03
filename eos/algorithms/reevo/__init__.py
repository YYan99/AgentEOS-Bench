"""Public entry points for the independent pinned ReEvo implementation."""

from importlib import import_module

_EXPORTS = {
    "ReEvo": "reevo",
    "ReEvoAlgorithm": "algorithm",
    "ReEvoPrompt": "prompt",
    "Population": "population",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    """Load the requested public implementation on first access."""
    if name not in _EXPORTS:
        raise AttributeError(
            "Module %s has no attribute %s" % (__name__, name)
        )
    value = getattr(import_module("." + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value

from eos.base.algorithm_contract import AlgorithmSpec, ParamSpec


ALGORITHM = AlgorithmSpec(
    'reevo',
    'ReEvo',
    'llm_aad',
    'workflow',
    workflow='reevo',
    algorithm_class='ReEvoAlgorithm',
    artifact_kinds=('complete_algorithm',),
    description='Evolve complete scheduling programs using short- and long-term reflections.',
    aliases=('ReEvo',),
    default_order=5,
    parameters={
        'population_size': ParamSpec('int', 'Retained population size', min_value=1),
        'reevo_mutation_rate': ParamSpec(
            'number',
            'Elite mutation count divided by population size (upstream mutation_rate)',
            min_value=0,
            max_value=1,
        ),
    },
    frozen_loader='eos.evaluation.frozen_design:build_complete_solver',
)
