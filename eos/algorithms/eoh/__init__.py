"""Public entry point for the complete-program eoh workflow."""

from importlib import import_module

from eos.base.algorithm_contract import AlgorithmSpec, ParamSpec

__all__ = ["EoHAlgorithm"]


def __getattr__(name):
    """Load the workflow only when its public class is requested."""
    if name != "EoHAlgorithm":
        raise AttributeError(f"Module {__name__} has no attribute {name}")
    value = getattr(import_module(".algorithm", __name__), name)
    globals()[name] = value
    return value


ALGORITHM = AlgorithmSpec(
    'eoh',
    'EoH',
    'llm_aad',
    'workflow',
    workflow='eoh',
    algorithm_class='EoHAlgorithm',
    config_module='eos.algorithms.eoh.configuration',
    artifact_kinds=('complete_algorithm',),
    description='Evolve complete scheduling programs with E1, E2, M1, and M2 operators.',
    aliases=('EoH',),
    default_order=3,
    parameters={
        'eoh_allow_equal_scores': ParamSpec('bool', 'Allow equal-scoring candidates to survive'),
        'eoh_num_instance_workers': ParamSpec(
            'int',
            'Maximum concurrent instance evaluations',
            min_value=1,
        ),
        'eoh_num_samplers': ParamSpec('int', 'Maximum concurrent model requests', min_value=1),
        'eoh_offspring_per_generation': ParamSpec(
            'int',
            'Proposals per generation; must be a multiple of four',
            min_value=1,
        ),
        'eoh_parent_count': ParamSpec('int', 'Parents sampled by E1 and E2 operators', min_value=1),
        'eoh_request_timeout_s': ParamSpec(
            'int',
            'Timeout in seconds for each model request',
            min_value=1,
        ),
        'eoh_require_valid_initialization': ParamSpec('bool', 'Require valid initial candidates'),
        'eoh_validation_selection': ParamSpec(
            'bool',
            'Select the final candidate using validation data',
        ),
        'population_size': ParamSpec('int', 'Retained population size', min_value=1),
    },
    frozen_loader='eos.evaluation.frozen_design:build_complete_solver',
)
