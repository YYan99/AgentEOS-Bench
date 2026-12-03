"""Public entry point for the complete-program hillclimb workflow."""

from importlib import import_module

from eos.base.algorithm_contract import AlgorithmSpec, ParamSpec

__all__ = ["HillClimbAlgorithm"]


def __getattr__(name):
    """Load the workflow only when its public class is requested."""
    if name != "HillClimbAlgorithm":
        raise AttributeError(f"Module {__name__} has no attribute {name}")
    value = getattr(import_module(".algorithm", __name__), name)
    globals()[name] = value
    return value


ALGORITHM = AlgorithmSpec(
    'hillclimb',
    'HillClimb',
    'llm_aad',
    'workflow',
    workflow='hillclimb',
    algorithm_class='HillClimbAlgorithm',
    artifact_kinds=('complete_algorithm',),
    description='Improve a complete scheduling program through local candidate replacement.',
    aliases=(),
    parameters={
        'hillclimb_num_evaluators': ParamSpec(
            'int',
            'Concurrent candidate program evaluations',
            min_value=1,
        ),
        'hillclimb_num_samplers': ParamSpec(
            'int',
            'Concurrent sample-evaluate-update lanes',
            min_value=1,
        ),
        'hillclimb_request_timeout_s': ParamSpec(
            'int',
            'Timeout in seconds for each model request',
            min_value=1,
        ),
    },
    frozen_loader='eos.evaluation.frozen_design:build_complete_solver',
)
