"""Public entry point for the complete-program randsample workflow."""

from importlib import import_module

from eos.base.algorithm_contract import AlgorithmSpec, ParamSpec

__all__ = ["RandSampleAlgorithm"]


def __getattr__(name):
    """Load the workflow only when its public class is requested."""
    if name != "RandSampleAlgorithm":
        raise AttributeError(f"Module {__name__} has no attribute {name}")
    value = getattr(import_module(".algorithm", __name__), name)
    globals()[name] = value
    return value


ALGORITHM = AlgorithmSpec(
    'randsample',
    'RandSample',
    'llm_aad',
    'workflow',
    workflow='randsample',
    algorithm_class='RandSampleAlgorithm',
    artifact_kinds=('complete_algorithm',),
    description='Independently sample complete scheduling programs and retain the best candidate.',
    aliases=(),
    parameters={
        'randsample_max_inflight_candidates': ParamSpec(
            'int',
            'Maximum in-flight candidates',
            min_value=1,
        ),
        'randsample_num_instance_workers': ParamSpec(
            'int',
            'Maximum concurrent instance evaluations',
            min_value=1,
        ),
        'randsample_num_samplers': ParamSpec(
            'int',
            'Maximum concurrent model requests',
            min_value=1,
        ),
        'randsample_request_timeout_s': ParamSpec(
            'int',
            'Timeout in seconds for each model request',
            min_value=1,
        ),
    },
    frozen_loader='eos.evaluation.frozen_design:build_complete_solver',
)
