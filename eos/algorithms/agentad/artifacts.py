"""Load this algorithm's final components through the shared solver interface."""

from eos.evaluation.frozen_design import artifact_by_kind
from eos.evaluation.execution import compile_complete_program, execute_complete_program


def build_solver(workflow, artifacts, seed=0, time_limit_s=None):
    """Build an executable solver from saved program components."""
    algorithm = artifact_by_kind(artifacts, 'complete_algorithm')
    timeout_s = float(time_limit_s if time_limit_s is not None else
                      algorithm.metadata.get('online_time_limit_s') or 'inf')
    allowed_imports = tuple(algorithm.metadata.get('allowed_imports', ['math']))

    program = compile_complete_program(algorithm.source, allowed_imports=allowed_imports)
    return lambda problem: execute_complete_program(problem, program, seed, timeout_s)
