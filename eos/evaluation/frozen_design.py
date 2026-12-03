"""Dispatch saved programs through the discovered algorithm's loader."""

import json
import os
from typing import Any, Dict
from importlib import import_module

from eos.base.artifacts import load_final_program

from eos.base.algorithms import algorithm_spec
from eos.base.artifacts import validate_artifact


def artifact_by_kind(artifacts, kind):
    """Require exactly one component of the requested kind."""
    matches = [item for item in artifacts if item.kind == kind]
    if len(matches) != 1:
        raise ValueError('Design result requires exactly one %s artifact' % kind)
    return matches[0]


def missing_artifact_kinds(workflow, artifacts):
    """Report missing components for the closest declared output format."""
    spec = algorithm_spec(workflow)
    available = {item.kind for item in artifacts}
    formats = (spec.artifact_kinds, *spec.artifact_alternatives)
    return min((sorted(set(kinds) - available) for kinds in formats), key=len)


def build_frozen_design_solver(workflow, artifacts, seed=0, time_limit_s=None):
    """Validate program records and delegate execution to the declared loader."""
    spec = algorithm_spec(workflow)
    if not spec.frozen_loader:
        raise ValueError('Algorithm has no final-program loader: %s' % workflow)
    for artifact in artifacts:
        validate_artifact(artifact)
    missing = missing_artifact_kinds(workflow, artifacts)
    if missing:
        raise ValueError('Design result missing artifact kinds: %s' % ', '.join(missing))
    module, function = spec.frozen_loader.split(':')
    loader = getattr(import_module(module), function)
    return loader(spec.algorithm_id, artifacts, seed, time_limit_s)


def build_complete_solver(workflow, artifacts, seed=0, time_limit_s=None):
    """Load the shared complete scheduling-program format for any search method."""
    from eos.evaluation.execution import compile_complete_program, execute_complete_program

    algorithm = artifact_by_kind(artifacts, 'complete_algorithm')
    if algorithm.metadata.get('implementation_version') != 'research_v2':
        raise ValueError('Complete algorithm artifact has incompatible implementation version')
    runtime = algorithm.metadata.get('runtime', {})
    limit = time_limit_s if time_limit_s is not None else runtime.get('online_time_limit_s')
    program = compile_complete_program(algorithm.source)
    return lambda problem: execute_complete_program(
        problem, program, seed, limit, method=workflow,
    )


def _read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("JSON top level must be an object: %s" % path)
    return payload


def load_design_output(root: str):
    design_root = os.path.abspath(root)
    request = _read_json(os.path.join(design_root, "design_request.json"))
    result, artifacts = load_final_program(design_root)
    if str(request.get("workflow", result.get("workflow", ""))) != result.get("workflow"):
        raise ValueError("Workflow mismatch between design_request and design_result")
    return design_root, request, result, artifacts
