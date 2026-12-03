"""Discover lightweight algorithm declarations without loading search engines."""

from importlib import import_module
from pathlib import Path

from eos.base.algorithm_contract import AlgorithmSpec, ParamSpec


def discover_algorithms(package='eos.algorithms'):
    """Read each child package's definition and reject ambiguous declarations.

    Args:
        package: Importable package containing algorithm directories.

    Returns:
        Algorithm specifications indexed by their canonical identifiers.
    """
    specs = {}
    names = {}
    for root in import_module(package).__path__:
        for directory in sorted(Path(root).iterdir()):
            if not (directory / '__init__.py').is_file():
                continue
            module_name = f'{package}.{directory.name}'
            try:
                spec = import_module(module_name).ALGORITHM
            except (ImportError, AttributeError) as exc:
                raise ValueError(f'Cannot load algorithm declaration {module_name}: {exc}') from exc
            if not isinstance(spec, AlgorithmSpec) or spec.algorithm_id != directory.name:
                raise ValueError(f'Algorithm identifier must match its directory: {module_name}')
            if spec.algorithm_id in specs:
                raise ValueError(f'Duplicate algorithm identifier: {spec.algorithm_id}')
            if spec.execution not in {'planner', 'workflow', 'online'}:
                raise ValueError(f'Invalid execution type for {spec.algorithm_id}')
            if spec.execution == 'workflow' and (
                spec.workflow != spec.algorithm_id or not spec.algorithm_class
                or not spec.frozen_loader or not spec.artifact_kinds
            ):
                raise ValueError(f'Incomplete workflow declaration: {module_name}')
            if spec.execution == 'planner' and not spec.planner_class:
                raise ValueError(f'Missing planner class: {module_name}')
            for field, parameter in {**spec.parameters, **spec.planner_parameters}.items():
                if not isinstance(field, str) or not isinstance(parameter, ParamSpec):
                    raise ValueError(f'Invalid parameter declaration: {module_name}')
            for name in (spec.algorithm_id, spec.label, *spec.aliases):
                canonical = name.casefold()
                if canonical in names and names[canonical] != spec.algorithm_id:
                    raise ValueError(f'Ambiguous algorithm name: {name}')
                names[canonical] = spec.algorithm_id
            specs[spec.algorithm_id] = spec
    return dict(sorted(specs.items(), key=lambda item: (
        item[1].default_order if item[1].default_order is not None else float('inf'),
        item[0],
    )))
