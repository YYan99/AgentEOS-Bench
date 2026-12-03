"""Algorithm definitions, factories, configuration, and parameter help."""

from __future__ import annotations

from difflib import get_close_matches
from importlib import import_module
from pathlib import Path
from typing import Tuple

import yaml

from eos.configuration import load_config_mapping
from eos.base.algorithm_contract import AlgorithmSpec, ParamSpec
from eos.base.discovery import discover_algorithms


def all_algorithms() -> Tuple[AlgorithmSpec, ...]:
    """Return discovered planners, design workflows, and online algorithms."""
    return tuple(_SPECS.values())


def default_algorithms() -> Tuple[AlgorithmSpec, ...]:
    """Return the default comparison algorithms in their declared order."""
    return DEFAULT_ALGORITHMS

def default_algorithm_names() -> Tuple[str, ...]:
    """Return default comparison identifiers."""
    return DEFAULT_ALGORITHM_IDS

def algorithm_choices() -> Tuple[str, ...]:
    """Return default comparison choices for user interfaces."""
    return DEFAULT_ALGORITHM_IDS

def resolve_algorithm(name: str) -> str:
    """Resolve a display name or alias to a canonical identifier."""
    value = str(name).strip()
    if value in _SPECS:
        return value
    if value in _ALIASES:
        return _ALIASES[value]
    lowered = value.casefold()
    for canonical in _SPECS:
        if canonical.casefold() == lowered:
            return canonical
    for (alias, canonical) in _ALIASES.items():
        if alias.casefold() == lowered:
            return canonical
    raise ValueError('Unknown algorithm: %s; available algorithms: %s' % (name, ', '.join(_SPECS)))

def algorithm_spec(name: str) -> AlgorithmSpec:
    """Return the declaration of a discovered algorithm."""
    return _SPECS[resolve_algorithm(name)]

def is_default_algorithm(name: str) -> bool:
    """Check whether an algorithm belongs to the default comparison set."""
    try:
        return resolve_algorithm(name) in DEFAULT_ALGORITHM_IDS
    except ValueError:
        return False


def available_planners():
    """Return canonical names of directly executable planners."""
    return BASELINE_NAMES


def create_planner(name: str):
    """Construct one planner from the central algorithm specification."""
    spec = algorithm_spec(name)
    if spec.execution != 'planner' or not spec.planner_class:
        raise ValueError('Algorithm %s is not a directly executable planner' % name)
    module = import_module('eos.algorithms.' + spec.algorithm_id + '.planner')
    return getattr(module, spec.planner_class)()


def solve_baseline(problem, name, seed=0, time_limit_s=60.0, parameters=None):
    """Execute a baseline through the same planner factory used by direct callers."""
    from eos.base.models import SolveOptions

    spec = algorithm_spec(name)
    planner = create_planner(spec.algorithm_id)
    config = planner_config(spec.algorithm_id, parameters)
    return planner.solve(problem, SolveOptions(seed=seed, time_limit_s=time_limit_s, config=config))


def create_algorithm(name, **options):
    """Construct a design workflow with its algorithm-specific options."""
    spec = algorithm_spec(name)
    if spec.execution != 'workflow' or not spec.algorithm_class:
        raise ValueError('Algorithm %s is not a design workflow' % name)
    name = spec.algorithm_id
    options = dict(algorithm_defaults(name), **options)
    options = validate_design_config(options, name)
    extra = set(options) - set(spec.parameters)
    if extra:
        raise ValueError('Workflow constructor received non-algorithm parameters: %s' % sorted(extra))
    constructor = getattr(import_module('eos.algorithms.' + name + '.algorithm'), spec.algorithm_class)
    options = {key.removeprefix(name + '_'): value for key, value in options.items()}
    factory = getattr(constructor, 'from_config', constructor)
    return factory(**options)


ALGORITHM_DIRECTORY = Path(__file__).resolve().parents[1] / 'algorithms'

BUDGET_FIELDS = {'max_llm_calls', 'max_design_time_s', 'online_time_limit_s'}
SAMPLING_FIELDS = {'temperature', 'max_tokens', 'top_p', 'presence_penalty', 'frequency_penalty'}
COMMON_FIELDS = BUDGET_FIELDS | SAMPLING_FIELDS | {
    'workflow', 'algorithm', 'task_name', 'seed', 'output_root', 'resume',
    'training_instances', 'validation_instances', 'test_instances', 'family_disjoint_splits',
    'provider', 'api_base_url', 'api_key', 'api_key_env', 'model', 'provider_options',
    'response_dir', 'tracking', 'design_seeds', 'benchmark_seeds', 'baselines', 'time_limit',
    'config_schema', 'config_command', 'protocol',
}
PARAMETERS = {
    'algorithm': ParamSpec('string', 'Algorithm identifier'),
    'api_base_url': ParamSpec('string', 'Model service URL', nullable=True),
    'api_key': ParamSpec('string', 'Authentication key', nullable=True),
    'api_key_env': ParamSpec('string', 'Authentication key environment variable', nullable=True),
    'baselines': ParamSpec(
        'list',
        'Baseline algorithms',
        item_type=str,
        applies_when='Design campaign runtime',
    ),
    'benchmark_seeds': ParamSpec(
        'list',
        'Evaluation seeds',
        item_type=int,
        applies_when='Design campaign runtime',
    ),
    'config_command': ParamSpec('list', 'Configuration generation arguments', item_type=str),
    'config_schema': ParamSpec('int', 'Resolved configuration schema', choices=(1,)),
    'design_seeds': ParamSpec(
        'list',
        'Independent design seeds',
        item_type=int,
        applies_when='Design campaign runtime',
    ),
    'elite_size': ParamSpec('int', 'Elite parent count', min_value=1),
    'family_disjoint_splits': ParamSpec(
        'bool',
        'Require instance families to be disjoint across splits',
    ),
    'frequency_penalty': ParamSpec('number', 'Frequency penalty', nullable=True),
    'max_design_time_s': ParamSpec(
        'number',
        'Maximum design duration in seconds',
        nullable=True,
        min_value=0,
        allow_unlimited=True,
        exclusive_min=True,
    ),
    'max_llm_calls': ParamSpec(
        'int',
        'Maximum model calls',
        nullable=True,
        min_value=0,
        allow_unlimited=True,
    ),
    'max_tokens': ParamSpec('int', 'Maximum response tokens', nullable=True, min_value=0),
    'model': ParamSpec('string', 'Model identifier'),
    'online_time_limit_s': ParamSpec(
        'number',
        'Maximum online solve duration in seconds',
        nullable=True,
        min_value=0,
        allow_unlimited=True,
        exclusive_min=True,
    ),
    'output_root': ParamSpec('string', 'Output directory'),
    'presence_penalty': ParamSpec('number', 'Presence penalty', nullable=True),
    'protocol': ParamSpec('string', 'Declared experiment protocol', nullable=True),
    'provider': ParamSpec('string', 'Model provider'),
    'provider_options': ParamSpec('mapping', 'Provider options'),
    'response_dir': ParamSpec('string', 'Offline response directory', nullable=True),
    'resume': ParamSpec('bool', 'Resume a checkpoint'),
    'seed': ParamSpec('int', 'Random seed', min_value=0),
    'task_name': ParamSpec('string', 'Design task name'),
    'temperature': ParamSpec('number', 'Sampling temperature', min_value=0),
    'test_instances': ParamSpec('list', 'Test instances', item_type=str),
    'time_limit': ParamSpec(
        'number',
        'Baseline solve duration in seconds',
        nullable=True,
        min_value=0,
        allow_unlimited=True,
        exclusive_min=True,
        applies_when='Design campaign runtime',
    ),
    'top_p': ParamSpec(
        'number',
        'Nucleus sampling probability',
        nullable=True,
        min_value=0,
        max_value=1,
    ),
    'tracking': ParamSpec('mapping', 'Experiment tracking settings'),
    'training_instances': ParamSpec('list', 'Training instances', item_type=str),
    'validation_instances': ParamSpec('list', 'Validation instances', item_type=str),
    'workflow': ParamSpec('string', 'Design workflow identifier'),
}


def validate_algorithm_config(config, workflow=None):
    """Validate field specifications and algorithm-owned configuration rules."""
    if workflow:
        workflow = resolve_algorithm(workflow)
    module_name = algorithm_spec(workflow).config_module if workflow else None
    hooks = import_module(module_name) if module_name else None
    if hooks is not None and hasattr(hooks, 'normalize_config'):
        config = hooks.normalize_config(config)
    allowed = COMMON_FIELDS | set(algorithm_spec(workflow).parameters) if workflow else ALL_FIELDS
    for key, value in config.items():
        if key not in allowed:
            suggestion = get_close_matches(str(key), sorted(allowed), n=1)
            hint = '; did you mean %s?' % suggestion[0] if suggestion else ''
            raise ValueError('Unknown configuration field for this workflow: %s%s' % (key, hint))
        if workflow:
            parameter = algorithm_spec(workflow).parameters.get(key, PARAMETERS.get(key))
            parameter.validate(key, value)
        elif key in COMMON_FIELDS or key == 'elite_size':
            PARAMETERS[key].validate(key, value)
        else:
            # CLI overrides are parsed before selecting a workflow. Accept a
            # value only if at least one declaring algorithm accepts it; the
            # selected algorithm is checked again after configuration merging.
            errors = []
            for spec in _SPECS.values():
                if key not in spec.parameters:
                    continue
                try:
                    spec.parameters[key].validate(key, value)
                    break
                except ValueError as exc:
                    errors.append(exc)
            else:
                raise errors[0]
    if config.get('elite_size', 1) > config.get('population_size', float('inf')):
        raise ValueError('elite_size cannot exceed population_size')
    if hooks is not None and hasattr(hooks, 'validate_config'):
        hooks.validate_config(config)
    return config


def validate_design_config(config, workflow=None):
    """Validate design configuration through the shared parameter engine."""
    return validate_algorithm_config(config, workflow)


def parse_override(text):
    """Parse an override using discovered configuration fields."""
    key, separator, raw = text.partition('=')
    if not separator or key in {'workflow', 'algorithm', 'seed', 'output_root', 'resume'}:
        raise ValueError('Use --set field=YAML; use dedicated options for workflow, seed, output, and resume')
    try:
        value = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ValueError('The --set value is not valid YAML') from exc
    validate_design_config({key: value})
    return key, value


def cli_overrides(args):
    """Read explicit entry-point overrides without discarding false or zero."""
    result = {key: value for key, value in vars(args).items() if key in ALL_FIELDS and value is not None}
    return dict(result, **getattr(args, 'config_overrides', {}))


def _merge(config, layer):
    if 'provider' in layer and str(layer['provider']).casefold() != str(config.get('provider')).casefold():
        for key in ('api_base_url', 'api_key', 'api_key_env', 'provider_options'):
            config.pop(key, None)
    config.update(layer)


def algorithm_defaults(name, section='workflow_defaults'):
    """Read algorithm-owned defaults for the next invocation."""
    name = resolve_algorithm(name)
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError('Invalid algorithm identifier: %s' % name)
    path = ALGORITHM_DIRECTORY / name / 'configs' / (name + '_defaults.yaml')
    if not path.exists():
        return {}
    payload = load_config_mapping(path)
    if payload.get('algorithm') != name:
        raise ValueError('Algorithm identifier does not match its defaults directory: %s' % path)
    values = payload.get(section, {})
    if not isinstance(values, dict):
        raise ValueError('Algorithm defaults must be a mapping: %s' % path)
    return dict(values)


def planner_config(name, overrides):
    """Validate planner parameters using the same declarations as workflows."""
    spec = algorithm_spec(name)
    name = spec.algorithm_id
    fields = spec.planner_parameters
    config = algorithm_defaults(name, 'planner_defaults')
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError('Planner parameters must be a mapping')
    config.update(overrides or {})
    for key, value in config.items():
        if key not in fields:
            raise ValueError('Unknown planner configuration field: %s' % key)
        fields[key].validate(key, value)
    if ('elite_size' in config and 'population_size' in config
            and config['elite_size'] > config['population_size']):
        raise ValueError('elite_size cannot exceed population_size')
    return config


def load_design_config(workflow=None, path=None, overrides=None, protocol_defaults=None, base_config=None):
    """Merge explicit base, algorithm, experiment, protocol, and CLI settings.

    Args:
        workflow: Selected workflow identifier.
        path: Optional experiment configuration path.
        overrides: Explicit command-line overrides.
        protocol_defaults: Selected protocol settings.
        base_config: Parsed service settings supplied by the caller.

    Returns:
        Validated effective configuration, without modifying caller mappings.
    """
    experiment = load_config_mapping(path) if path else {}
    selected = workflow or experiment.get('workflow') or experiment.get('algorithm')
    if not selected:
        raise ValueError('Select a workflow explicitly in the configuration or arguments')
    if selected not in WORKFLOW_FIELDS:
        raise ValueError('Unknown design algorithm: %s; available algorithms: %s' % (selected, ', '.join(WORKFLOW_FIELDS)))
    nested = experiment.pop('workflow_defaults', {})
    if not isinstance(nested, dict) or set(nested) - (WORKFLOW_FIELDS[selected] | {'elite_size'}):
        raise ValueError('workflow_defaults may contain only the selected algorithm parameters')
    experiment.update(nested)
    config = dict(base_config or {})
    config.update(algorithm_defaults(selected))
    _merge(config, experiment)
    # Only inherit protocol fields applicable to the selected algorithm.
    config.update({key: value for key, value in (protocol_defaults or {}).items()
                   if key in COMMON_FIELDS | WORKFLOW_FIELDS[selected]})
    _merge(config, overrides or {})
    config['workflow'] = selected
    missing = (WORKFLOW_FIELDS[selected] | BUDGET_FIELDS | {'provider', 'model', 'temperature', 'seed'}) - config.keys()
    if missing:
        groups = {
            'base': missing & {'provider', 'model', 'seed'},
            'algorithm (%s)' % selected: missing & (WORKFLOW_FIELDS[selected] | {'temperature'}),
            'base / protocol budget': missing & BUDGET_FIELDS,
        }
        details = '; '.join('%s: %s' % (layer, ', '.join(sorted(fields)))
                            for layer, fields in groups.items() if fields)
        raise ValueError('Missing required configuration fields by expected layer: ' + details)
    return validate_design_config(config, selected)


def validate_full_design_config(config):
    """Validate an explicit configuration without adding any defaults."""
    workflow = config.get('workflow')
    if workflow not in WORKFLOW_FIELDS:
        raise ValueError('Unknown design workflow: %s' % workflow)
    required = (WORKFLOW_FIELDS[workflow] | BUDGET_FIELDS | SAMPLING_FIELDS | {
        'workflow', 'provider', 'model', 'seed', 'training_instances',
        'validation_instances', 'test_instances', 'output_root', 'resume',
    })
    missing = required - config.keys()
    if missing:
        raise ValueError('Full configuration missing fields: %s; use resolve-config first'
                         % ', '.join(sorted(missing)))
    return validate_design_config(dict(config), workflow)


def load_full_design_config(path, output_root=None, seed=None):
    """Load a complete configuration without merging service or algorithm defaults."""
    if not path:
        raise ValueError('A full --config file is required; use resolve-config first')
    config = validate_full_design_config(load_config_mapping(path))
    if output_root is not None:
        config['output_root'] = output_root
    if seed is not None:
        config['seed'] = seed
    return validate_full_design_config(config)


def public_config(config):
    """Remove credentials from reviewable configurations, retaining environment names."""
    sensitive = {'api_key', 'authorization', 'password', 'access_token', 'token'}
    if isinstance(config, dict):
        from eos.base.llm import redact_api_url
        return {key: redact_api_url(value) if key.lower() in {'api_base_url', 'base_url'} and isinstance(value, str)
                else public_config(value)
                for key, value in config.items() if key.lower() not in sensitive}
    if isinstance(config, (list, tuple)):
        return [public_config(value) for value in config]
    return config


def parameter_specs(name):
    """Describe parameters using the same specifications as runtime validation."""
    algorithm = algorithm_spec(name)
    planner = algorithm.execution == 'planner'
    fields = (algorithm.planner_parameters if planner else
              {**{key: PARAMETERS[key] for key in COMMON_FIELDS}, **algorithm.parameters})
    defaults = algorithm_defaults(algorithm.algorithm_id,
                                  'planner_defaults' if planner else 'workflow_defaults')
    rows = []
    for key, spec in sorted(fields.items()):
        row = dict(
            name=key, type='string | list' if spec.kind == 'list' else spec.kind,
            nullable=spec.nullable, has_algorithm_default=key in defaults,
            description=spec.description + (
                '; -1 or null means unlimited' if spec.allow_unlimited else ''),
            applies_when='Planner runtime' if planner else spec.applies_when,
            min_value=spec.min_value, max_value=spec.max_value,
            exclusive_min=spec.exclusive_min, choices=spec.choices,
            allow_unlimited=spec.allow_unlimited,
        )
        if key in defaults:
            row['default'] = defaults[key]
        rows.append(row)
    return rows


# Derived views keep all entry points on the same discovered declarations.
_SPECS = discover_algorithms()
_ALIASES = {alias: spec.algorithm_id for spec in _SPECS.values()
            for alias in (spec.label, *spec.aliases)}
DEFAULT_ALGORITHMS = tuple(sorted(
    (spec for spec in _SPECS.values() if spec.default_order is not None),
    key=lambda spec: spec.default_order,
))
DEFAULT_ALGORITHM_IDS = tuple(spec.algorithm_id for spec in DEFAULT_ALGORITHMS)
BASELINE_NAMES = tuple(spec.algorithm_id for spec in _SPECS.values()
                       if spec.execution == 'planner')
WORKFLOW_FIELDS = {name: set(spec.parameters) for name, spec in _SPECS.items()
                   if spec.execution == 'workflow'}
ALL_FIELDS = COMMON_FIELDS | set().union(*WORKFLOW_FIELDS.values()) | {'elite_size'}
for _spec in _SPECS.values():
    for _name, _parameter in _spec.parameters.items():
        PARAMETERS.setdefault(_name, _parameter)
_KINDS = {'int': int, 'number': float, 'bool': bool, 'string': str,
          'mapping': dict, 'list': list}
PLANNER_FIELDS = {name: {key: _KINDS[param.kind]
                         for key, param in spec.planner_parameters.items()}
                  for name, spec in _SPECS.items() if spec.execution == 'planner'}
PLANNER_REQUIRED_FIELDS = {
    name: set(spec.planner_parameters) - set(spec.optional_planner_fields)
    for name, spec in _SPECS.items() if spec.execution == 'planner'
}
