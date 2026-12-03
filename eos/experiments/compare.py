"""比较传统调度算法。"""

from __future__ import annotations
import argparse
import json
import os
from eos.evaluation.protocols import get_protocol
from eos.base.algorithms import (
    BASELINE_NAMES,
    all_algorithms,
    default_algorithms,
    default_algorithm_names,
    planner_config,
    PLANNER_FIELDS,
    PLANNER_REQUIRED_FIELDS,
)
from eos.evaluation.benchmark import evaluate_instances
from eos.base.models import load_instance
from eos.experiments.common import _write_json
from eos.experiments.configuration import (
    apply_overrides, load_experiment, path_text, positive_number, seed_list, text_list,
)


def command_algorithms(args: argparse.Namespace) -> None:
    """查询默认或完整算法目录，并按需展示当前参数说明。"""
    rows = []
    for spec in (all_algorithms() if getattr(args, 'all', False) else default_algorithms()):
        rows.append({'algorithm': spec.algorithm_id, 'default': spec.algorithm_id in default_algorithm_names(), 'label': spec.label, 'family': spec.family, 'execution': spec.execution, 'planner': spec.planner, 'workflow': spec.workflow, 'description': spec.description, 'artifact_kinds': list(spec.artifact_kinds)})
    if getattr(args, 'parameters', False):
        from eos.base.algorithms import parameter_specs
        for row in rows:
            row['parameters'] = parameter_specs(row['algorithm'])
    if getattr(args, 'json', False):
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    print('Algorithm catalog: use `eos benchmark --methods` for planners and `eos design --workflow` for design workflows.')
    for row in rows:
        target = row['planner'] or row['workflow'] or row['algorithm']
        print('{algorithm} {label}: {execution}={target} · {description}'.format(target=target, **row))
        for parameter in row.get('parameters', []):
            print('  {name} ({type}): {description}; {applies_when}'.format(**parameter))


def _benchmark_config(args):
    """Resolve both single-instance and batch commands to one effective config."""
    config_path = getattr(args, 'config', None)
    if config_path:
        config = load_experiment(config_path, {
            'instances', 'methods', 'seeds', 'time_limit_s',
            'algorithm_parameters', 'output_root',
        }, optional={'protocol', 'workers', 'cpu_groups'})
    else:
        first = 'benchmark/instances/200-3/taskset_200-3_200_3_seed91000'
        second = 'benchmark/instances/200-3/taskset_200-3_200_3_seed91001'
        config = dict(instances=[first, second],
                      methods=['greedy', 'ga', 'alns', 'milp'], seeds=[0],
                      time_limit_s=60.0, output_root='results/benchmark')
        if getattr(args, 'command', None) == 'evaluate':
            config.update(instances=[first], output_root='results/evaluate')
    config = apply_overrides(config, args, {
        'instances': 'instances', 'methods': 'methods', 'seeds': 'seeds',
        'time_limit': 'time_limit_s', 'output_root': 'output_root', 'protocol': 'protocol',
        'workers': 'workers', 'cpu_groups': 'cpu_groups',
    })
    if getattr(args, 'instance', None) is not None:
        config['instances'] = [args.instance]
    if getattr(args, 'seed', None) is not None:
        config['seeds'] = [args.seed]
    config['instances'] = text_list(config['instances'], 'instances')
    config['methods'] = text_list(config['methods'], 'methods')
    config['seeds'] = seed_list(config['seeds'])
    methods = config['methods']
    if len(set(methods)) != len(methods) or set(methods) - set(BASELINE_NAMES):
        raise ValueError('methods must contain unique planner identifiers from: %s'
                         % ', '.join(BASELINE_NAMES))
    parameters = config.get('algorithm_parameters')
    if config_path:
        if not isinstance(parameters, dict) or set(parameters) != set(methods):
            raise ValueError('algorithm_parameters must contain exactly the selected methods')
        for method, values in parameters.items():
            if (not isinstance(values, dict)
                    or not PLANNER_REQUIRED_FIELDS[method] <= values.keys()
                    or values.keys() - set(PLANNER_FIELDS.get(method, {}))):
                raise ValueError('Incomplete or unknown parameters for %s' % method)
    config['algorithm_parameters'] = {
        method: planner_config(method, parameters[method] if parameters is not None else None)
        for method in methods
    }
    positive_number(config['time_limit_s'], 'time_limit_s')
    path_text(config['output_root'], 'output_root')
    return config


def command_evaluate(args: argparse.Namespace) -> None:
    """Run single-instance evaluation through the common benchmark pipeline."""
    command_benchmark(args)


def command_benchmark(args: argparse.Namespace) -> None:
    """Validate, record, and execute the effective baseline configuration."""
    config = _benchmark_config(args)
    protocol = get_protocol(config['protocol']) if config.get('protocol') else None
    instances = [load_instance(path) for path in config['instances']]
    output_root = config['output_root']
    _write_json(os.path.join(output_root, 'used_config.json'), config)
    if protocol is not None:
        _write_json(os.path.join(output_root, 'protocol.json'), {
            'name': protocol.name, 'paper_title': protocol.paper_title,
            'method_family': protocol.method_family, 'workflow': protocol.workflow,
            'profile': protocol.profile, 'coverage_status': protocol.coverage_status,
            'workflow_supported': protocol.workflow is not None and protocol.unsupported_reason is None,
            'unsupported_reason': protocol.unsupported_reason,
            'paper_capabilities': list(protocol.paper_capabilities),
            'implemented_capabilities': list(protocol.implemented_capabilities),
            'required_environment': dict(protocol.required_environment),
            'default_algorithm_catalog': list(default_algorithm_names()),
            'instances': config['instances'], 'methods': config['methods'],
            'seeds': config['seeds'], 'online_time_limit_s': config['time_limit_s'],
            'algorithm_parameters': config['algorithm_parameters'],
        })
    metrics, summaries = evaluate_instances(
        instances, config['methods'], output_root, seeds=config['seeds'],
        time_limit_s=config['time_limit_s'], method_configs=config['algorithm_parameters'],
        workers=config.get('workers', 1), cpu_groups=config.get('cpu_groups'))
    print(json.dumps({'protocol': protocol.name if protocol else None,
                      'metrics_csv': os.path.join(output_root, 'metrics.csv'),
                      'summary_json': os.path.join(output_root, 'summary.json'),
                      'runs': len(metrics), 'summary': summaries}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    raise SystemExit('Use python -m eos benchmark --config eos/experiments/configs/compare_baselines.yaml')
