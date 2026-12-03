"""测试已经保存的设计方案。"""

from __future__ import annotations

from eos.base.tracking import write_run_result

import argparse
import json
import os
import time
from typing import List
from eos.evaluation.benchmark import schedule_to_payload
from eos.evaluation.evaluator import metrics_from_validation, metrics_to_dict, validate_schedule
from eos.evaluation.benchmark import benchmark_frozen_design
from eos.evaluation.frozen_design import build_frozen_design_solver, missing_artifact_kinds
from eos.environment.planning.problem import PlanningProblem
from eos.base.models import load_instance
from eos.experiments.common import _write_json, _instance_paths
from eos.experiments.configuration import (
    apply_overrides, load_experiment, path_text, positive_number, seed_list, text_list,
)


def _evaluate_design_holdout(result, instance_paths: List[str], output_root: str, seed: int):
    """Evaluate frozen artifacts after workflow completion; test instances are not passed into the design process."""
    if not instance_paths:
        return
    artifacts = list(result.artifacts)
    try:
        missing = missing_artifact_kinds(
            result.workflow, [item for item in artifacts if item.status != 'invalid'],
        )
    except ValueError:
        missing = ['registered final-program format']
    if missing:
        _write_json(os.path.join(output_root, 'test_metrics.json'), {'workflow': result.workflow, 'status': 'no_evaluable_artifact', 'missing_artifact_kinds': missing, 'available_artifact_kinds': [item.kind for item in artifacts], 'results': []})
        return write_run_result(output_root, filename="test_result.json", kind="evaluation",
            protocol="local_holdout", algorithm=result.workflow, seed=seed, status="invalid",
            source_status="no_evaluable_artifact", error={"missing_artifact_kinds": missing},
            artifacts={"metrics": "test_metrics.json"})
    solver = build_frozen_design_solver(result.workflow, artifacts, seed)
    rows = []
    for instance_path in instance_paths:
        instance = load_instance(instance_path)
        problem = PlanningProblem(instance)
        started = time.perf_counter()
        try:
            schedule = solver(problem)
            runtime_s = time.perf_counter() - started
            validation = validate_schedule(problem, schedule)
            metrics = metrics_from_validation(problem.snapshot, schedule, validation, runtime_s)
            rows.append({'instance_path': instance_path, 'metrics': metrics_to_dict(metrics), 'valid': validation.valid, 'errors': list(validation.errors)})
            _write_json(os.path.join(output_root, 'test_schedules', instance.instance_id + '.json'), schedule_to_payload(instance, schedule, validation))
        except Exception as exc:
            rows.append({'instance_path': instance_path, 'valid': False, 'errors': ['Evaluation failed: %s: %s' % (type(exc).__name__, exc)]})
    _write_json(os.path.join(output_root, 'test_metrics.json'), {'workflow': result.workflow, 'test_instance_count': len(rows), 'results': rows})
    return write_run_result(output_root, filename="test_result.json", kind="evaluation",
        protocol="local_holdout", algorithm=result.workflow, seed=seed,
        status="complete" if all(r['valid'] for r in rows) else "partial",
        error=[r['errors'] for r in rows if r.get('errors')] or None, metrics=rows,
        artifacts={"metrics": "test_metrics.json", "schedules": "test_schedules"},
        cost={"instance_executions": len(rows), "solve_time_s":
              sum(r['metrics']['runtime_s'] for r in rows) if all('metrics' in r for r in rows) else None})


def command_benchmark_design(args: argparse.Namespace) -> None:
    """Resolve one frozen-evaluation config and execute the holdout benchmark."""
    config_path = getattr(args, 'config', None)
    required = {'design_root', 'test_instances', 'baselines', 'seeds', 'time_limit_s',
                'output_root', 'evaluate_design_instances', 'frozen_time_limit_s'}
    if config_path:
        config = load_experiment(config_path, required, optional={'workers', 'cpu_groups'})
    else:
        config = dict(design_root=None, test_instances=[], baselines=['greedy', 'ga', 'alns', 'milp'],
                      seeds=[1, 2, 3], time_limit_s=60.0, output_root='results/design_benchmark',
                      evaluate_design_instances=False, frozen_time_limit_s=None)
    config = apply_overrides(config, args, {
        'design_root': 'design_root', 'test_instances': 'test_instances', 'baselines': 'baselines',
        'seeds': 'seeds', 'time_limit': 'time_limit_s', 'output_root': 'output_root',
        'evaluate_design_instances': 'evaluate_design_instances',
        'frozen_time_limit_s': 'frozen_time_limit_s',
        'workers': 'workers', 'cpu_groups': 'cpu_groups',
    })
    if getattr(args, 'seed', None) is not None:
        config['seeds'] = [args.seed]
    for field in ('design_root', 'output_root'):
        path_text(config[field], field)
    positive_number(config['time_limit_s'], 'time_limit_s')
    if type(config['evaluate_design_instances']) is not bool:
        raise ValueError('evaluate_design_instances must be a boolean')
    config['seeds'] = seed_list(config['seeds'])
    config['baselines'] = text_list(config['baselines'], 'baselines', allow_empty=True)
    if len(set(config['baselines'])) != len(config['baselines']):
        raise ValueError('baselines must be unique')
    runtime_overrides = {}
    if config['frozen_time_limit_s'] is not None:
        runtime_overrides['time_limit_s'] = positive_number(config['frozen_time_limit_s'], 'frozen_time_limit_s')
    test_paths = text_list(config['test_instances'], 'test_instances', allow_empty=True)
    if not test_paths:
        with open(os.path.join(config['design_root'], 'design_request.json'), 'r', encoding='utf-8') as handle:
            request = json.load(handle)
        split = 'training_instances' if config['evaluate_design_instances'] else 'test_instances'
        test_paths = text_list(request.get(split, []), split)
    config['test_instances'] = test_paths
    _write_json(os.path.join(config['output_root'], 'used_config.json'), config)
    report = benchmark_frozen_design(
        design_root=config['design_root'], test_instance_paths=test_paths,
        output_root=config['output_root'], seeds=config['seeds'], baselines=config['baselines'],
        time_limit_s=config['time_limit_s'], allow_design_instances=config['evaluate_design_instances'],
        designed_runtime_overrides=runtime_overrides or None,
        workers=config.get('workers', 1), cpu_groups=config.get('cpu_groups'))
    print(json.dumps({'metrics_csv': report['metrics_file'], 'summary': report['summary']},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    raise SystemExit('Use python -m eos benchmark-design --config eos/experiments/configs/evaluate_design.yaml')
