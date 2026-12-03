"""用大模型设计调度算法。"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from eos.evaluation.protocols import get_protocol
from eos.base.artifacts import load_final_program
from eos.base.tracking import write_run_result
from eos.base.context import DesignBudget
from eos.base.context import DesignTask
from eos.base.context import check_run_directory
from eos.base.algorithms import (
    default_algorithm_names,
    create_algorithm,
    load_full_design_config,
    validate_full_design_config,
    public_config,
    cli_overrides,
    WORKFLOW_FIELDS,
    BUDGET_FIELDS,
    SAMPLING_FIELDS,
)
from eos.evaluation.benchmark import benchmark_frozen_design, _platform_source_digest
from eos.environment.planning.problem import PlanningProblem
from eos.environment.planning.task_spec import build_task_description
from eos.base.models import (
    instance_config_hash,
    load_instance,
    assert_disjoint_instance_splits,
)
from eos.experiments.common import _write_json, _arg_or_config, _configured_llm_client, _instance_paths, _absolute_paths
from eos.experiments.evaluate_design import _evaluate_design_holdout


@dataclass
class PreparedDesign:
    task: DesignTask
    workflow_options: dict
    run_options: dict
    test_paths: List[str]
    output_root: str
    seed: int
    algorithm: object
    request: dict = field(default_factory=dict)


@dataclass
class DesignRunResult:
    """Carry design, accounting and holdout results across experiment calls."""

    output_root: str
    request: dict
    summary: dict
    run_record: dict = field(default_factory=dict)
    artifacts: tuple = ()
    holdout: Optional[dict] = None
    error: Optional[Exception] = None

    @property
    def cost(self):
        return self.run_record.get('cost', {})


def load_design_run(output_root):
    """Load a completed historical run at the persistence boundary."""
    from eos.evaluation.frozen_design import load_design_output
    root, request, summary, artifacts = load_design_output(output_root)
    records = {}
    for name in ('run_result', 'test_result'):
        path = os.path.join(root, name + '.json')
        if os.path.exists(path):
            with open(path, encoding='utf-8') as handle:
                records[name] = json.load(handle)
    record = records.get('run_result', {})
    if record and (record.get('schema_version') != 1 or record.get('kind') != 'design'):
        raise ValueError('Invalid design accounting record')
    return DesignRunResult(root, request, summary, record, tuple(artifacts),
                           records.get('test_result'))


def execution_config(args):
    """Read complete settings and apply only explicitly supplied overrides."""
    config = load_full_design_config(args.config)
    config.update(cli_overrides(args))
    return validate_full_design_config(config)


def prepare_design(args: argparse.Namespace) -> PreparedDesign:
    """校验并解析配置，再准备实例、模型和可复现实验记录。"""
    config = execution_config(args)
    workflow, seed = config['workflow'], config['seed']
    args.workflow = workflow
    split_paths = {split: _absolute_paths(_instance_paths(config.get(name, '')))
                  for split, name in [('train', 'training_instances'), ('validation', 'validation_instances'), ('test', 'test_instances')]}
    if not split_paths['train']:
        raise ValueError('至少需要一个训练实例')
    output_root = os.path.abspath(os.path.expanduser(config.get('output_root', 'results/design')))
    check_run_directory(output_root, config.get('resume', False))
    response_dir = config.get('response_dir')
    if response_dir:
        response_dir = os.path.abspath(os.path.expanduser(response_dir))
    model = config['model']
    sampling = {key: config.get(key) for key in SAMPLING_FIELDS}
    sampling['max_tokens'] = sampling['max_tokens'] or None
    budget = DesignBudget(**{key: config[key] for key in BUDGET_FIELDS})
    workflow_options = {key: config[key] for key in WORKFLOW_FIELDS[workflow]}
    workflow_instance = create_algorithm(workflow, **workflow_options)
    require_family_disjoint = config.get('family_disjoint_splits', False)
    training = [PlanningProblem(load_instance(path)) for path in split_paths['train']]
    validation = [PlanningProblem(load_instance(path)) for path in split_paths['validation']]
    test_instances = [load_instance(path) for path in split_paths['test']]
    assert_disjoint_instance_splits({'train': training, 'validation': validation, 'test': test_instances}, require_family_disjoint=require_family_disjoint)
    task = DesignTask(name=config.get('task_name', 'satellite_scheduling'), training_problems=training,
                      validation_problems=validation, description=build_task_description(training, budget.online_time_limit_s),
                      require_family_disjoint=require_family_disjoint)
    llm_client, llm_config = _configured_llm_client(argparse.Namespace(), config, response_dir=response_dir)
    resolved = dict(config, **sampling, **llm_config, seed=seed, output_root=output_root,
                    response_dir=response_dir, training_instances=split_paths['train'],
                    validation_instances=split_paths['validation'], test_instances=split_paths['test'])
    request = dict(public_config(resolved), task=task.name, default_algorithm_catalog=list(default_algorithm_names()),
                   split_policy={'require_family_disjoint': require_family_disjoint}, budget=budget.to_dict(),
                   instance_hashes={split: [{'path': path, 'instance_id': instance.instance_id, 'sha256': instance_config_hash(instance)}
                                   for path, instance in zip(split_paths[split], instances)]
                                   for split, instances in [('train', [p.snapshot for p in training]),
                                                            ('validation', [p.snapshot for p in validation]), ('test', test_instances)]})
    metadata_hook = getattr(workflow_instance, 'request_metadata', None)
    if metadata_hook is not None:
        request.update(metadata_hook(config, llm_client))
    os.makedirs(output_root, exist_ok=True)
    _write_json(os.path.join(output_root, 'design_request.json'), request)
    _write_json(os.path.join(output_root, 'resolved_config.json'), public_config(config))
    run_options = dict(client=llm_client, model=model, output_dir=output_root, budget=budget, seed=seed, **sampling,
                       resume=config.get('resume', False), tracking_config=config)
    return PreparedDesign(task, workflow_options, run_options,
                          split_paths['test'], output_root, seed, workflow_instance, request)


def evaluate_design_result(setup: PreparedDesign, result):
    """Evaluate holdout data and return the same record that is persisted."""
    test_paths, output_root = setup.test_paths, setup.output_root
    status = result.status
    if status in {'invalid', 'incomplete'} and test_paths:
        _write_json(os.path.join(output_root, 'test_metrics.json'), {'status': 'skipped_invalid_design', 'reason': result.metadata.get('invalid_reason', 'No valid candidates obtained')})
        return write_run_result(output_root, filename='test_result.json', kind='evaluation',
            protocol='local_holdout', algorithm=result.workflow, seed=setup.seed,
            status='invalid' if status == 'invalid' else 'partial',
            source_status='skipped_invalid_design',
            error=result.metadata.get('invalid_reason'),
            cost={'llm_calls': 0, 'instance_executions': 0, 'solve_time_s': 0.0},
            artifacts={'metrics': 'test_metrics.json'})
    return _evaluate_design_holdout(result, test_paths, output_root, setup.seed)


def finish_design(setup: PreparedDesign, result) -> int:
    """Finish direct workflow examples using the shared holdout evaluator."""
    evaluate_design_result(setup, result)
    test_paths, output_root, status = setup.test_paths, setup.output_root, result.status
    print(json.dumps({'workflow': result.workflow, 'output_root': output_root, 'status': status, 'artifact_ids': [item.artifact_id for item in result.artifacts], 'metadata': result.metadata, 'test_metrics': os.path.join(output_root, 'test_metrics.json') if test_paths else None}, ensure_ascii=False, indent=2))
    return 2 if status in {'invalid', 'incomplete'} else 0


def run_design(args: argparse.Namespace) -> DesignRunResult:
    """Execute a design without CLI output or reading freshly written JSON."""
    setup = prepare_design(args)
    try:
        result = setup.algorithm.run(task=setup.task, **setup.run_options)
    except Exception as exc:
        return DesignRunResult(setup.output_root, setup.request,
            getattr(exc, 'design_summary', dict(workflow=args.workflow, status='failed')),
            getattr(exc, 'design_run_record', {}), error=exc)
    outcome = DesignRunResult(setup.output_root, setup.request, result.summary,
                              result.run_record, tuple(result.artifacts))
    try:
        outcome.holdout = evaluate_design_result(setup, result)
    except Exception as exc:
        outcome.error = exc
        outcome.holdout = write_run_result(setup.output_root,
            filename='test_result.json', kind='evaluation', protocol='local_holdout',
            algorithm=result.workflow, seed=setup.seed, status='failed',
            error={'type': type(exc).__name__, 'message': str(exc)})
    return outcome


def command_design(args: argparse.Namespace) -> int:
    """Run one design through the shared CLI and campaign execution path."""
    if getattr(args, 'print_config', False):
        config = execution_config(args)
        print(json.dumps(public_config(config), ensure_ascii=False, indent=2))
        return 0
    outcome = run_design(args)
    if outcome.error is not None:
        raise outcome.error
    summary = outcome.summary
    print(json.dumps(dict(workflow=summary['workflow'], output_root=outcome.output_root,
        status=summary['status'], artifact_ids=summary.get('artifact_ids', []),
        metadata=summary.get('metadata', {}),
        test_metrics=os.path.join(outcome.output_root, 'test_metrics.json')
        if outcome.request.get('test_instances') else None), ensure_ascii=False, indent=2))
    return 2 if outcome.summary['status'] in {'invalid', 'incomplete'} else 0


def _parse_seed_list(value: str, label: str) -> List[int]:
    try:
        seeds = [int(item.strip()) for item in (value or '').split(',') if item.strip()]
    except ValueError as exc:
        raise ValueError('%s must be comma-separated integers' % label) from exc
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('%s must be non-empty and non-duplicate' % label)
    return seeds


def _first_number(payload, names):
    if isinstance(payload, dict):
        for name in names:
            value = payload.get(name)
            if isinstance(value, (int, float)) and (not isinstance(value, bool)):
                return float(value)
        for value in payload.values():
            found = _first_number(value, names)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for value in payload:
            found = _first_number(value, names)
            if found is not None:
                return found
    return None


def _campaign_performance(metadata: Dict[str, object], split: str) -> Dict[str, object]:
    value = metadata.get(split)
    if not isinstance(value, dict) and split == 'training':
        value = metadata.get('best', {})
    if not isinstance(value, dict):
        value = {}
    reward = _first_number(value, ('mean_normalized_reward', 'mean_reward', 'normalized_profit', 'fitness'))
    legality = _first_number(value, ('legality_rate', 'valid_rate'))
    return {'metrics': value, 'mean_reward': reward, 'legality_rate': legality}


def _mean_available(rows: List[Dict[str, object]], field: str) -> Optional[float]:
    values = [float(row[field]) for row in rows if row.get(field) is not None]
    return statistics.mean(values) if values else None


def _protocol_instance_manifest(protocol, split_paths: Dict[str, List[str]]):
    """Verify protocol scenario profile/capabilities, and record instance hashes participating in the campaign."""
    manifest: Dict[str, List[Dict[str, object]]] = {}
    for (split, paths) in split_paths.items():
        rows = []
        for path in paths:
            absolute_path = os.path.abspath(os.path.expanduser(path))
            instance = load_instance(absolute_path)
            environment = instance.environment_config or {}
            actual_profile = environment.get('profile')
            if protocol.profile and actual_profile != protocol.profile:
                raise ValueError("Protocol %s requires %s profile; %s's profile is %s" % (protocol.name, protocol.profile, absolute_path, actual_profile))
            missing = [capability for (capability, required) in protocol.required_environment.items() if environment.get(capability) is not required]
            if missing:
                raise ValueError("Instance %s does not satisfy protocol %s's environment capabilities: %s" % (absolute_path, protocol.name, ', '.join(missing)))
            rows.append({'path': absolute_path, 'instance_id': instance.instance_id, 'family_id': instance.family_id, 'profile': actual_profile, 'sha256': instance_config_hash(instance)})
        manifest[split] = rows
    return manifest


def _cached_campaign_benchmark(benchmark_root: str, design_root: str, test_paths: List[str], seeds: List[int], baselines: List[str], time_limit_s: float) -> Optional[Dict[str, object]]:
    """Only reuse complete benchmark results where settings, holdout data, and frozen artifacts all match."""
    summary_path = os.path.join(benchmark_root, 'summary.json')
    manifest_path = os.path.join(benchmark_root, 'manifest.json')
    metrics_path = os.path.join(benchmark_root, 'metrics.csv')
    if not all((os.path.isfile(path) for path in (summary_path, manifest_path, metrics_path))):
        return None
    try:
        with open(summary_path, 'r', encoding='utf-8') as handle:
            summary = json.load(handle)
        with open(manifest_path, 'r', encoding='utf-8') as handle:
            manifest = json.load(handle)
        if not isinstance(summary, dict) or not isinstance(manifest, dict):
            return None
        # 算法实现改变后重新评测，避免将旧基线误当成当前结果。
        if manifest.get('platform_source_sha256') != _platform_source_digest():
            return None
        by_algorithm = summary.get('by_algorithm')
        if not isinstance(by_algorithm, list) or not any((isinstance(item, dict) and item.get('algorithm') == 'designed_algorithm' for item in by_algorithm)):
            return None
        expected_test_rows = []
        for path in test_paths:
            absolute_path = os.path.abspath(os.path.expanduser(path))
            instance = load_instance(absolute_path)
            expected_test_rows.append({'path': absolute_path, 'sha256': instance_config_hash(instance)})
        recorded_test_rows = [{'path': os.path.abspath(str(item.get('path', ''))), 'sha256': str(item.get('sha256', ''))} for item in manifest.get('test_instances', []) if isinstance(item, dict)]
        _, artifacts = load_final_program(design_root)
        expected_artifacts = [
            {'artifact_id': item.artifact_id, 'source_sha256': item.source_sha256}
            for item in artifacts
        ]
        recorded_baselines = manifest.get('baseline_methods')
        baseline_match = recorded_baselines == baselines
        if manifest.get('design_root') != os.path.abspath(design_root) or manifest.get('run_seeds') != seeds or (not baseline_match) or (float(manifest.get('baseline_time_limit_s', -1) if manifest.get('baseline_time_limit_s', -1) is not None else 'inf') != float(time_limit_s)) or (recorded_test_rows != expected_test_rows) or (manifest.get('design_artifacts') != expected_artifacts):
            return None
        return summary
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _write_campaign_result(output_root, summary):
    """汇总批量运行；成本仅在所有设计子运行均有实际记录时相加。"""
    rows = summary['runs']
    sources = [{'seed': row['design_seed'], 'design': row['status'],
                'benchmark': row.get('benchmark_status')} for row in rows]
    successful = [row for row in rows if row['status'] == 'complete' and row.get('artifact_ids')]
    status = ('complete' if len(successful) == len(rows) and
              all(row.get('benchmark_status') != 'failed' and row.get('holdout_status') not in {'failed', 'partial', 'invalid'} for row in rows) else
              'failed' if all(row['status'] == 'failed' for row in rows) else
              'invalid' if all(row['status'] == 'invalid' for row in rows) else 'partial')
    child_costs = [row.get('cost', {}) for row in rows]
    cost = {}
    for field in ('llm_calls', 'candidate_evaluations', 'design_time_s'):
        values = [item.get(field) for item in child_costs]
        cost[field] = sum(values) if values and all(
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            for value in values) else None
    errors = [{'seed': row['design_seed'], 'design': row.get('error'),
               'benchmark': row.get('benchmark_error')} for row in rows
              if row.get('error') or row.get('benchmark_error')]
    write_run_result(output_root, kind='batch', protocol='local_campaign',
        algorithm=summary['workflow'], status=status, source_status=sources,
        error=errors or None, metrics=summary, cost=cost,
        artifacts={'campaign_summary': 'campaign_summary.json',
                   'design_runs': [os.path.relpath(row['design_root'], output_root) for row in rows]})


def command_design_campaign(args: argparse.Namespace) -> None:
    """Run workflow with multiple independent design seeds, and reuse frozen artifact holdout benchmarks."""
    campaign_config = execution_config(args)
    required = {'design_seeds', 'benchmark_seeds', 'baselines', 'time_limit'}
    missing = required - campaign_config.keys()
    if missing:
        raise ValueError('Full campaign configuration missing fields: %s'
                         % ', '.join(sorted(missing)))
    protocol_name = campaign_config.get('protocol')
    protocol = get_protocol(protocol_name) if protocol_name else None
    if protocol is not None and protocol.unsupported_reason:
        raise ValueError('Protocol %s currently does not support design-campaign: %s' % (protocol.name, protocol.unsupported_reason))
    workflow = campaign_config['workflow']
    args.resume = campaign_config.get('resume', False)
    design_seed_text = args.design_seeds
    if design_seed_text is None:
        design_seed_text = campaign_config['design_seeds']
    benchmark_seed_text = args.benchmark_seeds
    if benchmark_seed_text is None:
        benchmark_seed_text = campaign_config['benchmark_seeds']
    design_seeds = _parse_seed_list(','.join(map(str, design_seed_text)) if isinstance(design_seed_text, list) else str(design_seed_text), '--design-seeds')
    benchmark_seeds = _parse_seed_list(','.join(map(str, benchmark_seed_text)) if isinstance(benchmark_seed_text, list) else str(benchmark_seed_text), '--benchmark-seeds')
    budget_names = tuple(sorted(BUDGET_FIELDS | (set(protocol.design_budget) & WORKFLOW_FIELDS[workflow] if protocol else set())))
    sampling_names = tuple(sorted(SAMPLING_FIELDS))
    resolved_budget = {name: campaign_config[name] for name in budget_names}
    resolved_sampling = {name: campaign_config.get(name) for name in sampling_names}
    resolved_workflow_options = {name: campaign_config[name] for name in WORKFLOW_FIELDS[workflow]}
    time_limit_s = getattr(args, 'time_limit', None)
    if time_limit_s is None:
        time_limit_s = campaign_config['time_limit']
    if time_limit_s is None or float(time_limit_s) == -1:
        time_limit_s = float('inf')
    baseline_text = getattr(args, 'baselines', None)
    if baseline_text is None:
        baseline_text = campaign_config.get('baselines', 'greedy,ga,alns,milp')
    if isinstance(baseline_text, (list, tuple)):
        baseline_list = [str(item).strip() for item in baseline_text if str(item).strip()]
    else:
        baseline_list = [item.strip() for item in str(baseline_text).split(',') if item.strip()]
    split_paths = {split: _instance_paths(_arg_or_config(args, name, campaign_config, default)) for (split, name, default) in (('train', 'training_instances', ''), ('validation', 'validation_instances', ''), ('test', 'test_instances', ''))}
    campaign_test_instances = split_paths['test']
    protocol_instance_hashes = _protocol_instance_manifest(protocol, split_paths) if protocol is not None else None
    protocol_report = None
    if protocol is not None:
        protocol_report = {'name': protocol.name, 'paper_title': protocol.paper_title, 'method_family': protocol.method_family, 'workflow': workflow, 'workflow_supported': protocol.workflow is not None and workflow == protocol.workflow, 'coverage_status': protocol.coverage_status, 'profile': protocol.profile, 'paper_capabilities': list(protocol.paper_capabilities), 'implemented_capabilities': list(protocol.implemented_capabilities), 'required_environment': dict(protocol.required_environment), 'design_seeds': design_seeds, 'benchmark_seeds': benchmark_seeds, 'design_budget': resolved_budget, 'sampling': resolved_sampling, 'workflow_options': resolved_workflow_options, 'benchmark_time_limit_s': float(time_limit_s), 'baseline_methods': list(baseline_list), 'instance_hashes': protocol_instance_hashes, 'overrides': {'workflow': args.workflow is not None and workflow != protocol.workflow, 'design_seeds': args.design_seeds is not None, 'benchmark_seeds': args.benchmark_seeds is not None, 'budget': {name: getattr(args, name, None) is not None for name in budget_names}, 'sampling': {name: getattr(args, name, None) is not None for name in sampling_names}, 'benchmark_time_limit_s': getattr(args, 'time_limit', None) is not None}}
    output_root = os.path.abspath(str(_arg_or_config(args, 'output_root', campaign_config, 'results/design_campaign')))
    run_roots = [os.path.join(output_root, 'seed_%d' % seed) for seed in design_seeds]
    existing_results = [path for path in run_roots if os.path.isfile(os.path.join(path, 'design_result.json'))]
    if existing_results and (not args.resume):
        raise ValueError('campaign will overwrite existing design results, please use a new --output-root: %s' % ', '.join(existing_results))

    outcomes = {}

    def benchmark_row(row, run_root):
        successful = row.get('status') == 'complete' and bool(row.get('artifact_ids'))
        if successful:
            try:
                outcome = outcomes[run_root]
                request = outcome.request
                test_paths = _instance_paths(args.test_instances)
                if getattr(args, 'evaluate_design_instances', False):
                    test_paths = list(request.get('training_instances', []))
                if not test_paths:
                    recorded = request.get('test_instances', [])
                    test_paths = [str(item) for item in recorded] if isinstance(recorded, list) else _instance_paths(recorded)
                if not test_paths:
                    row['benchmark_status'] = 'skipped_no_test_instances'
                else:
                    benchmark_root = os.path.join(run_root, 'benchmark')
                    cached_summary = _cached_campaign_benchmark(benchmark_root, run_root, test_paths, benchmark_seeds, baseline_list, float(time_limit_s)) if args.resume else None
                    if cached_summary is None:
                        report = benchmark_frozen_design(design_root=run_root, test_instance_paths=test_paths, output_root=benchmark_root, seeds=tuple(benchmark_seeds), baselines=tuple(baseline_list), time_limit_s=float(time_limit_s),
                            design_output=(run_root, outcome.request, outcome.summary, outcome.artifacts),
                            allow_design_instances=getattr(args, 'evaluate_design_instances', False))
                        benchmark_summary = report['summary']
                    else:
                        benchmark_summary = cached_summary
                    design_metrics = next((item for item in benchmark_summary['by_algorithm'] if item.get('algorithm') == 'designed_algorithm'), {})
                    row['benchmark_status'] = 'complete'
                    row['benchmark_root'] = benchmark_root
                    row['benchmark'] = design_metrics
            except Exception as exc:
                row['benchmark_status'] = 'failed'
                row['benchmark_error'] = '%s: %s' % (type(exc).__name__, exc)
    rows: List[Dict[str, object]] = []
    for (seed, run_root) in zip(design_seeds, run_roots):
        run_args = argparse.Namespace(**vars(args))
        run_args.seed = seed
        run_args.output_root = run_root
        run_args.workflow = workflow
        for (name, value) in resolved_budget.items():
            setattr(run_args, name, value)
        for (name, value) in resolved_sampling.items():
            setattr(run_args, name, value)
        for (name, value) in resolved_workflow_options.items():
            setattr(run_args, name, value)
        run_args.time_limit = float(time_limit_s) if math.isfinite(float(time_limit_s)) else -1
        result_path = os.path.join(run_root, 'design_result.json')
        checkpoint_path = os.path.join(run_root, 'checkpoint.json')
        result = None
        outcome = None
        if args.resume and os.path.isfile(result_path):
            try:
                saved_outcome = load_design_run(run_root)
                saved_result = saved_outcome.summary
                if saved_result.get('status') == 'complete' and saved_result.get('artifact_ids'):
                    result = saved_result
                    outcome = saved_outcome
            except (OSError, ValueError, AttributeError):
                pass
        run_args.resume = bool(args.resume and result is None and os.path.isfile(checkpoint_path))
        run_args.response_dir = campaign_config.get('response_dir')
        if run_args.response_dir:
            run_args.response_dir = str(run_args.response_dir).replace('{seed}', str(seed))
            run_args.config_overrides = dict(getattr(run_args, 'config_overrides', {}), response_dir=run_args.response_dir)
        row: Dict[str, object] = {'design_seed': seed, 'design_root': run_root, 'status': 'failed'}
        try:
            if result is None:
                if os.path.isfile(result_path):
                    os.remove(result_path)
                outcome = run_design(run_args)
                result = outcome.summary
            outcomes[run_root] = outcome
            row['cost'] = outcome.cost
            if outcome.holdout is not None:
                row['holdout_status'] = outcome.holdout['status']
            if outcome.error is not None:
                row['error'] = '%s: %s' % (type(outcome.error).__name__, outcome.error)
            metadata = result.get('metadata', {})
            metadata = metadata if isinstance(metadata, dict) else {}
            row.update({'status': str(result.get('status', 'failed')), 'workflow': str(result.get('workflow', workflow)), 'artifact_ids': list(result.get('artifact_ids', [])), 'budget_used': {'calls': int(result.get('calls', 0)), 'generations': int(result.get('generations', 0)), 'evaluations': int(result.get('evaluations', 0)), 'elapsed_s': float(result.get('elapsed_s', 0.0))}, 'budget_limit': result.get('budget', {}), 'training': _campaign_performance(metadata, 'training'), 'validation': _campaign_performance(metadata, 'validation')})
            if not {'calls', 'generations', 'evaluations', 'elapsed_s'} <= result.keys():
                row.pop('budget_used', None)
        except Exception as exc:
            row['error'] = '%s: %s' % (type(exc).__name__, exc)
        if not getattr(args, 'select_best_design', False):
            benchmark_row(row, run_root)
        rows.append(row)
    successful_rows = [row for row in rows if row.get('status') == 'complete' and row.get('artifact_ids')]
    if getattr(args, 'select_best_design', False) and successful_rows:
        selected = max(successful_rows, key=lambda item: (float(item['training'].get('legality_rate') or 0), float(item['training'].get('mean_reward') or 0), -item['design_seed']))
        for item in successful_rows:
            item['selected_for_benchmark'] = item is selected
        benchmark_row(selected, selected['design_root'])
    measured_rows = [row for row in rows if isinstance(row.get('budget_used'), dict)]
    summary = {'schema_version': 1, 'workflow': workflow, 'default_algorithm_catalog': list(default_algorithm_names()), 'design_seeds': design_seeds, 'benchmark_seeds': benchmark_seeds, 'baseline_methods': list(baseline_list), 'design_count': len(rows), 'success_count': len(successful_rows), 'success_rate': len(successful_rows) / float(len(rows)), 'budget': {'total_calls': sum((row['budget_used']['calls'] for row in measured_rows)), 'total_generations': sum((row['budget_used']['generations'] for row in measured_rows)), 'total_evaluations': sum((row['budget_used']['evaluations'] for row in measured_rows)), 'total_elapsed_s': sum((row['budget_used']['elapsed_s'] for row in measured_rows)), 'mean_calls': _mean_available([{'value': row['budget_used']['calls']} for row in measured_rows], 'value'), 'mean_generations': _mean_available([{'value': row['budget_used']['generations']} for row in measured_rows], 'value'), 'mean_evaluations': _mean_available([{'value': row['budget_used']['evaluations']} for row in measured_rows], 'value'), 'mean_elapsed_s': _mean_available([{'value': row['budget_used']['elapsed_s']} for row in measured_rows], 'value')}, 'mean_training_reward': _mean_available([row['training'] for row in successful_rows], 'mean_reward'), 'mean_training_legality_rate': _mean_available([row['training'] for row in successful_rows], 'legality_rate'), 'mean_validation_reward': _mean_available([row['validation'] for row in successful_rows], 'mean_reward'), 'mean_validation_legality_rate': _mean_available([row['validation'] for row in successful_rows], 'legality_rate'), 'mean_benchmark_normalized_profit': _mean_available([row['benchmark'] for row in rows if row.get('benchmark_status') == 'complete'], 'mean_normalized_profit'), 'yield_adjusted_mean_benchmark_normalized_profit': sum((float(row.get('benchmark', {}).get('mean_normalized_profit', 0.0)) for row in rows if row.get('benchmark_status') == 'complete')) / float(len(rows)) if campaign_test_instances else None, 'benchmark_success_count': sum((row.get('benchmark_status') == 'complete' for row in rows)), 'protocol': protocol_report, 'runs': rows}
    os.makedirs(output_root, exist_ok=True)
    if protocol_report is not None:
        _write_json(os.path.join(output_root, 'protocol.json'), protocol_report)
    summary_path = os.path.join(output_root, 'campaign_summary.json')
    _write_json(summary_path, summary)
    _write_campaign_result(output_root, summary)
    print(json.dumps({'campaign_summary': summary_path, 'design_count': summary['design_count'], 'success_count': summary['success_count'], 'success_rate': summary['success_rate'], 'mean_training_reward': summary['mean_training_reward'], 'mean_validation_reward': summary['mean_validation_reward']}, ensure_ascii=False, indent=2))



if __name__ == '__main__':
    raise SystemExit('Use python -m eos design --config <experiment.yaml>')
