"""Test saved programs and traditional solvers across instances and seeds."""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import math
import os
import platform
import random
import re
import statistics
import time
from collections import defaultdict
from dataclasses import replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..base.algorithms import BASELINE_NAMES, default_algorithm_names, solve_baseline
from ..base.models import (
    AlgorithmArtifact, Instance, Metrics, Schedule,
    assert_disjoint_instance_splits, instance_config_hash, load_instance,
)
from ..base.tracking import write_run_result
from ..environment.planning.problem import PlanningProblem
from .frozen_design import build_frozen_design_solver, load_design_output
from .evaluator import metrics_from_validation, metrics_to_dict, validate_schedule
from .parallel import BatchExecutor


def _solve_batch_group(job):
    """Execute one instance/seed group; queue and setup time precede solver clocks."""
    problem = PlanningProblem(job['instance'])
    solver = job.get('solver')
    if job.get('workflow') and solver is None:
        solver = build_frozen_design_solver(job['workflow'], job['artifacts'], job['seed'],
                                           time_limit_s=job['designed_limit'])
    runs = {}
    for method in job['methods']:
        started = time.perf_counter()
        error = ''
        try:
            if method == 'designed_algorithm':
                schedule = solver(problem)
            else:
                schedule = solve_baseline(problem, method, seed=job['seed'],
                    time_limit_s=job['time_limit_s'], parameters=job.get('parameters', {}).get(method))
        except Exception as exc:
            if job.get('fail_fast'):
                return dict(runs=runs, failed_method=method, exception=exc)
            error = '%s: %s' % (type(exc).__name__, exc)
            schedule = Schedule([-1], method, seed=job['seed'], status='failed',
                                backend='evaluation_error')
        runtime_s = time.perf_counter() - started
        validation = validate_schedule(problem, schedule)
        # The report travels explicitly; do not pickle private execution receipts.
        runs[method] = dict(schedule=replace(schedule), runtime_s=runtime_s,
                            validation=validation, error=error)
    return dict(runs=runs)


def schedule_to_payload(instance: Instance, schedule: Schedule, validation=None) -> Dict[str, object]:
    if validation is None:
        validation = validate_schedule(PlanningProblem(instance), schedule)
    return {
        "instance_id": instance.instance_id,
        "method": schedule.method,
        "backend": schedule.backend,
        "status": schedule.status,
        "selected_candidate_ids": list(schedule.selected_candidate_ids),
        "start_times_s": {
            str(candidate_id): float(start_s)
            for candidate_id, start_s in schedule.start_times_s.items()
        },
        "validation": {
            "valid": validation.valid,
            "errors": validation.errors,
            "selected_profit": validation.selected_profit,
            "visits_by_task": validation.visits_by_task,
        },
    }


def _write_rows(path: str, rows: Sequence[Mapping[str, object]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_metrics(metrics: Iterable[Metrics]) -> List[Dict[str, object]]:
    grouped: Dict[str, List[Metrics]] = defaultdict(list)
    for item in metrics:
        grouped[item.method].append(item)
    summaries: List[Dict[str, object]] = []
    for method in sorted(grouped):
        values = grouped[method]
        profits = [item.total_profit for item in values]
        runtimes = [item.runtime_s for item in values]
        completion = [item.revisit_completion_rate for item in values]
        mean_profit = sum(profits) / len(profits)
        summaries.append(
            {
                "method": method,
                "instances": len(values),
                "valid_rate": sum(item.valid for item in values) / len(values),
                "mean_profit": mean_profit,
                "std_profit": math.sqrt(
                    sum((value - mean_profit) ** 2 for value in profits) / len(profits)
                ),
                "mean_runtime_s": sum(runtimes) / len(runtimes),
                "mean_revisit_completion_rate": sum(completion) / len(completion),
                "min_profit": min(profits),
                "max_profit": max(profits),
            }
        )
    return summaries


def evaluate_instances(
    instances: Sequence[Instance],
    methods: Sequence[str],
    output_root: str,
    seeds: Sequence[int] = (0,),
    time_limit_s: float = 60.0,
    method_configs: Optional[Mapping[str, object]] = None,
    *, workers: int = 1, cpu_groups=None,
) -> Tuple[List[Metrics], List[Dict[str, object]]]:
    """Evaluate multiple registered algorithms on the same batch of instances, and save per-instance results."""
    method_configs = method_configs or {}
    all_metrics: List[Metrics] = []
    source_statuses = []
    os.makedirs(os.path.join(output_root, "schedules"), exist_ok=True)
    jobs = [dict(instance=instance, seed=int(seed), methods=list(methods),
                 time_limit_s=float(time_limit_s), parameters=method_configs, fail_fast=True)
            for instance in instances for seed in seeds]
    batch = BatchExecutor(workers, cpu_groups)
    try:
        with batch:
            for job, result in zip(jobs, batch.map(_solve_batch_group, jobs)):
                instance, seed = job['instance'], job['seed']
                runs = result['runs']
                reference = runs.get('milp', {}).get('validation')
                reference_profit = reference.selected_profit if reference and reference.valid else None
                for method, run in runs.items():
                    schedule, validation = run['schedule'], run['validation']
                    source_statuses.append(schedule.status)
                    schedule_path = os.path.join(output_root, 'schedules',
                        '%s_%s_seed%s.json' % (instance.instance_id, method, seed))
                    _write_json(schedule_path, schedule_to_payload(instance, schedule, validation))
                    all_metrics.append(metrics_from_validation(instance, schedule, validation,
                        run['runtime_s'], milp_profit=reference_profit))
                if 'exception' in result:
                    exc = result['exception']
                    write_run_result(output_root, kind='batch', protocol='traditional',
                        algorithms=methods, seed=list(seeds), status='failed', source_status='exception',
                        error={'type': type(exc).__name__, 'message': str(exc),
                               'algorithm': result['failed_method'], 'instance_id': instance.instance_id,
                               'seed': seed})
                    raise exc
    finally:
        _write_json(os.path.join(output_root, 'execution_resources.json'),
                    dict(**batch.resources, groups=batch.events))

    rows = [metrics_to_dict(item) for item in all_metrics]
    summaries = summarize_metrics(all_metrics)
    _write_rows(os.path.join(output_root, "metrics.csv"), rows)
    with open(os.path.join(output_root, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summaries, handle, ensure_ascii=False, indent=2)
    write_run_result(output_root, kind="batch", protocol="traditional",
        algorithms=methods, status="complete" if all(m.valid for m in all_metrics) else "partial",
        source_status=source_statuses, seed=list(seeds), artifacts={"metrics": "metrics.csv", "summary": "summary.json", "schedules": "schedules", "execution_resources": "execution_resources.json"},
        metrics=summaries, cost={"instance_executions": len(all_metrics),
                               "solve_time_s": sum(m.runtime_s for m in all_metrics)})
    return all_metrics, summaries


def _write_json(path: str, payload: object) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def _resolve_paths(paths: Iterable[str]) -> List[str]:
    return [os.path.abspath(os.path.expanduser(str(path))) for path in paths if str(path).strip()]


def _load_split(paths: Sequence[str]):
    instances = [load_instance(path) for path in paths]
    rows = [
        {
            "path": path,
            "instance_id": instance.instance_id,
            "family_id": instance.family_id,
            "instance_seed": int(instance.seed),
            "sha256": instance_config_hash(instance),
        }
        for path, instance in zip(paths, instances)
    ]
    return instances, rows


def _verify_recorded_hashes(
    request: Mapping[str, Any], split_name: str, rows, require_all: bool = True
) -> bool:
    recorded = request.get("instance_hashes", {}).get(split_name)
    if not recorded:
        return False
    expected = {
        os.path.abspath(os.path.expanduser(str(item.get("path")))): str(item.get("sha256"))
        for item in recorded
    }
    verified = 0
    for row in rows:
        saved_hash = expected.get(os.path.abspath(row["path"]))
        if saved_hash is None:
            if require_all:
                raise ValueError("Design manifest missing %s instance hash: %s" % (split_name, row["path"]))
            continue
        if saved_hash != row["sha256"]:
            raise ValueError("%s instance content changed after design: %s" % (split_name, row["path"]))
        verified += 1
    return bool(rows) and verified == len(rows)


def _algorithm_digest(artifacts: Sequence[AlgorithmArtifact]) -> str:
    payload = [
        {
            "artifact_id": item.artifact_id,
            "kind": item.kind,
            "source_sha256": item.source_sha256,
        }
        for item in artifacts
    ]
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _platform_source_digest() -> str:
    source_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    digest = hashlib.sha256()
    example_root = os.path.join(os.path.dirname(source_root), "example")
    for package, root in (("eos", source_root), ("example", example_root)):
        if not os.path.isdir(root):
            continue
        for current_root, directories, filenames in os.walk(root):
            directories[:] = sorted(name for name in directories if name != "__pycache__")
            for filename in sorted(filenames):
                if not filename.endswith((".py", ".yaml", ".yml")):
                    continue
                path = os.path.join(current_root, filename)
                relative = package + "/" + os.path.relpath(path, root).replace(os.sep, "/")
                with open(path, "rb") as handle:
                    content = handle.read()
                digest.update(relative.encode("utf-8"))
                digest.update(b"\0")
                digest.update(content)
    return digest.hexdigest()


def _baseline_digest(method: str, time_limit_s: float, platform_digest: str) -> str:
    solve_source = inspect.getsource(solve_baseline)
    payload = {
        "method": method,
        "time_limit_s": float(time_limit_s),
        "planner_solve_source": solve_source,
        "platform_source_sha256": platform_digest,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_") or "item"


def _mean_std(values: Sequence[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = statistics.mean(values)
    return float(mean), float(statistics.pstdev(values))


def _bootstrap_mean_ci(
    values: Sequence[float],
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> Tuple[Optional[float], Optional[float]]:
    """Return percentile bootstrap interval for the mean; do not fake interval for a single statistical unit."""
    if len(values) < 2:
        return None, None
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if resamples < 1:
        raise ValueError("resamples must be positive")

    rng = random.Random(int(seed))
    count = len(values)
    means = sorted(
        sum(values[rng.randrange(count)] for _ in range(count)) / float(count)
        for _ in range(int(resamples))
    )

    def percentile(probability: float) -> float:
        position = probability * (len(means) - 1)
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        fraction = position - lower
        return means[lower] * (1.0 - fraction) + means[upper] * fraction

    tail = (1.0 - confidence) / 2.0
    return float(percentile(tail)), float(percentile(1.0 - tail))


def _summaries(rows: Sequence[Mapping[str, Any]], design_label: str, baselines: Sequence[str]):
    grouped: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["algorithm"])].append(row)
    by_algorithm = []
    for algorithm in sorted(grouped):
        group = grouped[algorithm]
        normalized = [float(row["normalized_profit"]) for row in group]
        runtime = [float(row["runtime_s"]) for row in group]
        # Each instance first takes the mean of run seeds to avoid instances with more runs changing instance weights.
        per_instance: Dict[str, List[float]] = defaultdict(list)
        for row in group:
            per_instance[str(row["instance_hash"])].append(float(row["normalized_profit"]))
        instance_means = [statistics.mean(values) for values in per_instance.values()]
        mean_norm, std_norm = _mean_std(normalized)
        mean_instance_norm, std_instance_norm = _mean_std(instance_means)
        mean_runtime, std_runtime = _mean_std(runtime)
        by_algorithm.append({
            "algorithm": algorithm,
            "runs": len(group),
            "instances": len(per_instance),
            "valid_rate": sum(bool(row["valid"]) for row in group) / float(len(group)),
            "mean_normalized_profit": mean_norm,
            "std_normalized_profit": std_norm,
            "mean_instance_normalized_profit": mean_instance_norm,
            "std_instance_normalized_profit": std_instance_norm,
            "mean_runtime_s": mean_runtime,
            "std_runtime_s": std_runtime,
            "mean_revisit_completion_rate": statistics.mean(
                float(row["revisit_completion_rate"]) for row in group
            ),
        })

    indexed = {
        (str(row["algorithm"]), str(row["instance_hash"]), int(row["run_seed"])): row
        for row in rows
    }
    paired = []
    for baseline in baselines:
        deltas = []
        deltas_by_instance: Dict[str, List[float]] = defaultdict(list)
        design_rows = [row for row in rows if row["algorithm"] == design_label]
        for row in design_rows:
            comparison = indexed.get((baseline, str(row["instance_hash"]), int(row["run_seed"])))
            if comparison is not None:
                delta = (
                    float(row["normalized_profit"])
                    - float(comparison["normalized_profit"])
                )
                deltas.append(delta)
                deltas_by_instance[str(row["instance_hash"])].append(delta)
        if deltas:
            mean_delta, std_delta = _mean_std(deltas)
            instance_deltas = [
                statistics.mean(values) for values in deltas_by_instance.values()
            ]
            ci_low, ci_high = _bootstrap_mean_ci(instance_deltas)
            paired.append({
                "design_algorithm": design_label,
                "baseline": baseline,
                "pairs": len(deltas),
                "mean_normalized_profit_delta": mean_delta,
                "std_normalized_profit_delta": std_delta,
                "design_win_rate": sum(delta > 0.0 for delta in deltas) / float(len(deltas)),
                "instances": len(instance_deltas),
                "mean_instance_normalized_profit_delta": statistics.mean(instance_deltas),
                "bootstrap_95_ci_instance_mean": [ci_low, ci_high],
                "ci_method": "percentile bootstrap; resample holdout instances",
                "ci_resamples": 2000,
                "ci_seed": 0,
            })
    return {"by_algorithm": by_algorithm, "paired_design_minus_baseline": paired}


def benchmark_frozen_design(
    design_root: str,
    test_instance_paths: Sequence[str],
    output_root: str,
    seeds: Sequence[int],
    baselines: Sequence[str],
    time_limit_s: float = 60.0,
    allow_design_instances: bool = False,
    designed_runtime_overrides: Mapping[str, Any] = None,
    design_output=None,
    *, workers: int = 1, cpu_groups=None,
) -> Dict[str, Any]:
    """Compare frozen design artifacts with traditional algorithms under the same holdout set and random seed."""
    if not test_instance_paths:
        raise ValueError("Benchmark evaluation requires at least one holdout instance")
    if not seeds or len(set(int(seed) for seed in seeds)) != len(seeds):
        raise ValueError("Run seeds must be non-empty and cannot be duplicated")
    if len(set(baselines)) != len(baselines):
        raise ValueError("Traditional baselines cannot be duplicated")
    if time_limit_s <= 0.0:
        raise ValueError("--time-limit must be greater than zero")
    unknown = sorted(set(baselines) - set(BASELINE_NAMES) - {'greedy_profit'})
    if unknown:
        raise ValueError("Unknown traditional baseline: %s" % ", ".join(unknown))

    if design_output is None:
        design_root, request, result, artifacts = load_design_output(design_root)
    else:
        root, request, result, artifacts = design_output
        design_root = os.path.abspath(design_root)
        if os.path.abspath(root) != design_root:
            raise ValueError("Design output directory mismatch")
        if request.get("workflow", result.get("workflow")) != result.get("workflow"):
            raise ValueError("Design output workflow mismatch")
        if list(result.get("artifact_ids", [])) != [item.artifact_id for item in artifacts]:
            raise ValueError("Design output artifact identifiers mismatch")
    if designed_runtime_overrides:
        if set(designed_runtime_overrides) - {"time_limit_s"}:
            raise ValueError("Unsupported frozen run parameter override")
        artifacts = [replace(item, metadata={**item.metadata, "runtime": {
            **item.metadata.get("runtime", {}), **designed_runtime_overrides}}) for item in artifacts]
    test_paths = _resolve_paths(test_instance_paths)
    test_instances, test_rows = _load_split(test_paths)
    train_paths = _resolve_paths(request.get("training_instances", []))
    validation_paths = _resolve_paths(request.get("validation_instances", []))
    if not train_paths:
        raise ValueError("Design manifest has no training instance path, cannot verify data split")
    train_instances, train_rows = _load_split(train_paths)
    validation_instances, validation_rows = _load_split(validation_paths)
    split_policy = request.get("split_policy", {})
    require_family_disjoint = bool(
        split_policy.get("require_family_disjoint", False)
        if isinstance(split_policy, Mapping)
        else False
    )
    if allow_design_instances:
        if set(test_paths) != set(train_paths):
            raise ValueError("Design instance evaluation must use exactly all training instances")
    else:
        assert_disjoint_instance_splits({
            "train": train_instances,
            "validation": validation_instances,
            "test": test_instances,
        }, require_family_disjoint=require_family_disjoint)
    train_hashes_verified = _verify_recorded_hashes(request, "train", train_rows)
    validation_hashes_verified = _verify_recorded_hashes(request, "validation", validation_rows)
    # Test set allows explicit replacement on command line; paths declared during design must still be verified,
    # newly provided holdout paths are recorded by this manifest as not verified with the design manifest.
    test_hashes_verified = _verify_recorded_hashes(
        request, "test", test_rows, require_all=False
    )

    workflow = str(result["workflow"])
    design_label = "designed_algorithm"
    algorithm_hash = _algorithm_digest(artifacts)
    platform_digest = _platform_source_digest()
    baseline_hashes = {
        method: _baseline_digest(method, time_limit_s, platform_digest)
        for method in baselines
    }
    batch = BatchExecutor(workers, cpu_groups)
    designed_limit = (designed_runtime_overrides or {}).get('time_limit_s', time_limit_s)
    designed_solvers = {
        int(seed): build_frozen_design_solver(workflow, artifacts, int(seed),
                                             time_limit_s=designed_limit)
        for seed in seeds
    } if batch.resources['cpu_groups'] is None else {}
    jobs = [dict(instance=instance, seed=int(seed), methods=[design_label, *baselines],
                 time_limit_s=float(time_limit_s), workflow=workflow, artifacts=artifacts,
                 designed_limit=designed_limit,
                 **({'solver': designed_solvers[int(seed)]} if designed_solvers else {}))
            for instance in test_instances for seed in seeds]
    group_records = [record for record in test_rows for _ in seeds]

    os.makedirs(os.path.join(output_root, "schedules"), exist_ok=True)
    records: List[Dict[str, Any]] = []
    try:
        with batch:
            for job, instance_record, result in zip(jobs, group_records, batch.map(_solve_batch_group, jobs)):
                instance, seed = job['instance'], job['seed']
                current: List[Dict[str, Any]] = []
                for algorithm, run in result['runs'].items():
                    schedule, validation, error = run['schedule'], run['validation'], run['error']
                    metrics = metrics_from_validation(instance, schedule, validation, run['runtime_s'])
                    row = {
                        "algorithm": algorithm,
                        "workflow": workflow if algorithm == design_label else "baseline",
                        "instance_id": instance.instance_id,
                        "family_id": instance.family_id,
                        "instance_seed": int(instance.seed),
                        "run_seed": int(seed),
                        "instance_hash": instance_record["sha256"],
                        "algorithm_hash": (
                            algorithm_hash
                            if algorithm == design_label
                            else baseline_hashes[str(algorithm)]
                        ),
                        **metrics_to_dict(metrics),
                        "error": error,
                    }
                    current.append(row)
                    schedule_path = os.path.join(
                        output_root,
                        "schedules",
                        "%s_%s_seed%s.json"
                        % (instance.instance_id, _safe_filename(algorithm), seed),
                    )
                    payload = schedule_to_payload(instance, schedule, validation)
                    payload["run_seed"] = int(seed)
                    payload["instance_hash"] = instance_record["sha256"]
                    payload["algorithm_hash"] = row["algorithm_hash"]
                    payload["error"] = error
                    _write_json(schedule_path, payload)
                milp_row = next((row for row in current if row["algorithm"] == "milp"), None)
                reference_profit = float(milp_row["total_profit"]) if milp_row else 0.0
                for row in current:
                    profit = float(row["total_profit"])
                    row["relative_to_milp"] = (
                        profit / reference_profit if reference_profit > 0.0 and row["valid"] else 0.0
                    )
                    records.append(row)

    finally:
        _write_json(os.path.join(output_root, 'execution_resources.json'),
                    dict(**batch.resources, groups=batch.events))

    fieldnames = list(records[0].keys())
    metrics_path = os.path.join(output_root, "metrics.csv")
    os.makedirs(output_root, exist_ok=True)
    with open(metrics_path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    summary = _summaries(records, design_label, baselines)
    _write_json(os.path.join(output_root, "summary.json"), summary)
    manifest = {
        "schema_version": 1,
        "execution_resources": batch.resources,
        "execution_resources_file": "execution_resources.json",
        "design_root": design_root,
        "workflow": workflow,
        "default_algorithm_catalog": list(default_algorithm_names()),
        "model": str(request.get("model", "")),
        "design_seed": request.get("seed"),
        "design_budget": request.get("budget", {}),
        "design_calls": result.get("calls"),
        "design_artifacts": [
            {
                "artifact_id": item.artifact_id,
                "kind": item.kind,
                "source_sha256": item.source_sha256,
            }
            for item in artifacts
        ],
        "algorithm_hash": algorithm_hash,
        "platform_source_sha256": platform_digest,
        "llm_settings": {
            "api_base_url": str(request.get("api_base_url", "")),
            "temperature": request.get("temperature"),
            "max_tokens": request.get("max_tokens"),
        },
        "training_instances": train_rows,
        "validation_instances": validation_rows,
        "test_instances": test_rows,
        "split_check": {
            "disjoint": not allow_design_instances,
            "evaluation_scope": "in_sample_design_instances" if allow_design_instances else "holdout",
            "family_disjoint_requested": require_family_disjoint,
            "recorded_train_hashes_verified": train_hashes_verified,
            "recorded_validation_hashes_verified": validation_hashes_verified,
            "recorded_test_hashes_verified": test_hashes_verified,
        },
        "baseline_methods": list(baselines),
        "designed_runtime_overrides": dict(designed_runtime_overrides or {}),
        "baseline_time_limit_s": float(time_limit_s) if math.isfinite(time_limit_s) else None,
        "run_seeds": [int(seed) for seed in seeds],
        "python_version": platform.python_version(),
        "metrics_file": metrics_path,
        "summary_file": os.path.join(output_root, "summary.json"),
    }
    _write_json(os.path.join(output_root, "manifest.json"), manifest)
    write_run_result(output_root, kind="batch", protocol="frozen_design",
        algorithms=[design_label, *baselines], seed=list(seeds),
        status="complete" if all(r["valid"] and not r.get("error") for r in records) else "partial",
        error=[r["error"] for r in records if r.get("error")] or None,
        source_status=[r.get("status") for r in records], metrics=summary,
        artifacts={"manifest": "manifest.json", "metrics": "metrics.csv", "summary": "summary.json", "execution_resources": "execution_resources.json"},
        cost={"instance_executions": len(records), "solve_time_s": sum(r["runtime_s"] for r in records)})
    return {"manifest": manifest, "summary": summary, "metrics_file": metrics_path}
