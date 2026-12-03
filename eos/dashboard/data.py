"""Experiment result reading and lightweight organization functions; depends only on Python standard library."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import os
from bisect import bisect_left
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Any, Dict, Iterable, List, Optional, Tuple


from .file_cache import read_json as _read_json, read_jsonl as _read_jsonl, file_signature, copy_json

_projection_lock = RLock()


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _first_number(record: Dict[str, Any], keys: Iterable[str]) -> Optional[float]:
    for key in keys:
        value = _number(record.get(key))
        if value is not None:
            return value
    return None


def _relative(base: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except (OSError, ValueError):
        return path.name


def _event_score(event: Dict[str, Any]) -> Optional[float]:
    return _first_number(
        event,
        (
            "mean_normalized_reward",
            "normalized_profit",
            "fitness",
            "mean_reward",
            "reward",
            "score",
        ),
    )


def _load_run_events(run_dir: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Prioritizes reading append-style JSONL to support refreshing during execution; otherwise reads the final trace.json."""
    jsonl_path = run_dir / "events.jsonl"
    jsonl_warnings: List[str] = []
    if jsonl_path.exists():
        events, jsonl_warnings = _read_jsonl(jsonl_path)
        if events:
            starts = [i for i, event in enumerate(events) if event.get("type") == "run_started"]
            if len(starts) > 1:
                events = events[starts[-1]:]
                jsonl_warnings = [*jsonl_warnings, "Multiple runs detected; showing the latest start and its resumed records."]
            return events, jsonl_warnings

    trace, error = _read_json(run_dir / "trace.json", owned=False)
    if isinstance(trace, dict) and isinstance(trace.get("events"), list):
        events = [event for event in trace["events"] if isinstance(event, dict)]
        if error:
            jsonl_warnings.append(error)
        return events, jsonl_warnings
    if error:
        jsonl_warnings.append(error)
    return [], jsonl_warnings


def _run_identity(run_dir: Path, root: Path, *, owned=True) -> Dict[str, Any]:
    signature = []
    for name in ('run_result.json', 'design_result.json', 'trace.json', 'checkpoint.json', 'design_request.json', 'events.jsonl'):
        try:
            stat = (run_dir / name).stat()
            signature.append((name, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size))
        except FileNotFoundError:
            signature.append((name, None, None))
    value = _cached_run_identity(run_dir, root, tuple(signature))
    return copy_json(value) if owned else dict(value)


@lru_cache(maxsize=1024)
def _cached_run_identity(run_dir: Path, root: Path, signature) -> Dict[str, Any]:
    common, common_error = _read_json(run_dir / "run_result.json", owned=False)
    common = common if isinstance(common, dict) and common.get("schema_version") == 1 else {}
    result, result_error = _read_json(run_dir / "design_result.json", owned=False)
    request, request_error = _read_json(run_dir / "design_request.json", owned=False)
    result = result if isinstance(result, dict) else {}
    request = request if isinstance(request, dict) else {}
    # 最终摘要足够时不解析包含完整种群与程序的大型检查点。
    manifest = request.get('instance_hashes')
    summary_complete = (
        all(key in result for key in ('seed', 'calls', 'generations', 'evaluations', 'elapsed_s'))
        and bool(common.get('status') or result.get('status'))
        and bool(common.get('algorithm') or result.get('workflow'))
        and bool(request.get('task'))
        and bool(result.get('provider') or request.get('provider'))
        and bool(result.get('model') or request.get('model'))
        and isinstance(manifest, dict) and isinstance(manifest.get('validation'), list)
    )
    checkpoint, checkpoint_error = ({}, None) if summary_complete else _read_json(run_dir / 'checkpoint.json', owned=False)
    checkpoint = checkpoint if isinstance(checkpoint, dict) else {}
    # 轨迹只在摘要无法提供工作流、种子或状态时作为兼容回退读取。
    needs_trace = (
        not (common.get('algorithm') or result.get('workflow'))
        or ('seed' not in common and 'seed' not in result)
        or not (common.get('status') or result.get('status') or checkpoint.get('workflow_state'))
    )
    trace, trace_error = _read_json(run_dir / 'trace.json', owned=False) if needs_trace else ({}, None)
    trace = trace if isinstance(trace, dict) else {}
    metadata = common.get("metrics") if isinstance(common.get("metrics"), dict) else (
        result.get("metadata") if isinstance(result.get("metadata"), dict) else {})
    common_cost = common.get("cost") if isinstance(common.get("cost"), dict) else {}
    training = metadata.get("training") if isinstance(metadata.get("training"), dict) else {}
    validation = metadata.get("validation") if isinstance(metadata.get("validation"), dict) else {}
    experiment_spec = checkpoint.get("experiment_spec") if isinstance(checkpoint.get("experiment_spec"), dict) else {}
    task_spec = experiment_spec.get("task") if isinstance(experiment_spec.get("task"), dict) else {}
    client_spec = experiment_spec.get("client") if isinstance(experiment_spec.get("client"), dict) else {}
    instance_hashes = request.get("instance_hashes") if isinstance(request.get("instance_hashes"), dict) else {}
    validation_instances = instance_hashes.get("validation")
    if not isinstance(validation_instances, list):
        validation_instances = task_spec.get("validation")
    validation_hashes = sorted(
        str(item.get("sha256", ""))
        for item in validation_instances or []
        if isinstance(item, dict) and item.get("sha256")
    )
    validation_signature = (
        hashlib.sha256(json.dumps(validation_hashes, separators=(",", ":")).encode("utf-8")).hexdigest()
        if validation_hashes else ""
    )
    validation_rate = _first_number(validation, ("legality_rate", "valid_rate"))
    validation_valid = (
        validation.get("valid") if isinstance(validation.get("valid"), bool)
        else validation_rate >= 0.999 if validation_rate is not None
        else not bool(validation.get("error"))
    )
    return {
        "run_id": _relative(root, run_dir),
        "path": str(run_dir.resolve()),
        "workflow": common.get("algorithm") or result.get("workflow") or trace.get("workflow") or checkpoint.get("workflow") or "Unknown",
        "status": common.get("status") or result.get("status") or checkpoint.get("workflow_state") or ("Has trace" if trace else "Running/Incomplete"),
        "seed": common.get("seed", result.get("seed", trace.get("seed", checkpoint.get("seed")))),
        "task": request.get("task") or task_spec.get("name") or checkpoint.get("task", ""),
        "provider": result.get("provider") or request.get("provider") or client_spec.get("provider", ""),
        "model": result.get("model") or request.get("model") or experiment_spec.get("model", ""),
        "validation_signature": validation_signature,
        "calls": common_cost.get("llm_calls", result.get("calls", checkpoint.get("calls"))),
        "generations": result.get("generations", checkpoint.get("generations")),
        "evaluations": common_cost.get("candidate_evaluations", result.get("evaluations", checkpoint.get("evaluations"))),
        "elapsed_s": common_cost.get("design_time_s", result.get("elapsed_s", checkpoint.get("elapsed_s"))),
        "training_fitness": _first_number(training, ("fitness", "mean_normalized_reward", "normalized_profit", "mean_reward", "score")),
        "validation_fitness": _first_number(validation, ("fitness", "mean_normalized_reward", "normalized_profit", "mean_reward", "score")),
        "validation_valid": validation_valid,
        "artifact_count": len(result.get("artifact_ids", [])) if isinstance(result.get("artifact_ids", []), list) else 0,
        "has_events_jsonl": (run_dir / "events.jsonl").exists(),
        "run_result": common or None,
        "warnings": [item for item in (common_error, result_error, trace_error, checkpoint_error, request_error) if item],
    }


_SKIP_WALK_DIRS = frozenset({
    'artifacts', 'requests', 'checkpoint_objects', 'proposals',
    'model_calls', 'server_usage', 'instances', 'converted_data',
    'heldout', 'heldout_data', 'task_data', '.dsh', '__pycache__',
    'pylibs', '.cache', 'node_modules', 'figure_previews',
})


def _prune_walk_dirs(parent: Path, dirnames: List[str]) -> None:
    kept = []
    for name in dirnames:
        if name in _SKIP_WALK_DIRS:
            continue
        if name == 'data':
            candidate = parent / name
            if not any((candidate / marker).exists() for marker in (
                'design_result.json', 'events.jsonl', 'metrics.csv', 'summary.json',
            )):
                continue
        kept.append(name)
    dirnames[:] = kept


def discover_design_runs(results_root: str | Path) -> List[Dict[str, Any]]:
    """Recursively indexes design run directories containing design_result.json or trace.json."""
    root = Path(results_root).expanduser()
    if not root.exists() or not root.is_dir():
        return []
    run_dirs = set()
    markers = {'design_result.json', 'trace.json', 'events.jsonl', 'checkpoint.json'}
    for directory, dirnames, filenames in os.walk(root):
        path = Path(directory)
        _prune_walk_dirs(path, dirnames)
        if markers.intersection(filenames):
            run_dirs.add(path)
        elif 'run_result.json' in filenames:
            common, _ = _read_json(path / 'run_result.json', owned=False)
            if isinstance(common, dict) and common.get('schema_version') == 1 and common.get('kind') == 'design':
                run_dirs.add(path)
    runs = [_run_identity(run_dir, root) for run_dir in run_dirs]
    return sorted(runs, key=lambda run: run["run_id"].lower())


def _call_row(run_dir, event, ordinal):
    usage = call_usage(run_dir, event)
    return {
        "call": _number(event.get("call")) or ordinal,
        "stage": event.get("stage", ""),
        "model": event.get("model", ""),
        "runtime_s": _number(event.get("runtime_s")),
        "prompt_tokens": _first_number(usage, ("prompt_tokens", "input_tokens")),
        "completion_tokens": _first_number(usage, ("completion_tokens", "output_tokens")),
        "total_tokens": _first_number(usage, ("total_tokens",)),
        "用量来源": usage.get("source", "服务未提供"),
    }


def _artifact_row(run_dir, event, origins, event_index):
    artifact = dict(event)
    resolved = _resolve_artifact(run_dir, event.get("path"))
    artifact["local_path"] = str(resolved) if resolved else None
    payload, _ = _read_json(resolved, owned=False) if resolved else ({}, None)
    payload = payload if isinstance(payload, dict) else {}
    metadata = payload.get("metadata", {})
    metadata = metadata if isinstance(metadata, dict) else {}
    prompt_hash = payload.get("prompt_sha256") or metadata.get("prompt_sha256")
    # Associate only the last matching call before this artifact was recorded.
    matching = origins.get(str(prompt_hash), [])
    position = bisect_left(matching, event_index, key=lambda row: row[0])
    origin = matching[position - 1][1] if position else {}
    artifact["llm_call"] = metadata.get("llm_call") or origin.get("call")
    artifact["generation"] = metadata.get("generation")
    artifact["source_sha256"] = payload.get("source_sha256")
    artifact["status"] = payload.get("status")
    artifact["metadata"] = metadata
    return artifact



@lru_cache(maxsize=4)
def _projection_state(run_dir):
    return {}


def _project_events(run_dir, events):
    """Extend score history and refresh only changed request/artifact rows."""
    state = _projection_state(run_dir)
    previous = state.get('events', [])
    if len(previous) > len(events) or any(a is not b and a != b for a, b in zip(previous, events)):
        state.clear()
    scores = state.setdefault('scores', [])
    best_by_split = state.setdefault('best_by_split', {})
    best_call_by_split = state.setdefault('best_call_by_split', {})
    current_call = state.get('current_call')
    calls = state.setdefault('calls', [])
    artifacts = state.setdefault('artifacts', [])
    calls_by_prompt = state.setdefault('calls_by_prompt', {})
    dependencies = state.setdefault('dependencies', [])
    for index, event in enumerate(events[len(state.get('events', [])):],
                                  start=len(state.get('events', [])) + 1):
        event_type = str(event.get('type', 'unknown'))
        if event_type == "evaluation":
            score = _event_score(event)
            if score is not None:
                runtimes = [_number(row.get("runtime_s")) for row in (event.get("per_instance") or [])
                            if isinstance(row, dict)]
                runtimes = [value for value in runtimes if value is not None and value >= 0]
                point = {
                    "event_index": index,
                    "evaluation": _number(event.get("evaluation")) or index,
                    "generation": _number(event.get("generation")),
                    "score": score,
                    "valid": event.get("valid"),
                    "candidate": event.get("candidate") or event.get("candidate_sha256"),
                    "split": event.get("split", "train"),
                    "timestamp": _number(event.get("at")),
                    "runtime_s": sum(runtimes) / len(runtimes) if runtimes else None,
                }
                split = str(point["split"])
                if split not in best_by_split or score > best_by_split[split]:
                    best_call_by_split[split] = _number(event.get("call")) or current_call
                best_by_split[split] = max(best_by_split.get(split, score), score)
                point["best_so_far"] = best_by_split[split]
                point["best_call"] = best_call_by_split[split]
                scores.append(point)
        elif event_type == 'llm_call':
            current_call = _number(event.get('call')) or len(calls) + 1
            if event.get('prompt_sha256'):
                calls_by_prompt.setdefault(str(event['prompt_sha256']), []).append((index, event))
            calls.append(None)
            dependencies.append(dict(kind='call', event=event, index=len(calls) - 1,
                                     signature=object()))
        elif event_type == 'artifact':
            artifacts.append(None)
            dependencies.append(dict(kind='artifact', event=event, index=len(artifacts) - 1,
                                     event_index=index, signature=object()))
    for dependency in dependencies:
        event = dependency['event']
        raw = ('requests/{:04d}.json'.format(int(event.get('call', 0)))
               if dependency['kind'] == 'call' else event.get('path'))
        path = _resolve_artifact(run_dir, raw)
        signature = (str(path), file_signature(path)) if path else None
        if dependency['signature'] == signature:
            continue
        index = dependency['index']
        if dependency['kind'] == 'call':
            calls[index] = _call_row(run_dir, event, index + 1)
        else:
            artifacts[index] = _artifact_row(run_dir, event, calls_by_prompt, dependency['event_index'])
        dependency['signature'] = signature
    state['events'] = list(events)
    state['current_call'] = current_call
    return scores, calls, artifacts


def load_design_run(run_path: str | Path) -> Dict[str, Any]:
    """Return an owned snapshot, including for concurrent dashboard sessions."""
    with _projection_lock:
        return _load_design_run(run_path)


def _load_design_run(run_path: str | Path) -> Dict[str, Any]:
    """Reads the state, trace, budget summary, and safe local artifact references of a single design run."""
    run_dir = Path(run_path).expanduser().resolve()
    result, result_error = _read_json(run_dir / "design_result.json", owned=False)
    result = result if isinstance(result, dict) else {}
    events, event_warnings = _load_run_events(run_dir)
    trace, trace_error = (_read_json(run_dir / 'trace.json', owned=False)
                          if not result and not (run_dir / 'events.jsonl').exists() else ({}, None))
    checkpoint, checkpoint_error = (_read_json(run_dir / 'checkpoint.json', owned=False)
                                    if not result else ({}, None))
    trace = trace if isinstance(trace, dict) else {}
    checkpoint = checkpoint if isinstance(checkpoint, dict) else {}
    errors = [item for item in (result_error, trace_error, checkpoint_error) if item] + event_warnings

    scores, calls, artifacts = _project_events(run_dir, events)

    summary = _run_identity(run_dir, run_dir.parent, owned=False)
    summary.update(
        {
            "path": str(run_dir.resolve()),
            "calls": summary.get('calls') if summary.get('calls') is not None else len(calls),
            "evaluations": summary.get('evaluations') if summary.get('evaluations') is not None else len(scores),
            "result": result,
            "trace": trace,
            "events": events,
            "score_history": scores,
            "llm_calls": calls,
            "artifacts": artifacts,
            "warnings": errors,
        }
    )
    if result:
        summary["result_metadata"] = result
        summary["result_metadata_source"] = "final"
    elif trace:
        summary["result_metadata"] = trace
        summary["result_metadata_source"] = "trace"
    else:
        # 运行中只展示进度字段，不展开检查点里的源码和完整实验配置。
        summary["result_metadata_source"] = "live"
        summary["result_metadata"] = {
            "result_available": False,
            **{key: summary.get(key) for key in (
                "workflow", "status", "seed", "calls", "generations", "evaluations", "elapsed_s",
            )},
            "updated_at": checkpoint.get("updated_at"),
            "budget": checkpoint.get("budget", {}),
            "latest_evaluation": next(
                (event for event in reversed(events) if event.get("type") == "evaluation"), None,
            ),
            "artifact_count": len(artifacts),
        }
    return copy_json(summary)


def evolution_table_events(events):
    """按稳定标识合并操作和登记，避免并行事件的时间顺序造成视觉错位。"""
    rows = []
    operators = {}
    def identity(event):
        if event.get('call') is None:
            return None
        return (event.get('generation'), event.get('proposal_id'), event['call'])
    for event in events:
        kind = event.get('type')
        if kind == 'evolution_operator':
            key = identity(event)
            if key is not None:
                operators[key] = len(rows)
            rows.append(dict(event))
        elif kind == 'candidate_registration':
            index = operators.pop(identity(event), None)
            if index is not None:
                rows[index] = {**rows[index], **event}
            else:
                rows.append(dict(event))
        elif kind in ('population_update', 'duplicate_candidate'):
            rows.append(dict(event))
    return rows


def call_usage(run_path: str | Path, event: Dict[str, Any]) -> Dict[str, Any]:
    """优先读取真实用量；缺失时对保存文本作明确标注的粗略估算。"""
    path = _resolve_artifact(Path(run_path), "requests/{:04d}.json".format(int(event.get("call", 0))))
    payload, _ = _read_json(path, owned=False) if path else ({}, None)
    payload = payload if isinstance(payload, dict) else {}
    sources = [event.get("usage"), (payload.get("record") or {}).get("usage"),
               (payload.get("raw_payload") or {}).get("usage")]
    counts = {}
    for key, aliases in (("prompt_tokens", ("prompt_tokens", "input_tokens")),
                         ("completion_tokens", ("completion_tokens", "output_tokens")),
                         ("total_tokens", ("total_tokens",))):
        counts[key] = next((value for source in sources if isinstance(source, dict)
                            for value in [_first_number(source, aliases)] if value is not None), None)
    estimated = False
    def estimate(text):
        # ASCII 每四字符约一个 token，其他字符每字约一个；不包含聊天模板开销。
        return math.ceil(sum(0.25 if ord(char) < 128 else 1 for char in text))
    if counts['prompt_tokens'] is None and isinstance(payload.get('messages'), list):
        counts['prompt_tokens'] = estimate(''.join(
            str(message.get('content', '')) for message in payload['messages']))
        estimated = True
    if counts['completion_tokens'] is None and isinstance(payload.get('response'), str):
        counts['completion_tokens'] = estimate(payload['response'])
        estimated = True
    if counts['total_tokens'] is None and all(counts[k] is not None for k in ('prompt_tokens', 'completion_tokens')):
        counts['total_tokens'] = counts['prompt_tokens'] + counts['completion_tokens']
    counts['source'] = '包含文本粗估（非实际计费量）' if estimated else '服务返回'
    if all(counts[k] is None for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')):
        counts['source'] = '服务未提供，且无文本可估算'
    return counts


def schedule_record_notice(row: Dict[str, Any]) -> str:
    """Distinguish missing historical data from failed or empty execution."""
    if row.get('schedule') is not None:
        return ''
    if row.get('valid') is True:
        return 'Evaluation succeeded, but this record did not save schedule details.'
    if row.get('error'):
        return 'Evaluation failed; no schedule details were saved. See the error above.'
    return 'No schedule details were saved; execution status is unknown.'


def _evaluation_schedule_rows(run, event):
    """Read validation details from the result when absent from older events."""
    if 'per_instance' in event:
        return event['per_instance']
    if event.get('split') == 'validation' and run.get('path'):
        payload, _ = _read_json(Path(run['path']) / 'design_result.json')
        metadata = (payload or {}).get('metadata', {})
        digest = event.get('candidate_sha256')
        if digest and metadata.get('best', {}).get('source_sha256') == digest:
            return (metadata.get('validation') or {}).get('per_instance', [])
    return []


def _with_schedule_replays(run, rows):
    """Append matching replay rows without changing original records or scores."""
    replay_rows = []
    for path in sorted((Path(run.get('path', '')) / 'schedule_replays').glob('*/records.json')):
        payload, _ = _read_json(path)
        if isinstance(payload, dict):
            replay_rows.extend(payload.get('records', []))
    result = []
    keys = ('evaluation', 'candidate_sha256', 'split', 'instance_id')
    for row in rows:
        result.append(row)
        if not row.get('candidate_sha256') or row.get('evaluation') is None:
            continue
        for replay in replay_rows:
            if all(replay.get(key) == row.get(key) for key in keys):
                result.append({**replay, 'record_origin': 'replay'})
    return result


def call_view(run: Dict[str, Any], call: int) -> Dict[str, Any]:
    """按调用发生的事件区间关联结果，重复源码也不混入其他调用的评估。"""
    details = read_call_details(run['path'], call)
    generation = None
    selected = []
    active = False
    for event in run.get('events', []):
        if event.get('type') == 'generation' and not active:
            generation = event.get('generation')
        if event.get('type') in ('llm_call', 'llm_error'):
            if active:
                break
            active = event.get('call') == call
        if active:
            selected.append(event)
    evaluations = [e for e in selected if e.get('type') == 'evaluation']
    explicit = [e for e in run.get('events', [])
                if e.get('type') == 'evaluation' and e.get('call') == call]
    if explicit:
        evaluations = explicit
    else:
        evaluations = [e for e in evaluations if e.get('call') in (None, call)]
    # 末次调用之后可能还有历史最佳代码的验证，不能把它归给末次代码。
    digest = next((e.get('candidate_sha256') for e in evaluations if e.get('candidate_sha256')), None)
    if digest:
        evaluations = [e for e in evaluations if e.get('candidate_sha256') in (None, digest)]
    generation = next((e['generation'] for e in selected if e.get('generation') is not None), generation)
    response = details.get('response', '')
    response = response if isinstance(response, str) else str(response)
    pattern = r'```(?:python|py)?[ \t]*\r?\n(.*?)```'
    blocks = re.findall(pattern, response, flags=re.DOTALL | re.IGNORECASE)
    explanation = re.sub(pattern, '', response, flags=re.DOTALL | re.IGNORECASE).strip()
    if not blocks and re.match(r'\s*(?:def |import |from )', response):
        blocks, explanation = [response], ''
    rows = []
    for event in evaluations:
        for row in _evaluation_schedule_rows(run, event):
            rows.append({**row, 'evaluation': event.get('evaluation'),
                         'candidate_sha256': event.get('candidate_sha256'),
                         'split': row.get('split', event.get('split', 'train'))})
    return {**details, 'generation': generation if active else None,
            'explanation': explanation, 'code_blocks': blocks,
            'evaluations': evaluations, 'schedules': _with_schedule_replays(run, rows)}


def read_call_details(run_path: str | Path, call: int) -> Dict[str, Any]:
    """读取实际保存的模型输入与回复，不执行回复内容。"""
    path = _resolve_artifact(Path(run_path), "requests/{:04d}.json".format(int(call)))
    payload, _ = _read_json(path) if path else ({}, None)
    if not isinstance(payload, dict):
        return {}
    return {key: payload[key] for key in ("record", "messages", "response") if key in payload}


def artifact_schedules(run: Dict[str, Any], artifact: Dict[str, Any]) -> List[Dict[str, Any]]:
    """收集所选代码的各次排程，兼容仅在产物元数据中保存结果的记录。"""
    result = artifact_result(run, artifact)
    rows = []
    for event in result["evaluations"]:
        for row in _evaluation_schedule_rows(run, event):
            rows.append({**row, "evaluation": event.get("evaluation"),
                         "candidate_sha256": event.get("candidate_sha256"),
                         "split": row.get("split", event.get("split", "train"))})
    metadata = result["metadata"]
    for split, group in (("train", metadata), ("validation", metadata.get("validation") or {})):
        if not isinstance(group, dict):
            continue
        for row in group.get("per_instance", []):
            row_split = row.get("split", split)
            if not any(r.get("instance_id") == row.get("instance_id") and r.get("split") == row_split for r in rows):
                rows.append({**row, "split": row_split})
    return _with_schedule_replays(run, rows)


def artifact_result(run: Dict[str, Any], artifact: Dict[str, Any]) -> Dict[str, Any]:
    """按完整源码哈希或明确的产物编号关联评估，不借用其他代码的结果。"""
    digest = artifact.get("source_sha256")
    artifact_id = artifact.get("artifact_id")
    evaluations = [
        event for event in run.get("events", [])
        if event.get("type") == "evaluation" and (
            (bool(digest) and event.get("candidate_sha256") == digest)
            or (bool(artifact_id) and event.get("artifact_id") == artifact_id)
        )
    ]
    return {
        "artifact_id": artifact_id,
        "llm_call": artifact.get("llm_call"),
        "generation": artifact.get("generation"),
        "source_sha256": digest,
        "status": artifact.get("status"),
        "metadata": artifact.get("metadata", {}),
        "evaluations": evaluations,
    }


def artifact_label(artifact: Dict[str, Any]) -> str:
    """展示产物的调用来源、代数和原始编号，缺失来源时明确标注。"""
    call = artifact.get("llm_call")
    parts = ["第 {} 次 LLM 调用".format(call) if call is not None else "调用来源未知"]
    if artifact.get("generation") is not None:
        parts.append("第 {} 代".format(artifact["generation"]))
    parts.append(str(artifact.get("artifact_id", "产物")))
    return " · ".join(parts)


def _resolve_artifact(run_dir: Path, raw_path: Any) -> Optional[Path]:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = run_dir / path
    try:
        resolved = path.resolve()
        resolved.relative_to(run_dir.resolve())
    except (OSError, ValueError):
        return None
    return resolved if resolved.is_file() else None


def read_artifact_preview(run_path: str | Path, artifact: Dict[str, Any]) -> Optional[str]:
    """Reads source code/metadata text of artifacts within the run directory; does not import or execute the file."""
    path = _resolve_artifact(Path(run_path).expanduser(), artifact.get("local_path") or artifact.get("path"))
    if path is None:
        return None
    try:
        if path.stat().st_size > 2_000_000:
            return "Artifact exceeds 2 MB, preview omitted."
        raw = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        return "Unable to read artifact: {}".format(exc)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if isinstance(data, dict) and isinstance(data.get("source"), str):
        return data["source"]
    return json.dumps(data, ensure_ascii=False, indent=2)


def load_metrics_csv(path: str | Path) -> Dict[str, Any]:
    """Reads benchmark metrics.csv, converts numeric columns to numbers, preserves missing or text fields."""
    csv_path = Path(path).expanduser()
    rows: List[Dict[str, Any]] = []
    warnings: List[str] = []
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = list(reader.fieldnames or [])
            for row in reader:
                parsed: Dict[str, Any] = {}
                for key, value in row.items():
                    if value is None:
                        parsed[key] = None
                    elif value.strip().lower() in ("true", "false"):
                        parsed[key] = value.strip().lower() == "true"
                    else:
                        number = _number(value.strip())
                        parsed[key] = number if number is not None else value.strip()
                rows.append(parsed)
    except FileNotFoundError:
        warnings.append("metrics.csv not found: {}".format(csv_path))
        fields = []
    except (OSError, UnicodeError, csv.Error) as exc:
        warnings.append("Unable to read {}: {}".format(csv_path, exc))
        fields = []
    return {"path": str(csv_path), "columns": fields, "rows": rows, "warnings": warnings}


def load_benchmark_summary(path: str | Path) -> Dict[str, Any]:
    """Compatible with benchmark summary lists and campaign summary dictionaries."""
    summary_path = Path(path).expanduser()
    summary, error = _read_json(summary_path)
    warnings = [error] if error else []
    if isinstance(summary, list):
        methods = [item for item in summary if isinstance(item, dict)]
        paired = []
    elif isinstance(summary, dict):
        methods = summary.get("by_algorithm") or summary.get("methods") or summary.get("summary") or []
        methods = [item for item in methods if isinstance(item, dict)] if isinstance(methods, list) else []
        paired = summary.get("paired_design_minus_baseline", [])
        if not isinstance(paired, list):
            paired = []
    else:
        methods, paired = [], []
    if not methods and isinstance(summary, dict):
        csv_path = summary_path.with_name('metrics.csv')
        metric_rows = load_metrics_csv(csv_path)['rows'] if csv_path.is_file() else []
        names = {row.get('algorithm') or row.get('method') for row in metric_rows}
        names.discard(None)
        manifest, _ = _read_json(summary_path.with_name('manifest.json'))
        fallback = next(iter(names)) if len(names) == 1 else (
            manifest.get('algorithm') if isinstance(manifest, dict) else None)
        for split in ('training', 'train', 'validation', 'test', 'evaluation'):
            section = summary.get(split)
            if not isinstance(section, dict):
                continue
            if any(key in section for key in ('mean_profit', 'mean_normalized_profit', 'run_count')):
                if fallback:
                    methods.append(dict(section, method=fallback, split=split))
            else:
                methods.extend(dict(row, method=name, split=split)
                               for name, row in section.items() if isinstance(row, dict))
    return {"path": str(summary_path), "raw": summary, "methods": methods, "paired": paired, "warnings": warnings}


def discover_benchmarks(results_root: str | Path) -> List[Dict[str, Any]]:
    """Indexes all directories containing metrics.csv and/or benchmark summary."""
    root = Path(results_root).expanduser()
    if not root.exists() or not root.is_dir():
        return []
    dirs = set()
    for directory, dirnames, filenames in os.walk(root):
        path = Path(directory)
        _prune_walk_dirs(path, dirnames)
        if "metrics.csv" in filenames or "summary.json" in filenames:
            dirs.add(path)
    entries = []
    for directory in dirs:
        metrics = directory / "metrics.csv"
        summary = directory / "summary.json"
        entries.append(
            {
                "benchmark_id": _relative(root, directory),
                "path": str(directory.resolve()),
                "has_metrics": metrics.is_file(),
                "has_summary": summary.is_file(),
            }
        )
    return sorted(entries, key=lambda item: item["benchmark_id"].lower())
