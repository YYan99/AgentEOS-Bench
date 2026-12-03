"""Simple, traceable algorithm design workflow execution base."""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
import inspect
import json
import math
import os
import tempfile
import time
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Dict
from typing import List
from typing import Mapping
from typing import Optional
from typing import Sequence

from eos.base.tracking import write_run_result, local_status, Tracker, create_trackers, LocalJSONLTracker
from eos.base.checkpoint import StateStore
from eos.base.artifacts import create_artifact, save_artifact, save_final_program
from eos.base.models import (
    AlgorithmArtifact,
    DesignTrace,
    PlanningProblemPort,
    Instance,
    instance_config_hash,
    assert_disjoint_instance_splits,
)
from eos.base.llm import LLMClient
from eos.base.llm import LLMRequest
from eos.base.llm import redact_api_url


def _write_checkpoint_atomic(path: str, payload: Any) -> None:
    """写完同目录临时文件后替换检查点，避免读取者看到半份 JSON。"""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=os.path.dirname(path),
            prefix=".checkpoint-", suffix=".tmp", delete=False,
        ) as handle:
            temporary = handle.name
            json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(6):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                # Windows 读取者短暂占用文件时，有限退避后重试。
                time.sleep(0.02 * 2 ** attempt)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


@dataclass(frozen=True)
class DesignBudget:
    """Offline design budget and online decision time limit."""

    max_llm_calls: int = 100
    max_design_time_s: float = 3600.0
    online_time_limit_s: float = 60.0

    def __post_init__(self) -> None:
        for name in ("max_llm_calls", "max_design_time_s", "online_time_limit_s"):
            value = getattr(self, name)
            if value is None or value == -1:
                object.__setattr__(self, name, float("inf"))
        if self.max_llm_calls < 0:
            raise ValueError("LLM call budget cannot be negative")
        if self.max_design_time_s <= 0 or self.online_time_limit_s <= 0:
            raise ValueError("Design time and online time limit must be greater than zero")

    def to_dict(self):
        """JSON uses null to represent no upper limit set; in-memory comparisons maintain mathematical infinity semantics."""
        return {key: value if math.isfinite(value) else None for key, value in asdict(self).items()}


@dataclass(frozen=True)
class DesignTask:
    """Data split for design methods; test instances cannot be passed into the search workflow."""

    name: str
    training_problems: Sequence[PlanningProblemPort]
    validation_problems: Sequence[PlanningProblemPort] = field(default_factory=tuple)
    description: str = ""
    require_family_disjoint: bool = False

    def __post_init__(self) -> None:
        if not self.training_problems:
            raise ValueError("DesignTask requires at least one training problem")
        assert_disjoint_instance_splits({
            "train": self.training_problems,
            "validation": self.validation_problems,
        }, require_family_disjoint=self.require_family_disjoint)


@dataclass
class WorkflowResult:
    workflow: str
    artifacts: Sequence[AlgorithmArtifact] = field(default_factory=tuple)
    trace: Optional[DesignTrace] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    status: str = "complete"
    summary: Dict[str, Any] = field(default_factory=dict)
    run_record: Dict[str, Any] = field(default_factory=dict)


class BudgetExceeded(RuntimeError):
    """Current workflow has exhausted call count or time budget."""


def _workflow_fingerprint(workflow: Any) -> Dict[str, Any]:
    """Record search method and parameters to prevent restoring old population with a different algorithm setting."""
    workflow_type = type(workflow)
    source_parts = []
    for class_type in workflow_type.__mro__:
        if class_type is object:
            continue
        try:
            source_parts.append(inspect.getsource(class_type))
        except (OSError, TypeError):
            source_parts.append(class_type.__module__ + "." + class_type.__qualname__)
    source = "\n".join(source_parts)
    options = dict(vars(workflow)) if hasattr(workflow, "__dict__") else {}
    # Reflection memory is search state, already stored separately in checkpoint; it is not workflow configuration.
    options.pop("reflection_memory", None)
    # A running engine is restored from algorithm state, not constructor options.
    options.pop("_search_engine", None)
    return {
        "class": workflow_type.__module__ + "." + workflow_type.__qualname__,
        "name": str(getattr(workflow, "name", workflow_type.__name__)),
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "options": options,
    }


def _split_fingerprint(problems: Sequence[PlanningProblemPort]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for problem in problems:
        snapshot = getattr(problem, "snapshot", None)
        if isinstance(snapshot, Instance):
            rows.append({
                "instance_id": str(snapshot.instance_id),
                "sha256": instance_config_hash(snapshot),
            })
        else:
            problem_type = type(problem)
            rows.append({
                "instance_id": problem_type.__module__ + "." + problem_type.__qualname__,
                "sha256": "",
            })
    return rows


def _client_fingerprint(client: Any) -> Dict[str, Any]:
    client_type = type(client)
    result = {
        "class": client_type.__module__ + "." + client_type.__qualname__,
        "provider": str(getattr(client, "provider", client_type.__name__)),
    }
    for key in ("api_base_url", "response_dir", "extra_body"):
        value = getattr(client, key, None)
        if value is not None:
            result[key] = redact_api_url(str(value)) if key == "api_base_url" else value
    response_dir = getattr(client, "response_dir", None)
    if response_dir and os.path.isdir(response_dir):
        response_files = []
        for name in sorted(os.listdir(response_dir)):
            if not name.lower().endswith(".txt"):
                continue
            with open(os.path.join(response_dir, name), "rb") as handle:
                digest = hashlib.sha256(handle.read()).hexdigest()
            response_files.append({"name": name, "sha256": digest})
        result["response_files"] = response_files
    return result


def check_run_directory(output_dir: str, resume: bool = False) -> None:
    """阻止新实验覆盖已有运行；续跑仍由检查点指纹校验。"""
    if resume or not os.path.isdir(output_dir):
        return
    markers = ("events.jsonl", "checkpoint.json", "trace.json", "design_result.json")
    occupied = any(os.path.exists(os.path.join(output_dir, name)) for name in markers)
    for name in ("requests", "artifacts"):
        path = os.path.join(output_dir, name)
        occupied = occupied or (os.path.isdir(path) and bool(os.listdir(path)))
    if occupied:
        raise ValueError("结果目录已有实验记录，请为新实验指定新的 output_root；继续原实验请使用 resume: true。目录：" + str(output_dir))


class DesignContext:
    """Lightweight runtime context sharing LLM, budget, checkpoint, artifacts, and event log."""

    def __init__(
        self,
        task: DesignTask,
        workflow_name: str,
        client: LLMClient,
        model: str,
        output_dir: str,
        budget: DesignBudget = DesignBudget(),
        seed: int = 0,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        resume: bool = False,
        workflow: Any = None,
        tracking_config: Optional[Mapping[str, Any]] = None,
    ):
        self.task = task
        self.workflow_name = str(workflow_name)
        self.client = client
        self.model = model
        self.output_dir = os.path.abspath(output_dir)
        check_run_directory(self.output_dir, resume)
        self.budget = budget
        self.seed = int(seed)
        self.temperature = float(temperature)
        self.max_tokens = None if max_tokens is None else int(max_tokens)
        self.top_p = None if top_p is None else float(top_p)
        self.presence_penalty = None if presence_penalty is None else float(presence_penalty)
        self.frequency_penalty = None if frequency_penalty is None else float(frequency_penalty)
        self.started_at = time.perf_counter()
        self.calls = 0
        self.generations = 0
        self.evaluations = 0
        self.events: List[Dict[str, Any]] = []
        self.artifacts: List[AlgorithmArtifact] = []
        self.checkpoint_state: Dict[str, Any] = {}
        self.resume = bool(resume)
        self.previous_elapsed_s = 0.0
        self.compact_checkpoint = True
        self._journal_count = 0
        self.checkpoint_bytes_written = 0
        self.checkpoint_writes = 0
        self._checkpoint_depth = 0
        self._journal_offset = 0
        self._journal_path = os.path.join(self.output_dir, "events.jsonl")
        self.experiment_spec = {
            "task": {
                "name": self.task.name,
                "description": self.task.description,
                "training": _split_fingerprint(self.task.training_problems),
                "validation": _split_fingerprint(self.task.validation_problems),
                "require_family_disjoint": self.task.require_family_disjoint,
            },
            "workflow": _workflow_fingerprint(workflow) if workflow is not None else {
                "class": self.workflow_name,
            },
            "client": _client_fingerprint(client),
            "provider": str(getattr(client, "provider", type(client).__name__)),
            "model": str(model),
            "seed": self.seed,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "checkpoint_schema": 3,
        }
        self.experiment_fingerprint = hashlib.sha256(
            json.dumps(self.experiment_spec, ensure_ascii=False, sort_keys=True, default=str)
            .encode("utf-8")
        ).hexdigest()
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "requests"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "artifacts"), exist_ok=True)
        self._state_store = StateStore(os.path.join(self.output_dir, "checkpoint_objects"))
        checkpoint_path = os.path.join(self.output_dir, "checkpoint.json")
        rolled_back_journal = None
        if self.resume and not os.path.exists(checkpoint_path):
            raise ValueError("Cannot restore: checkpoint.json does not exist")
        if self.resume:
            with open(checkpoint_path, "r", encoding="utf-8") as handle:
                saved = json.load(handle)
            if saved.get("experiment_fingerprint") != self.experiment_fingerprint:
                raise ValueError(
                    "Cannot restore: task data, workflow, model, or search settings inconsistent with checkpoint"
                )
            self.checkpoint_state = self._state_store.unpack(saved["state"])
            self.events = []
            if "journal_offset" in saved:
                self._journal_offset = int(saved["journal_offset"])
                with open(self._journal_path, "r+b") as journal:
                    raw = journal.read(self._journal_offset)
                    if len(raw) != self._journal_offset:
                        raise ValueError("恢复日志不完整")
                    self.events = [json.loads(line) for line in raw.splitlines() if line]
                    tail = journal.read()
                    if tail:
                        # Keep audit evidence while rolling back all state to one commit.
                        rolled_back_journal = self._state_store._put({
                            'uncommitted_journal': tail.decode('utf-8', errors='replace'),
                        })
                    journal.truncate(self._journal_offset)
                    journal.flush()
                    os.fsync(journal.fileno())
                    self._journal_count = len(self.events)
            self.calls = int(saved.get("calls", 0))
            self.generations = int(saved.get("generations", 0))
            self.evaluations = int(saved.get("evaluations", 0))
            self.previous_elapsed_s = float(saved.get("elapsed_s", 0.0))
        self.trackers: List[Tracker] = [
            tracker for tracker in create_trackers(tracking_config, self.output_dir)
            if not isinstance(tracker, LocalJSONLTracker)
        ]
        if self.resume:
            if rolled_back_journal:
                self._record_event({'type': 'journal_repaired',
                                    'reason': 'rollback_to_committed_snapshot',
                                    'evidence_sha256': rolled_back_journal})
            self._record_event({"type": "resume", "at": time.time()})
        else:
            self._record_event({
                "type": "run_started",
                "workflow": self.workflow_name,
                "provider": str(getattr(self.client, "provider", type(self.client).__name__)),
                "model": self.model,
                "seed": self.seed,
                "at": time.time(),
            })

        if not self.resume:
            self.persist_checkpoint()

    def _flush_events(self):
        """Append every new event, including algorithm-owned diagnostics."""
        if self._journal_count == len(self.events):
            return
        with open(self._journal_path, 'ab') as journal:
            for row in self.events[self._journal_count:]:
                journal.write((json.dumps(row, ensure_ascii=False, default=str,
                                          separators=(',', ':')) + '\n').encode('utf-8'))
            journal.flush()
            os.fsync(journal.fileno())
            self._journal_offset = journal.tell()
        self._journal_count = len(self.events)

    def _record_event(self, event: Mapping[str, Any]) -> None:
        row = dict(event)
        self.events.append(row)
        self._flush_events()
        for tracker in self.trackers:
            tracker.log_event(row)

    @property
    def elapsed_s(self) -> float:
        return self.previous_elapsed_s + time.perf_counter() - self.started_at

    def _check_time(self) -> None:
        if self.elapsed_s >= self.budget.max_design_time_s:
            raise BudgetExceeded("Maximum design time budget reached")

    def request(self, *args, **kwargs) -> str:
        prepared = self.prepare_request(*args, **kwargs)
        path = os.path.join(self.output_dir, 'requests', '%04d.json' % prepared['index'])
        if self.resume and os.path.isfile(path):
            with open(path, encoding='utf-8') as handle:
                saved = json.load(handle)
            request = prepared['request']
            if saved['messages'] != list(request.messages):
                raise ValueError('Recovered request does not match saved response: %s' % path)
            record = saved['record']
            if 'response' in saved:
                for name in ('model', 'temperature', 'max_tokens', 'top_p',
                             'presence_penalty', 'frequency_penalty'):
                    if record.get(name) != getattr(request, name):
                        raise ValueError('Recovered request setting changed: %s' % name)
                self._record_event({'type': 'llm_call', **record, 'path': path})
                return saved['response']
            self._record_event({'type': 'llm_error', **record, 'error': saved['error'],
                                'path': path})
            # The failed attempt consumed budget, but produced no response to replay.
            return self.request(*args, **kwargs)
        try:
            response = self.client.complete(prepared["request"])
        except Exception as exc:
            self.finish_request(prepared, error=exc)
            raise
        return self.finish_request(prepared, response=response)

    def prepare_request(
        self,
        stage: str,
        prompt: str,
        system_prompt: str = "You are an Earth observation satellite scheduling algorithm design assistant.",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        timeout_s: Optional[float] = None,
    ) -> dict:
        self._check_time()
        if self.calls >= self.budget.max_llm_calls:
            raise BudgetExceeded("Maximum LLM call budget reached")
        index = self.calls + 1
        request_timeout = min(float(timeout_s) if timeout_s is not None else float("inf"),
                              max(0.01, self.budget.max_design_time_s - self.elapsed_s))
        request = LLMRequest(
            messages=(
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ),
            model=self.model,
            temperature=self.temperature if temperature is None else float(temperature),
            max_tokens=self.max_tokens if max_tokens is None else int(max_tokens),
            top_p=self.top_p if top_p is None else float(top_p),
            presence_penalty=(
                self.presence_penalty
                if presence_penalty is None else float(presence_penalty)
            ),
            frequency_penalty=(
                self.frequency_penalty
                if frequency_penalty is None else float(frequency_penalty)
            ),
            timeout_s=request_timeout if math.isfinite(request_timeout) else None,
            call_id=index,
        )
        self.calls += 1
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        return {"request": request, "stage": stage, "index": index, "prompt_hash": prompt_hash}

    def finish_request(self, prepared, response=None, error=None):
        """由主线程记录请求结果，网络调用不持有上下文。"""
        request = prepared["request"]
        stage, index, prompt_hash = prepared["stage"], prepared["index"], prepared["prompt_hash"]
        if error is not None:
            exc = error
            error_path = os.path.join(self.output_dir, "requests", "%04d.json" % index)
            with open(error_path, "w", encoding="utf-8") as handle:
                json.dump({"record": {"stage": stage, "call": index, "model": request.model,
                    "timeout_s": request.timeout_s, "prompt_sha256": prompt_hash},
                    "messages": list(request.messages), "error": str(exc),
                    "error_type": type(exc).__name__},
                    handle, ensure_ascii=False, indent=2)
            self._record_event({
                "type": "llm_error", "stage": stage, "call": index,
                "prompt_sha256": prompt_hash, "error": str(exc), "at": time.time(),
                "timeout_s": request.timeout_s, "path": error_path,
            })
            return
        request_record = {
            "stage": stage,
            "call": index,
            "model": request.model,
            "prompt_sha256": prompt_hash,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "top_p": request.top_p,
            "presence_penalty": request.presence_penalty,
            "frequency_penalty": request.frequency_penalty,
            "timeout_s": request.timeout_s,
            "runtime_s": response.runtime_s,
            "usage": response.usage,
            "finish_reason": ((response.payload.get("choices") or [{}])[0].get("finish_reason")
                              if isinstance(response.payload, dict) else None),
            "response_sha256": hashlib.sha256(response.text.encode("utf-8")).hexdigest(),
        }
        request_path = os.path.join(self.output_dir, "requests", "%04d.json" % index)
        _write_checkpoint_atomic(request_path, {
            "record": request_record, "messages": list(request.messages),
            "response": response.text, "raw_payload": response.payload,
        })
        self._record_event({"type": "llm_call", "provider": response.provider or getattr(self.client, "provider", "unknown"), **request_record, "path": request_path})
        return response.text

    def begin_generation(self, label: str = "candidate") -> int:
        self._check_time()
        self.generations += 1
        self._record_event({
            "type": "generation", "generation": self.generations,
            "label": label, "at": time.time(),
        })
        return self.generations

    def record_evaluation(self, event: Mapping[str, Any], *, reserved=False) -> int:
        if not reserved:
            self._check_time()
        self.evaluations += 1
        self._record_event({
            "type": "evaluation", "evaluation": self.evaluations,
            "at": time.time(), **dict(event),
        })
        return self.evaluations

    def save_artifact(
        self,
        kind: str,
        source: str,
        metadata: Optional[Mapping[str, Any]] = None,
        parent_ids: Optional[Sequence[str]] = None,
        entrypoint: str = "",
        status: str = "generated",
        input_schema: Optional[Mapping[str, Any]] = None,
        output_schema: Optional[Mapping[str, Any]] = None,
    ) -> AlgorithmArtifact:
        artifact = create_artifact(
            kind, source,
            model=self.model,
            prompt_sha256=str((metadata or {}).get("prompt_sha256", "")),
            status=status,
            metadata=dict(metadata or {}),
            entrypoint=entrypoint,
            parent_ids=list(parent_ids or ()),
            input_schema=dict(input_schema or {}),
            output_schema=dict(output_schema or {}),
        )
        self.artifacts.append(artifact)
        path = save_artifact(self.output_dir, artifact)
        self._record_event({"type": "artifact", "artifact_id": artifact.artifact_id, "kind": kind, "path": str(path)})
        return artifact

    def checkpoint(self, key: str, value: Any) -> None:
        self.checkpoint_state[str(key)] = value
        self.persist_checkpoint()

    @contextmanager
    def checkpoint_transaction(self):
        """合并同一主线程提交中的重复快照写入。"""
        self._checkpoint_depth += 1
        try:
            yield
        finally:
            self._checkpoint_depth -= 1
        if self._checkpoint_depth == 0:
            self.persist_checkpoint()

    def persist_checkpoint(self, workflow_state: str = "running") -> None:
        if self._checkpoint_depth:
            return
        payload = {
            "task": self.task.name,
            "workflow": self.workflow_name,
            "seed": self.seed,
            "experiment_fingerprint": self.experiment_fingerprint,
            "experiment_spec": self.experiment_spec,
            "workflow_state": workflow_state,
            "calls": self.calls,
            "generations": self.generations,
            "evaluations": self.evaluations,
            "elapsed_s": self.elapsed_s,
            "budget": self.budget.to_dict(),
            "state": self._state_store.pack(self.checkpoint_state),
            "state_schema_version": 3,
            "updated_at": time.time(),
        }
        self._flush_events()
        payload["journal_offset"] = self._journal_offset
        path = os.path.join(self.output_dir, "checkpoint.json")
        _write_checkpoint_atomic(path, payload)
        self.checkpoint_bytes_written += os.path.getsize(path)
        self.checkpoint_writes += 1

    def finalize(self, result: WorkflowResult) -> None:
        self._record_event({
            "type": "run_finished",
            "workflow": result.workflow,
            "status": result.status,
            "calls": self.calls,
            "generations": self.generations,
            "evaluations": self.evaluations,
            "elapsed_s": self.elapsed_s,
            "at": time.time(),
        })
        trace = result.trace or DesignTrace(workflow=result.workflow, seed=self.seed)
        trace.events.extend(self.events)
        trace.artifact_ids.extend(item.artifact_id for item in result.artifacts)
        result.trace = trace
        with open(os.path.join(self.output_dir, "trace.json"), "w", encoding="utf-8") as handle:
            json.dump({"workflow": trace.workflow, "seed": trace.seed,
                       "artifact_ids": trace.artifact_ids,
                       "events_path": "events.jsonl", "event_count": len(self.events)},
                      handle, ensure_ascii=False, indent=2)
        elapsed_s = self.elapsed_s
        result.summary = {
            "workflow": result.workflow,
            "provider": str(getattr(self.client, "provider", type(self.client).__name__)),
            "model": self.model,
            "seed": self.seed,
            "artifact_ids": [item.artifact_id for item in result.artifacts],
            "metadata": result.metadata,
            "status": result.status,
            "budget": self.budget.to_dict(),
            "calls": self.calls,
            "generations": self.generations,
            "evaluations": self.evaluations,
            "elapsed_s": elapsed_s,
        }
        save_final_program(self.output_dir, result.summary, result.artifacts)
        result.run_record = write_run_result(self.output_dir, kind="design", protocol="local",
            algorithm=result.workflow, status=local_status(result.status), source_status=result.status,
            seed=self.seed, error=result.metadata.get("error"), metrics=result.metadata,
            artifacts={"design_result": "design_result.json", "trace": "trace.json"},
            cost={"llm_calls": self.calls, "candidate_evaluations": self.evaluations,
                  "design_time_s": elapsed_s})
        self.persist_checkpoint(workflow_state="complete")
        _write_checkpoint_atomic(os.path.join(self.output_dir, 'checkpoint_io.json'), {
            'scope': 'current_process',
            'snapshot_writes': self.checkpoint_writes,
            'snapshot_bytes_written': self.checkpoint_bytes_written,
            'object_bytes_written': self._state_store.bytes_written,
            'journal_bytes': self._journal_offset,
        })
        for tracker in self.trackers:
            tracker.finish()


class SearchAlgorithm:
    """Run an algorithm with shared budgets, recording, and recovery.

    Subclasses implement _search and persist their own search state.
    """

    def run(
        self,
        task: DesignTask,
        output_dir: str,
        *,
        client: LLMClient,
        model: str,
        budget: DesignBudget = DesignBudget(),
        seed: int = 0,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        resume: bool = False,
        tracking_config: Optional[Mapping[str, Any]] = None,
    ) -> WorkflowResult:
        context = DesignContext(
            task=task,
            workflow_name=self.name,
            client=client,
            model=model,
            output_dir=output_dir,
            budget=budget,
            seed=seed,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            resume=resume,
            workflow=self,
            tracking_config=tracking_config,
        )
        try:
            result = self._search(task, context)
            if not result.artifacts and result.status == "complete":
                result.status = "incomplete"
            context.finalize(result)
            return result
        except Exception as exc:
            context._record_event({
                "type": "workflow_error", "error_type": type(exc).__name__,
                "error": str(exc), "at": time.time(),
            })
            context._flush_events()
            with open(os.path.join(context.output_dir, "design_error.json"), "w", encoding="utf-8") as handle:
                json.dump({"workflow": self.name, "error_type": type(exc).__name__, "error": str(exc)}, handle, ensure_ascii=False, indent=2)
            # Preserve the exception type while carrying observed costs to callers.
            exc.design_summary = dict(workflow=self.name, status="failed", artifact_ids=[],
                metadata={}, budget=context.budget.to_dict(), calls=context.calls,
                generations=context.generations, evaluations=context.evaluations,
                elapsed_s=context.elapsed_s)
            exc.design_run_record = write_run_result(context.output_dir, kind="design", protocol="local",
                algorithm=self.name, status="failed", source_status="workflow_error",
                error={"type": type(exc).__name__, "message": str(exc)}, seed=context.seed,
                artifacts={"error": "design_error.json", "checkpoint": "checkpoint.json"},
                cost={"llm_calls": context.calls, "candidate_evaluations": context.evaluations,
                      "design_time_s": exc.design_summary["elapsed_s"]})
            for tracker in context.trackers:
                tracker.finish()
            raise
