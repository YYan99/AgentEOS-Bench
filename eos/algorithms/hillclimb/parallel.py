"""Run candidate-level HillClimb with independent asynchronous lanes.

Each lane keeps its slot until sampling, evaluation and registration finish.
Only the coordinator changes the incumbent, budgets and checkpoint state.
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from queue import Queue
import time
from types import SimpleNamespace

from eos.base.context import BudgetExceeded, WorkflowResult, _write_checkpoint_atomic
from eos.environment.planning.task_spec import TEMPLATE


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_checkpoint_atomic(str(path), value)


def _digest(source):
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


class _EvaluationContext:
    """Keep worker events and execution time limits separate from run state."""

    def __init__(self, context):
        self.seed = context.seed
        self.calls = context.calls
        self.deadline = time.perf_counter() + (
            context.budget.max_design_time_s - context.elapsed_s
        )
        self.instance_limit = context.budget.online_time_limit_s
        self.budget = SimpleNamespace(online_time_limit_s=self.instance_limit)
        self.events = []

    def _check_time(self):
        remaining = self.deadline - time.perf_counter()
        if remaining <= 0:
            raise BudgetExceeded("Maximum design time budget reached")
        self.budget.online_time_limit_s = min(self.instance_limit, remaining)

    def _record_event(self, event):
        self.events.append(event)


def _evaluate(workflow, task, source, execution, path, generation=0, split="train"):
    """Persist a complete evaluation before returning it to the coordinator."""
    if path.exists():
        return _read(path)
    metrics = workflow._score(task, source, execution, split=split, generation=generation)
    result = dict(metrics=metrics, events=execution.events, finished_at_ns=time.time_ns())
    _write(path, result)
    return result


def _record_score(workflow, context, source, result, generation=0, split="train"):
    for event in result["events"]:
        context._record_event(dict(event, generation=generation))
    metrics = result["metrics"]
    context.record_evaluation(dict(
        workflow=workflow.name, split=split, generation=generation,
        candidate_sha256=_digest(source),
        valid=metrics["legality_rate"] == 1 and not metrics["error"], **metrics,
    ), reserved=True)


def design(workflow, task, context):
    """Evaluate the template, then share its improving incumbent across lanes."""
    root = Path(context.output_dir) / "proposals"
    state = context.checkpoint_state.get(workflow.state_key)
    if state and state.get("version") != 2:
        raise ValueError("HillClimb checkpoint version is incompatible")

    def save():
        context.checkpoint(workflow.state_key, state)

    if not state:
        try:
            initial = _evaluate(workflow, task, TEMPLATE, _EvaluationContext(context),
                                root / "template/evaluation.json")
        except BudgetExceeded:
            return WorkflowResult(workflow.name, status="incomplete")
        metrics = initial["metrics"]
        if metrics["error"] or metrics["legality_rate"] != 1:
            raise ValueError("HillClimb requires a feasible initial template")
        state = dict(version=2, best=dict(source=TEMPLATE, generation=0, **metrics),
                     jobs=[], completed_calls=0, valid_candidates=0,
                     candidate_count=0, validation=None)
        with context.checkpoint_transaction():
            _record_score(workflow, context, TEMPLATE, initial)
            save()

    jobs = state["jobs"]

    def directory(job):
        return root / ("sample-%06d" % job["generation"])

    def accept_response(job, response):
        try:
            source = workflow._extract_source(response)
        except Exception:
            source = response.strip()
        _write(directory(job) / "source.json", {"source": source})
        job["status"] = "evaluating"

    def fail(job, error):
        context._record_event(dict(
            type="sample_failed", workflow=workflow.name, call=job["call"],
            generation=job["generation"], error=str(error), at=time.time(),
        ))
        jobs.remove(job)
        state["completed_calls"] += 1

    def finish_sample(job, prepared, future):
        with context.checkpoint_transaction():
            try:
                response = future.result()
            except Exception as exc:
                context.finish_request(prepared, error=exc)
                fail(job, exc)
            else:
                context.finish_request(prepared, response=response)
                accept_response(job, response.text)
            save()

    def register(job, result):
        source = _read(directory(job) / "source.json")["source"]
        metrics, best = result["metrics"], state["best"]
        valid = metrics["legality_rate"] == 1 and not metrics["error"]
        accepted = valid and metrics["mean_reward"] > best["mean_reward"]
        with context.checkpoint_transaction():
            _record_score(workflow, context, source, result, job["generation"])
            artifact = workflow._artifact(
                source, metrics, context, job["generation"],
                "evaluated" if valid else "invalid", job["parent_ids"],
                call_id=job["call"], prompt_sha256=job["prompt_sha256"],
                parent_source_sha256=job["parent_source_sha256"],
                parent_generation=job["parent_generation"],
            )
            context._record_event(dict(
                type="candidate_registration", workflow=workflow.name,
                call=job["call"], generation=job["generation"],
                artifact_id=artifact.artifact_id, score=metrics["mean_reward"],
                previous_best_score=best["mean_reward"],
                parent_generation=job["parent_generation"],
                parent_source_sha256=job["parent_source_sha256"],
                reason="accepted" if accepted else "not_improved" if valid else "invalid",
                at=time.time(),
            ))
            if accepted:
                state["best"] = dict(
                    source=source, generation=job["generation"],
                    artifact_id=artifact.artifact_id, parent_ids=job["parent_ids"],
                    call_id=job["call"], prompt_sha256=job["prompt_sha256"],
                    parent_generation=job["parent_generation"],
                    parent_source_sha256=job["parent_source_sha256"], **metrics,
                )
                state["validation"] = None
            state["candidate_count"] += 1
            state["valid_candidates"] += int(valid)
            state["completed_calls"] += 1
            jobs.remove(job)
            save()

    # Recover durable replies before sending any new requests.
    for job in list(jobs):
        path = Path(context.output_dir) / "requests" / ("%04d.json" % job["call"])
        record = _read(path) if path.exists() else {}
        if record and not any(event.get("type") in {"llm_call", "llm_error"}
                              and event.get("call") == job["call"] for event in context.events):
            context._record_event(dict(
                record["record"], type="llm_error" if "error" in record else "llm_call",
                path=str(path), **({"error": record["error"]} if "error" in record else {}),
            ))
        if (directory(job) / "source.json").exists():
            job["status"] = "evaluating"
        elif job["status"] == "sampling":
            if "response" in record:
                accept_response(job, record["response"])
            else:
                fail(job, record.get("error", "Interrupted request has no saved response"))
    cached = [(job, _read(directory(job) / "evaluation.json")) for job in jobs
              if (directory(job) / "evaluation.json").exists()]
    for job, result in sorted(cached, key=lambda pair: pair[1]["finished_at_ns"]):
        register(job, result)
    save()

    completed, futures = Queue(), {}

    def submit(pool, kind, job, function, *args, prepared=None):
        future = pool.submit(function, *args)
        futures[future] = (kind, job, prepared)
        future.add_done_callback(completed.put)

    def evaluate_job(pool, job):
        source = _read(directory(job) / "source.json")["source"]
        submit(pool, "evaluate", job, _evaluate, workflow, task, source,
               _EvaluationContext(context), directory(job) / "evaluation.json",
               job["generation"])

    try:
        with ThreadPoolExecutor(max_workers=workflow.num_samplers) as samplers, \
                ThreadPoolExecutor(max_workers=workflow.num_evaluators) as evaluators:
            for job in jobs:
                evaluate_job(evaluators, job)
            while True:
                # Each lane evaluates its current response before requesting again.
                while (len(jobs) < workflow.num_samplers
                       and context.calls < context.budget.max_llm_calls
                       and context.elapsed_s < context.budget.max_design_time_s):
                    best = state["best"]
                    try:
                        prepared = context.prepare_request(
                            workflow.name, workflow._prompt(task, best),
                            system_prompt=workflow.system_prompt,
                            timeout_s=workflow.request_timeout_s,
                        )
                        try:
                            generation = context.begin_generation(workflow.name)
                        except BudgetExceeded:
                            context.calls -= 1
                            raise
                    except BudgetExceeded:
                        break
                    job = dict(
                        generation=generation, call=prepared["index"], status="sampling",
                        parent_ids=[best["artifact_id"]] if best.get("artifact_id") else [],
                        parent_generation=best["generation"],
                        parent_source_sha256=_digest(best["source"]),
                        prompt_sha256=prepared["prompt_hash"],
                    )
                    jobs.append(job)
                    save()
                    submit(samplers, "sample", job, context.client.complete,
                           prepared["request"], prepared=prepared)
                if not futures:
                    break
                future = completed.get()
                kind, job, prepared = futures.pop(future)
                if kind == "sample":
                    finish_sample(job, prepared, future)
                    if job in jobs:
                        evaluate_job(evaluators, job)
                else:
                    try:
                        result = future.result()
                    except BudgetExceeded:
                        # Preserve the reply for a resumed run with more time.
                        continue
                    register(job, result)
    finally:
        # Executor shutdown waits for outstanding requests. Preserve their replies
        # even if a different candidate interrupted the coordinator.
        for future, (kind, job, prepared) in futures.items():
            if kind == "sample" and future.done():
                finish_sample(job, prepared, future)
        save()

    best = state["best"]
    if (not jobs and task.validation_problems and (state['validation'] is None)):
        try:
            result = _evaluate(
                workflow, task, best["source"], _EvaluationContext(context),
                root / ("validation-" + _digest(best["source"])) / "evaluation.json",
                best["generation"], "validation",
            )
        except BudgetExceeded:
            pass
        else:
            with context.checkpoint_transaction():
                _record_score(workflow, context, best["source"], result,
                              best["generation"], "validation")
                state["validation"] = result["metrics"]
                save()

    complete = not jobs and context.calls >= context.budget.max_llm_calls
    status = ("complete" if complete else "budget_exhausted") if state["valid_candidates"] else "invalid"
    metrics = {key: best[key] for key in ("mean_reward", "legality_rate", "per_instance", "error")}
    artifact = workflow._artifact(
        best["source"], metrics, context, best["generation"],
        "best" if status != "invalid" else "best_invalid", best.get("parent_ids", ()),
        selected_as_best=True, validation=state["validation"],
        **{key: best[key] for key in ("call_id", "prompt_sha256", "parent_generation",
                                      "parent_source_sha256") if key in best},
    )
    return WorkflowResult(workflow.name, artifacts=(artifact,), status=status, metadata=dict(
        status=status, configured_budget_completed=complete,
        candidate_count=state["candidate_count"], valid_candidates=state["valid_candidates"],
        completed_generations=state["completed_calls"], generation_protocol="asynchronous_one_call_v2",
        termination_reason="configured_budget_completed" if complete else "configured_budget_exhausted",
        invalid_reason="No feasible model candidate" if status == "invalid" else "",
        best_is_template=best["generation"] == 0,
        best=dict(best, source_sha256=artifact.source_sha256, artifact_id=artifact.artifact_id),
        validation=state["validation"], training_instance_count=len(task.training_problems),
        pending_candidates=len(jobs),
        instance_execution_counts={split: sum(event.get("type") == "instance_execution"
            and event.get("split") == split for event in context.events)
            for split in ("train", "validation")},
    ))
