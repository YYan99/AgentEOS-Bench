"""Parallel instance evaluation and persisted recovery for independent programs."""
import json
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from eos.evaluation import evaluator
from eos.base.context import _write_checkpoint_atomic

def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path, value):
    _write_checkpoint_atomic(str(path), value)


def _aggregate(rows):
    """Aggregate instance records in the coordinator's original order."""
    return evaluator.aggregate_records(rows)


def _transient(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, HTTPError):
            return exc.code in (408, 429, 500, 502, 503, 504)
        if isinstance(exc, (TimeoutError, URLError)):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _source(workflow, response):
    try:
        return workflow._extract_source(response)
    except Exception:
        return response.strip()


def _run_instance(workflow, problem, program, index, seed, budget, deadline, split):
    """Check the deadline when execution starts; exclude queue time from the instance limit."""
    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        return None
    execution_context = SimpleNamespace(seed=seed, budget=SimpleNamespace(
        online_time_limit_s=min(budget.online_time_limit_s, remaining)))
    started_at = time.time()
    row = workflow._evaluate_one(problem, program, index, execution_context, split)
    row.update(started_at=started_at, finished_at=time.time())
    return row


def _evaluate_jobs(workflow, task, context, jobs, pool, futures, programs, split):
    changed = False
    problems = task.training_problems if split == "train" else task.validation_problems
    for job in jobs:
        if job["status"] != "evaluating":
            continue
        if job["id"] not in programs:
            try:
                programs[job["id"]] = workflow._compile_program(_read(job["source_path"])["source"])
            except Exception as exc:
                job["compile_error"] = "Program compilation failed: %s" % exc
                job["status"] = "evaluated"
                changed = True
                continue
        for index, problem in enumerate(problems):
            key = str(index)
            path = str(Path(job["directory"]) / ("instance-%d.json" % index))
            if key not in job["rows"] and Path(path).exists():
                job["rows"][key] = path
                changed = True
                _instance_event(workflow, context, job, _read(path))
            if key in job["rows"] or (job["id"], index) in job.setdefault("running", set()):
                continue
            if context.elapsed_s >= context.budget.max_design_time_s:
                continue
            # Workers receive execution settings; queue time does not consume the instance limit.
            deadline = time.perf_counter() + context.budget.max_design_time_s - context.elapsed_s
            future = pool.submit(_run_instance, workflow, problem, programs[job["id"]],
                                 index, context.seed, context.budget, deadline, split)
            futures[future] = ("instance", job, index, path)
            job["running"].add((job["id"], index))
        if len(job["rows"]) == len(problems):
            job["status"] = "evaluated"
            changed = True
    return changed


def _instance_event(workflow, context, job, row):
    if any(e.get("type") == "instance_execution" and e.get("proposal_id") == job["id"]
           and e.get("split") == row["split"] and e.get("instance_id") == row["instance_id"]
           for e in context.events):
        return
    context._record_event({"type": "instance_execution", "workflow": workflow.name,
        "proposal_id": job["id"], "split": row["split"], "instance_id": row["instance_id"],
        "valid": row["valid"], "runtime_s": row["runtime_s"],
        "started_at": row.get("started_at"), "finished_at": row.get("finished_at")})


def _result(job):
    if job.get("compile_error"):
        return 0.0, 0.0, [], job["compile_error"]
    return _aggregate([_read(job["rows"][k]) for k in sorted(job["rows"], key=int)])


def _snapshot_jobs(jobs):
    # Futures and running indices are process-local and are not persisted.
    return [{k: v for k, v in job.items() if k != "running"} for job in jobs]




def evaluate_one(self, problem, program, index, context, split):
    """Delegate instance evaluation while retaining execution settings."""
    return evaluator.evaluate_instance(
        problem, program, seed=context.seed + index, index=index, split=split,
        execute=lambda problem, program, seed: self._evaluate_instance(
            problem, program, seed, context),
    )

