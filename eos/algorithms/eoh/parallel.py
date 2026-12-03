"""EoH 代内流水线：主线程持有状态，采样与实例执行使用独立线程池。"""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError, URLError

from eos.evaluation import evaluator
from eos.base.context import BudgetExceeded, _write_checkpoint_atomic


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


def _persist(workflow, context, candidates, batch):
    current = context.checkpoint_state.setdefault(workflow.state_key, {})
    current["batch"] = batch
    current["scheduler_version"] = 1
    workflow._save_state(context, candidates)


def _run_instance(workflow, problem, program, index, seed, budget, deadline, split):
    """任务实际开始时检查总时限，不把队列等待计入单实例时限。"""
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
    problems = task.training_problems if split == "train" else task.validation_problems
    for job in jobs:
        if job["status"] != "evaluating":
            continue
        if job["id"] not in programs:
            try:
                programs[job["id"]] = workflow._compile_program(_read(job["source_path"])["source"])
            except Exception as exc:
                job["compile_error"] = "程序编译失败：%s" % exc
                job["status"] = "evaluated"
                continue
        for index, problem in enumerate(problems):
            key = str(index)
            path = str(Path(job["directory"]) / ("instance-%d.json" % index))
            if key not in job["rows"] and Path(path).exists():
                job["rows"][key] = path
                _instance_event(workflow, context, job, _read(path))
            if key in job["rows"] or (job["id"], index) in job.setdefault("running", set()):
                continue
            if context.elapsed_s >= context.budget.max_design_time_s:
                continue
            # 子线程只接收只读执行参数，排队时间不占用实例时限。
            deadline = time.perf_counter() + context.budget.max_design_time_s - context.elapsed_s
            future = pool.submit(_run_instance, workflow, problem, programs[job["id"]],
                                 index, context.seed, context.budget, deadline, split)
            futures[future] = ("instance", job, index, path)
            job["running"].add((job["id"], index))
        if len(job["rows"]) == len(problems):
            job["status"] = "evaluated"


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
    # Future 和执行中索引只属于当前进程，不进入恢复状态。
    return [{k: v for k, v in job.items() if k != "running"} for job in jobs]


def search(workflow, task, context):
    candidates = workflow._restore(context)
    saved = context.checkpoint_state.get(workflow.state_key, {})
    if saved.get("candidates") and saved.get("scheduler_version") != 1:
        raise ValueError("并行调度检查点不兼容，请使用新的实验目录")
    workflow._restore_workflow_state(context, candidates, saved)
    batch = saved.get("batch")
    root = Path(context.output_dir) / "proposals"
    root.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=workflow.num_samplers) as sampling, \
            ThreadPoolExecutor(max_workers=workflow.num_instance_workers) as evaluation:
        while batch or context.calls < context.budget.max_llm_calls:
            if context.elapsed_s >= context.budget.max_design_time_s:
                break
            if batch is None:
                if context.calls >= context.budget.max_llm_calls:
                    break
                with context.checkpoint_transaction():
                    generation = context.begin_generation(workflow.name)
                    batch = {"initial": not candidates, "generation": generation,
                             "next_child": 0, "next_proposal": 0, "jobs": [], "started_at": time.time()}
                    _persist(workflow, context, candidates, batch)
            generation = batch["generation"]
            count = workflow.initial_population_size if batch["initial"] else workflow.offspring_per_generation
            jobs = batch["jobs"]
            if not jobs:
                available = min(count - batch['next_child'], context.budget.max_llm_calls - context.calls)
                if available <= 0:
                    break
                # 全部父代选择先于调用额度变化；保留随机状态以供续跑。
                for offset in range(int(available)):
                    child = batch["next_child"] + offset
                    parents = [] if batch["initial"] else workflow._parents_for_child(generation, child, candidates, context)
                    operator = ("E1", "E2", "M1", "M2")[child % 4] if parents else "I1"
                    identifier = "g%03d-p%04d" % (generation, batch["next_proposal"])
                    batch["next_proposal"] += 1
                    directory = root / identifier
                    directory.mkdir(exist_ok=True)
                    prompt = workflow._prompt(task, generation, parents, operator=operator)
                    _write(directory / "proposal.json", {"prompt": prompt, "operator": operator,
                        "parent_ids": [p.source_sha256 for p in parents]})
                    jobs.append({"id": identifier, "child_index": child, "directory": str(directory),
                        "source_path": str(directory / "source.json"), "status": "ready", "attempt": 0,
                        "parent_ids": [p.source_sha256 for p in parents], "operator": operator,
                        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "rows": {}})
                _persist(workflow, context, candidates, batch)
            futures, programs = {}, {}
            # 已发出但未确认的请求消耗原额度；已有落盘响应优先回收。
            for job in jobs:
                if job["status"] == "sampling":
                    path = Path(context.output_dir) / "requests" / ("%04d.json" % job["call_id"])
                    if path.exists() and "response" in _read(path):
                        record = _read(path)
                        _write(job["source_path"], {"source": _source(workflow, record["response"]), "response": record["response"]})
                        job["status"] = "evaluating"
                    else:
                        job["status"] = "ready"
                        if job["attempt"] >= 3:
                            raise RuntimeError("请求结果未知且已达到重试上限：" + job["id"])
            def save():
                batch["jobs"] = _snapshot_jobs(jobs)
                _persist(workflow, context, candidates, batch)
            while True:
                for job in jobs:
                    if job["status"] != "ready" or time.time() < job.get("retry_at", 0):
                        continue
                    if context.calls >= context.budget.max_llm_calls or context.elapsed_s >= context.budget.max_design_time_s:
                        continue
                    prompt = _read(Path(job["directory"]) / "proposal.json")["prompt"]
                    with context.checkpoint_transaction():
                        prepared = context.prepare_request(stage=workflow.name, prompt=prompt,
                            system_prompt=workflow.system_prompt, timeout_s=workflow.request_timeout_s)
                        job.update(status="sampling", call_id=prepared["index"], attempt=job["attempt"] + 1)
                        by_id = {c.source_sha256: c for c in candidates}
                        context._record_event({"type": "evolution_operator", "workflow": workflow.name,
                            "generation": generation, "child_index": job["child_index"], "proposal_id": job["id"],
                            "operator": job["operator"], "call": job["call_id"],
                            "parent_ids": [by_id[k].artifact_id for k in job["parent_ids"]],
                            "parent_scores": [by_id[k].mean_reward for k in job["parent_ids"]],
                            "parent_pool_size": len(workflow._parent_pool(candidates))})
                        save()
                    futures[sampling.submit(context.client.complete, prepared["request"])] = ("sample", job, prepared)
                with context.checkpoint_transaction():
                    _evaluate_jobs(workflow, task, context, jobs, evaluation, futures, programs, "train")
                    # 顺序提交；允许后续已完成结果保留在磁盘，不阻塞其执行。
                    for job in jobs:
                        if job["status"] == "committed":
                            continue
                        if job["status"] != "evaluated":
                            break
                        by_id = {c.source_sha256: c for c in candidates}
                        candidate = workflow._make_candidate(task, _read(job["source_path"])["response"],
                            generation, [by_id[k] for k in job["parent_ids"]], context, candidates,
                            evaluated=_result(job), prompt_sha256=job["prompt_sha256"], evaluation_reserved=True)
                        reason = workflow._update_active_population(candidate, candidates, generation)
                        context._record_event({"type": "candidate_registration", "generation": generation,
                            "proposal_id": job["id"], "call": job["call_id"], "artifact_id": candidate.artifact_id,
                            "score": candidate.mean_reward, "reason": reason})
                        job["status"] = "committed"
                        if not batch["initial"] or not workflow.require_valid_initialization or reason == "accepted":
                            batch["next_child"] += 1
                    save()
                if all(j["status"] == "committed" for j in jobs):
                    break
                if not futures:
                    if any(j["status"] == "ready" for j in jobs) and context.calls < context.budget.max_llm_calls and context.elapsed_s < context.budget.max_design_time_s:
                        time.sleep(0.1)
                        continue
                    break
                completed, _ = wait(futures, timeout=1, return_when=FIRST_COMPLETED)
                if not completed:
                    continue
                with context.checkpoint_transaction():
                    for future in completed:
                        entry = futures.pop(future)
                        kind, job = entry[:2]
                        if kind == "sample":
                            prepared = entry[2]
                            try:
                                response = future.result()
                            except Exception as exc:
                                context.finish_request(prepared, error=exc)
                                if not _transient(exc) or job["attempt"] >= 3:
                                    raise
                                job.update(status="ready", retry_at=time.time() + min(2 ** job["attempt"], 8))
                                context._record_event({"type": "llm_retry", "proposal_id": job["id"],
                                    "call": job["call_id"], "attempt": job["attempt"], "generation": generation})
                            else:
                                context.finish_request(prepared, response=response)
                                _write(job["source_path"], {"source": _source(workflow, response.text), "response": response.text})
                                job["status"] = "evaluating"
                        else:
                            index, path = entry[2:]
                            row = future.result()
                            if row is None:
                                job["running"].discard((job["id"], index))
                                continue
                            _write(path, row)
                            job["rows"][str(index)] = path
                            job["running"].discard((job["id"], index))
                            _instance_event(workflow, context, job, row)
                    save()
            if not all(j["status"] == "committed" for j in jobs):
                break
            with context.checkpoint_transaction():
                batch["jobs"] = []
                if batch["next_child"] >= count:
                    workflow._finish_generation(candidates, generation, context)
                    context._record_event({"type": "generation_timing", "generation": generation,
                        "runtime_s": time.time() - batch["started_at"]})
                    batch = None
                _persist(workflow, context, candidates, batch)
    return candidates, batch


def validate_finalists(workflow, task, context, finalists):
    """验证实例也共用执行池，结果落盘后由现有选择逻辑计数与提交。"""
    recorded = context.checkpoint_state.get(workflow.state_key, {}).get("validation_recorded", [])
    jobs = []
    root = Path(context.output_dir) / "validation"
    root.mkdir(exist_ok=True)
    for candidate in finalists:
        directory = root / candidate.source_sha256
        directory.mkdir(exist_ok=True)
        source_path = directory / "source.json"
        _write(source_path, {"source": candidate.source})
        jobs.append({"id": candidate.source_sha256, "status": "evaluating", "rows": {},
                     "source_path": str(source_path), "directory": str(directory)})
    futures, programs = {}, {}
    with ThreadPoolExecutor(max_workers=workflow.num_instance_workers) as pool:
        _evaluate_jobs(workflow, task, context, jobs, pool, futures, programs, "validation")
        while futures:
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                _, job, index, path = futures.pop(future)
                row = future.result()
                if row is None:
                    continue
                _write(path, row)
                job["rows"][str(index)] = path
                _instance_event(workflow, context, job, row)
        _evaluate_jobs(workflow, task, context, jobs, pool, futures, programs, "validation")
    return {j["id"]: _result(j) for j in jobs if j["status"] == "evaluated"}


def record_validation(workflow, context, event):
    """验证计数和恢复标记在同一次快照中提交。"""
    with context.checkpoint_transaction():
        state = context.checkpoint_state.setdefault(workflow.state_key, {})
        recorded = state.setdefault("validation_recorded", [])
        key = event["candidate_sha256"]
        if key not in recorded:
            context.record_evaluation(event, reserved=True)
            recorded.append(key)
