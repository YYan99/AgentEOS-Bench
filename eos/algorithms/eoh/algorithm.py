"""EoH 与项目预算、检查点及冻结产物的适配。"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import math
import random
import time
from urllib.error import HTTPError, URLError
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Sequence, Tuple
from eos.evaluation import evaluator
from eos.base.prompts import NORMALIZED_PROFIT_RULES
from eos.base.code import extract_algorithm_source
from eos.base.context import SearchAlgorithm
from eos.base.context import BudgetExceeded, DesignContext, DesignTask, WorkflowResult
from eos.evaluation.execution import ALLOWED_IMPORTS, compile_complete_program, execute_complete_program
from .prompt import (
    build_e1_prompt, build_e2_prompt, build_i1_prompt, build_m1_prompt, build_m2_prompt,
)


from eos.environment.planning.task_spec import COMPLETE_PROGRAM_RULES, INTERFACE_EXAMPLE, TEMPLATE

OPERATORS = ("E1", "E2", "M1", "M2")


@dataclass
class _ScoredCandidate:
    source: str
    source_sha256: str
    generation: int
    mean_reward: float
    legality_rate: float
    per_instance: List[Dict[str, Any]] = field(default_factory=list)
    parent_ids: List[str] = field(default_factory=list)
    artifact_id: str = ""
    error: str = ""
    fnle: str = ""

def _source_digest(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()

def _rank(candidates: Sequence[_ScoredCandidate]) -> List[_ScoredCandidate]:
    """Prioritize rules that are fully feasible on training instances, then compare average gains."""
    return sorted(
        candidates,
        key=lambda item: (
            -item.legality_rate,
            -item.mean_reward,
            item.source_sha256,
        ),
    )

class EoHAlgorithm(SearchAlgorithm):
    """按原版提示和操作顺序搜索，并接入项目运行上下文。"""
    system_prompt = COMPLETE_PROGRAM_RULES + NORMALIZED_PROFIT_RULES

    name = "eoh"
    state_key = "eoh_state"
    artifact_kind = "complete_algorithm"
    program_entrypoint = "solve"
    initialize_population = True
    offspring_per_generation = 4

    def __init__(self, population_size=8, elite_size=2, offspring_per_generation=4,
                 parent_count=2, require_valid_initialization=False,
                 allow_equal_scores=False, validation_selection=False,
                 num_samplers=1, num_instance_workers=1, request_timeout_s=120):
        self.evaluation_source_sha256 = evaluator.source_fingerprints()
        self.population_size = max(2, int(population_size))
        self.elite_size = max(1, int(elite_size))
        self.initial_population_size = self.population_size
        self.offspring_per_generation = int(offspring_per_generation)
        self.parent_count = int(parent_count)
        self.require_valid_initialization = bool(require_valid_initialization)
        self.allow_equal_scores = bool(allow_equal_scores)
        self.validation_selection = bool(validation_selection)
        self.num_samplers = int(num_samplers)
        self.num_instance_workers = int(num_instance_workers)
        self.request_timeout_s = float(request_timeout_s)
        if min(self.num_samplers, self.num_instance_workers, self.request_timeout_s) <= 0:
            raise ValueError("并发数和请求超时必须为正数")
        self.parallel_enabled = self.num_samplers > 1 or self.num_instance_workers > 1
        if self.parallel_enabled:
            self.scheduler_sha256 = hashlib.sha256(Path(__file__).with_name("parallel.py").read_bytes()).hexdigest()
        if not 1 <= self.parent_count <= self.population_size:
            raise ValueError('父代数必须在 1 与种群规模之间')
        if self.offspring_per_generation < 4 or self.offspring_per_generation % 4:
            raise ValueError('每轮子代数必须为 4 的正整数倍')
        self._active_ids = []
        self._pending_ids = []
        self._population_scores = {}
        self._completed_generations = 0
        self._active_operator = "I1"

    def _save_state(self, context, candidates):
        saved = dict(context.checkpoint_state.get(self.state_key, {}))
        saved.pop("reflections", None)
        records = [asdict(item) for item in candidates]
        saved.update(candidates=records,
                     random_state=self._random.getstate(),
                     implementation_version="research_v2",
                     generation_protocol="proposal_batch_v1",
                     completed_generations=self._completed_generations,
                     active_ids=list(self._active_ids),
                     pending_ids=list(self._pending_ids),
                     population_scores=dict(self._population_scores))
        context.checkpoint(self.state_key, saved)

    @staticmethod
    def _artifact_schema():
        return {"type": "planning_problem"}, {"type": "schedule"}


    def _restore(self, context: DesignContext) -> List[_ScoredCandidate]:
        saved = context.checkpoint_state.get(self.state_key, {})
        expected_version = "research_v2"
        if isinstance(saved, Mapping) and saved.get("candidates") and saved.get("implementation_version") != expected_version:
            raise ValueError("设计检查点的算法接口版本不匹配，请使用新的实验目录")
        if saved.get("candidates") and saved.get("generation_protocol") != "proposal_batch_v1":
            raise ValueError("旧检查点的代数协议不兼容，请使用新的实验目录")
        members = saved.get("candidates", []) if isinstance(saved, Mapping) else []
        restored: List[_ScoredCandidate] = []
        for item in members:
            if not isinstance(item, Mapping):
                continue
            item = dict(item)
            if "per_instance" not in item and item.get("artifact_id"):
                path = Path(context.output_dir) / "artifacts" / (item["artifact_id"] + ".json")
                item["per_instance"] = json.loads(path.read_text(encoding="utf-8"))["metadata"].get("per_instance", [])
            source = str(item.get("source", ""))
            if not source:
                continue
            restored.append(
                _ScoredCandidate(
                    source=source,
                    source_sha256=str(item.get("source_sha256") or _source_digest(source)),
                    generation=int(item.get("generation", 0)),
                    mean_reward=float(item.get("mean_reward", 0.0)),
                    legality_rate=float(item.get("legality_rate", 0.0)),
                    per_instance=list(item.get("per_instance", [])),
                    parent_ids=[str(parent) for parent in item.get("parent_ids", [])],
                    artifact_id=str(item.get("artifact_id", "")),
                    error=str(item.get("error", "")),
                    fnle=str(item.get("fnle", "")),
                )
            )
        return restored

    def _restore_workflow_state(self, context, candidates, saved_state):
        self._completed_generations = int(saved_state.get("completed_generations", 0))
        self._active_ids = list(saved_state.get("active_ids", []))
        self._pending_ids = list(saved_state.get("pending_ids", []))
        self._population_scores = dict(saved_state.get("population_scores", {}))
        self._random = random.Random(context.seed + context.calls)
        if saved_state.get("random_state"):
            def tuples(value):
                return tuple(tuples(v) for v in value) if isinstance(value, (tuple, list)) else value
            self._random.setstate(tuples(saved_state["random_state"]))

    def _parent_pool(self, candidates):
        by_id = {item.source_sha256: item for item in candidates}
        return [by_id[key] for key in self._active_ids if key in by_id and
                self._population_scores.get(key) is not None]

    def _update_active_population(self, candidate, candidates, generation):
        key = candidate.source_sha256
        if key in self._active_ids or key in self._pending_ids:
            return "duplicate_source"
        score = candidate.mean_reward if candidate.legality_rate == 1.0 and not candidate.error else None
        reason = "accepted" if score is not None else "invalid"
        if not self.allow_equal_scores and score is not None and any(self._population_scores.get(item) == score
                                    for item in self._active_ids + self._pending_ids):
            score = None
            reason = "duplicate_score"
        if score is None:
            return reason
        self._population_scores[key] = score
        self._pending_ids.append(key)
        return reason

    def _finish_generation(self, candidates, generation, context):
        """每个完整提案批次恰好筛选一次种群，重复或无效提案也消耗批次名额。"""
        before = list(self._active_ids)
        by_id = {c.source_sha256: c for c in candidates}
        merged = self._active_ids + self._pending_ids
        merged.sort(key=lambda key: self._population_scores[key], reverse=True)
        self._active_ids = merged[:self.population_size]
        self._pending_ids = []
        self._completed_generations = generation
        context._record_event({"type": "population_update", "generation": generation,
            "before": [by_id[key].artifact_id for key in before],
            "after": [{"artifact_id": by_id[key].artifact_id, "score": self._population_scores[key]}
                      for key in self._active_ids],
            "retained_count": len(self._active_ids), "at": time.time()})

    def _compile_program(self, source):
        return compile_complete_program(source)

    def _extract_source(self, response):
        return extract_algorithm_source(response)

    def _evaluate_instance(self, problem, program, seed, context):
        return execute_complete_program(problem, program, seed,
                                        context.budget.online_time_limit_s, method=self.name)

    def _runtime_metadata(self, context=None):
        return {"entrypoint": "solve", "implementation_version": "research_v2",
                "online_time_limit_s": context.budget.online_time_limit_s if context else None,
                "allowed_imports": list(ALLOWED_IMPORTS)}

    def _prompt(self, task, generation, parents, operator=None):
        description = task.description.strip() + "\nFollow the interface contract and execution limits in the system message."
        if not parents:
            return build_i1_prompt(description, TEMPLATE)
        individuals = [(parent.fnle or f"{{{parent.source_sha256[:12]}}}", parent.source)
                       for parent in parents]
        operator = operator or self._active_operator
        if operator == "E1":
            return build_e1_prompt(description, individuals, TEMPLATE)
        if operator == "E2":
            return build_e2_prompt(description, individuals, TEMPLATE)
        if operator == "M1":
            return build_m1_prompt(description, individuals[0], TEMPLATE)
        return build_m2_prompt(description, individuals[0], TEMPLATE)

    def _operator_for_child(self, generation, child_index, candidates, context):
        if generation == 1:
            self._active_operator = "I1"
            return "I1: generate initial solver"
        self._active_operator = OPERATORS[child_index % 4]
        return ("E1: generate structurally distinct solver",
                "E2: synthesize solver from shared parent ideas",
                "M1: modify parent solver structure",
                "M2: tune parent solver parameters")[child_index % 4]

    def _parents_for_child(self, generation, child_index, candidates, context):
        ranked = list(self._parent_pool(candidates))
        if not ranked:
            return []
        weights = [1.0 / (rank + len(ranked)) for rank in range(len(ranked))]
        count = self.parent_count if child_index % 4 in (0, 1) else 1
        selected = []
        for _ in range(min(count, len(ranked))):
            index = self._random.choices(range(len(ranked)), weights=weights, k=1)[0]
            selected.append(ranked.pop(index))
            weights.pop(index)
        return selected

    def _request_offspring(self, context, prompt, parents, operator):
        return context.request(stage=self.name, prompt=prompt,
                               system_prompt=self.system_prompt)

    def _evaluate_one(self, problem, program, index, context, split):
        """Delegate instance evaluation while retaining execution settings."""
        return evaluator.evaluate_instance(
            problem, program, seed=context.seed + index, index=index, split=split,
            execute=lambda problem, program, seed: self._evaluate_instance(
                problem, program, seed, context),
        )

    def _evaluate(self, task, source, context, problems=None, split="train"):
        """Evaluate the selected split without changing search decisions."""
        return evaluator.evaluate_program(
            source, list(problems if problems is not None else task.training_problems),
            compile_program=self._compile_program,
            evaluate_one=lambda problem, program, index: self._evaluate_one(
                problem, program, index, context, split),
            workflow=self.name, split=split,
            record_event=getattr(context, "_record_event", None),
        )

    def _make_candidate(
        self,
        task: DesignTask,
        response: str,
        generation: int,
        parents: Sequence[_ScoredCandidate],
        context: DesignContext,
        candidates: List[_ScoredCandidate],
        evaluated=None, prompt_sha256=None, evaluation_reserved=False,
    ) -> _ScoredCandidate:
        try:
            source = self._extract_source(response)
        except Exception:
            source = response.strip()
        mean_reward, legality_rate, details, error = (evaluated if evaluated is not None
            else self._evaluate(task, source, context))
        if not error and legality_rate < 1.0:
            error = "; ".join(
                "%s: %s" % (item.get("instance_id", ""), item.get("error", "Schedule invalid"))
                for item in details
                if not item.get("valid", False)
            ) or "Candidate did not pass feasibility validation on some training instances"
        source_sha256 = _source_digest(source)
        parent_ids = [
            parent.artifact_id
            for parent in parents
            if parent.artifact_id
            and parent.artifact_id != "%s-%s" % (self.artifact_kind, source_sha256[:12])
        ]
        context.record_evaluation(
            {
                "workflow": self.name,
                "generation": generation,
                "candidate_sha256": source_sha256,
                "mean_reward": mean_reward,
                "legality_rate": legality_rate,
                "valid": legality_rate == 1.0 and not error,
                "per_instance": details,
                "error": error,
            },
            **({"reserved": True} if evaluation_reserved else {})
        )
        duplicate = next(
            (
                item for item in candidates
                if item.source_sha256 == source_sha256
            ),
            None,
        )
        if duplicate is not None:
            context._record_event({
                "type": "duplicate_candidate",
                "workflow": self.name,
                "generation": generation,
                "candidate_sha256": source_sha256,
                "existing_artifact_id": duplicate.artifact_id,
            })
            self._save_state(context, candidates)
            return duplicate
        status = "evaluated" if legality_rate == 1.0 and not error else "invalid"
        input_schema, output_schema = self._artifact_schema()
        artifact = context.save_artifact(
            self.artifact_kind,
            source,
            metadata={
                "workflow": self.name,
                "runtime": self._runtime_metadata(context),
                "implementation_version": "research_v2",
                "generation": generation,
                "mean_reward": mean_reward,
                "legality_rate": legality_rate,
                "per_instance": details,
                "error": error,
                "prompt_sha256": prompt_sha256 if prompt_sha256 is not None else next(
                    (
                        str(event.get("prompt_sha256", ""))
                        for event in reversed(context.events)
                        if event.get("type") == "llm_call"
                    ),
                    "",
                ),
            },
            parent_ids=parent_ids,
            entrypoint=self.program_entrypoint,
            status=status,
            input_schema=input_schema,
            output_schema=output_schema,
        )
        candidate = _ScoredCandidate(
            fnle=response.split("def " + self.program_entrypoint, 1)[0].replace("```python", "").replace("```", "").strip(),
            source=source,
            source_sha256=source_sha256,
            generation=generation,
            mean_reward=mean_reward,
            legality_rate=legality_rate,
            per_instance=details,
            parent_ids=parent_ids,
            artifact_id=artifact.artifact_id,
            error=error,
        )
        candidates.append(candidate)
        self._save_state(context, candidates)
        return candidate

    def _search_serial(self, task, context):
        candidates = self._restore(context)
        saved_state = context.checkpoint_state.get(self.state_key, {})
        self._restore_workflow_state(context, candidates, saved_state)
        batch = saved_state.get("batch")

        def save_batch(value):
            current = dict(context.checkpoint_state.get(self.state_key, {}))
            current["batch"] = value
            context.checkpoint(self.state_key, current)

        while (
            (context.calls < context.budget.max_llm_calls or batch) and (context.elapsed_s < context.budget.max_design_time_s)
        ):
            initial = bool(batch["initial"]) if batch else not candidates
            generation = int(batch["generation"]) if batch else context.begin_generation(self.name)
            count = self.initial_population_size if initial else self.offspring_per_generation
            if batch is None:
                batch = {"initial": initial, "generation": generation, "next_child": 0}
                save_batch(batch)
            while int(batch["next_child"]) < count:
                child_index = int(batch["next_child"])
                if (context.calls >= context.budget.max_llm_calls or context.elapsed_s >= context.budget.max_design_time_s):
                    break
                with context.checkpoint_transaction():
                    parents = [] if initial else self._parents_for_child(
                        generation, child_index, candidates, context)
                    operator = self._operator_for_child(generation, child_index, candidates, context)
                    if not parents:
                        operator = "I1: generate initial solver"
                        self._active_operator = "I1"
                    context._record_event({"type": "evolution_operator", "workflow": self.name,
                                           "generation": generation, "child_index": child_index,
                                           "operator": operator, "call": context.calls + 1,
                                           "parent_ids": [p.artifact_id for p in parents],
                                           "parent_scores": [p.mean_reward for p in parents],
                                           "parent_pool_size": len(self._parent_pool(candidates))})
                    try:
                        response = self._request_offspring(
                            context, self._prompt(task, generation, parents), parents, operator)
                    except BudgetExceeded:
                        break
                    except (RuntimeError, TimeoutError) as exc:
                        cause = exc.__cause__ or exc
                        transient = (isinstance(cause, HTTPError) and cause.code in (408, 429, 500, 502, 503, 504)
                                     or isinstance(cause, URLError) and not isinstance(cause, HTTPError)
                                     or isinstance(cause, TimeoutError))
                        failures = int(batch.get('request_failures', 0)) + 1
                        if not transient or failures >= 3:
                            raise
                        batch['request_failures'] = failures
                        self._save_state(context, candidates)
                        save_batch(batch)
                        context._record_event({'type': 'llm_retry', 'call': context.calls,
                                               'generation': generation, 'attempt': failures})
                        time.sleep(min(2 ** failures, 8))
                        continue
                    batch['request_failures'] = 0
                    candidate = self._make_candidate(task, response, generation, parents, context, candidates)
                    reason = self._update_active_population(candidate, candidates, generation)
                    context._record_event({"type": "candidate_registration", "generation": generation,
                                           "call": context.calls, "artifact_id": candidate.artifact_id,
                                           "score": candidate.mean_reward, "reason": reason})
                    if not initial or not self.require_valid_initialization or reason == 'accepted':
                        batch["next_child"] = child_index + 1
                    self._save_state(context, candidates)
                    save_batch(batch)
            if batch["next_child"] < count:
                break
            self._finish_generation(candidates, generation, context)
            self._save_state(context, candidates)
            batch = None
            save_batch(None)

        return candidates, batch

    def _search(self, task: DesignTask, context: DesignContext) -> WorkflowResult:
        if self.parallel_enabled:
            from .parallel import search
            candidates, batch = search(self, task, context)
        else:
            candidates, batch = self._search_serial(task, context)
        training_elapsed_s = context.elapsed_s
        context._record_event({"type": "training_finished", "elapsed_s": training_elapsed_s,
            "completed_generations": self._completed_generations, "at": time.time()})
        validation_started = time.perf_counter()
        validation_cache = None
        if self.parallel_enabled and task.validation_problems:
            from .parallel import validate_finalists
            finalists = self._parent_pool(candidates) if self.validation_selection else _rank(candidates)[:1]
            validation_cache = validate_finalists(self, task, context, finalists)

        ranked = _rank(candidates)
        if not ranked:
            return WorkflowResult(
                workflow=self.name,
                metadata={ "candidate_count": 0, "best": None},
                status="invalid",
            )
        best = ranked[0]
        status = "best" if best.legality_rate == 1.0 and not best.error else "best_invalid"
        validation_metrics = None
        def record_validation_event(event):
            if validation_cache is not None:
                from .parallel import record_validation
                record_validation(self, context, event)
            else:
                context.record_evaluation(event)
        if task.validation_problems and self.validation_selection:
            finalists = self._parent_pool(candidates)
            validation_results = []
            selected = None
            for finalist in finalists:
                if validation_cache is not None and finalist.source_sha256 not in validation_cache:
                    break
                try:
                    reward, rate, rows, error = (validation_cache[finalist.source_sha256]
                        if validation_cache is not None and finalist.source_sha256 in validation_cache
                        else self._evaluate(task, finalist.source, context, problems=task.validation_problems, split='validation'))
                    record_validation_event({'workflow': self.name, 'split': 'validation',
                        'candidate_sha256': finalist.source_sha256, 'mean_reward': reward,
                        'legality_rate': rate, 'per_instance': rows, 'error': error})
                except BudgetExceeded:
                    break
                metrics = {'artifact_id': finalist.artifact_id, 'mean_reward': reward,
                           'legality_rate': rate, 'per_instance': rows, 'error': error}
                validation_results.append(metrics)
                if rate == 1.0 and not error and (selected is None or reward > selected[1]['mean_reward']):
                    selected = (finalist, metrics)
            validation_metrics = {'status': 'complete' if len(validation_results) == len(finalists)
                                  and finalists else 'incomplete',
                                  'candidates': validation_results}
            if selected is not None:
                best, selected_metrics = selected
                validation_metrics.update(selected_metrics)
                status = 'best'
            else:
                status = 'best_invalid'
                validation_metrics['status'] = 'no_valid_candidate'
        elif task.validation_problems:
            if validation_cache is not None and best.source_sha256 not in validation_cache:
                validation_metrics = {"status": "budget_exhausted"}
            else:
                try:
                    validation_reward, validation_rate, validation_rows, validation_error = (
                        validation_cache[best.source_sha256] if validation_cache is not None and best.source_sha256 in validation_cache
                        else self._evaluate(task, best.source, context, problems=task.validation_problems, split="validation"))
                    record_validation_event({
                        "workflow": self.name,
                        "split": "validation",
                        "candidate_sha256": best.source_sha256,
                        "mean_reward": validation_reward,
                        "legality_rate": validation_rate,
                        "error": validation_error,
                    })
                    validation_metrics = {
                        "mean_reward": validation_reward,
                        "legality_rate": validation_rate,
                        "per_instance": validation_rows,
                        "error": validation_error,
                    }
                except BudgetExceeded as exc:
                    validation_metrics = {"status": "budget_exhausted", "error": str(exc)}
        input_schema, output_schema = self._artifact_schema()
        artifact = context.save_artifact(
            self.artifact_kind,
            best.source,
            metadata={
                "workflow": self.name,
                "runtime": self._runtime_metadata(context),
                "implementation_version": "research_v2",
                "selected_as_best": True,
                "generation": best.generation,
                "mean_reward": best.mean_reward,
                "legality_rate": best.legality_rate,
                "per_instance": best.per_instance,
                "error": best.error,
                "validation": validation_metrics,
            },
            parent_ids=best.parent_ids,
            entrypoint=self.program_entrypoint,
            status=status,
            input_schema=input_schema,
            output_schema=output_schema,
        )
        self._save_state(context, candidates)
        complete_budget = context.calls >= context.budget.max_llm_calls and batch is None
        if self.validation_selection and task.validation_problems:
            complete_budget = complete_budget and validation_metrics.get('status') == 'complete'
        result_status = ("complete" if complete_budget else "budget_exhausted") if status == "best" else "invalid"
        return WorkflowResult(
            workflow=self.name,
            artifacts=(artifact,),
            metadata={

                "configured_budget_completed": complete_budget,
                "training_elapsed_s": training_elapsed_s,
                "validation_elapsed_s": time.perf_counter() - validation_started,
                "paper_main_budget_completed": bool(False),
                "completed_generations": self._completed_generations,
                "started_generations": context.generations,
                "generation_protocol": "proposal_batch_v1",
                "termination_reason": "llm_call_budget_completed" if complete_budget else "configured_budget_exhausted",
                "invalid_reason": best.error if status == "best_invalid" else "",
                "candidate_count": len(candidates),
                "evaluation_counting": "每个候选在一个数据划分上的评估计一次，编译失败也计一次",
                "instance_execution_counts": {split: sum(
                    event.get('type') == 'instance_execution' and event.get('split') == split
                    for event in context.events) for split in ('train', 'validation')},
                "training_instance_count": len(task.training_problems),
                "best": {
                    "artifact_id": artifact.artifact_id,
                    "source_sha256": best.source_sha256,
                    "mean_reward": best.mean_reward,
                    "legality_rate": best.legality_rate,
                    "generation": best.generation,
                    "per_instance": best.per_instance,
                },
                "population": [
                    {
                        "artifact_id": item.artifact_id,
                        "mean_reward": item.mean_reward,
                        "legality_rate": item.legality_rate,
                        "generation": item.generation,
                    }
                    for item in ranked
                ],
                "validation": validation_metrics,
            },
            status=result_status,
        )
