"""FunSearch 项目工作流：候选、提示、评价、岛管理和冻结重放。"""
from __future__ import annotations

import hashlib
import ast
import numpy as np
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from eos.evaluation import evaluator
from eos.base.prompts import RAW_PROFIT_RULES
from eos.base.code import extract_algorithm_source, code_fence_candidates
from eos.adapters.llm4ad.llm import SampleTrimmer
from .funsearch import FunSearch
from .programs_database import ProgramsDatabaseConfig
from eos.base.context import SearchAlgorithm
from eos.base.context import BudgetExceeded, DesignContext, DesignTask, WorkflowResult
from eos.evaluation.execution import ALLOWED_IMPORTS, compile_complete_program, execute_complete_program
from eos.environment.planning.task_spec import COMPLETE_PROGRAM_RULES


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
    """Rank feasible candidates by mean raw training profit."""
    return sorted(
        [item for item in candidates if item.legality_rate == 1.0 and not item.error],
        key=lambda item: (
            -item.mean_reward,
            item.source_sha256,
        ),
    )




class FunSearchAlgorithm(SearchAlgorithm):
    """Adapt the single FunSearch engine to project tasks, budgets and artifacts."""
    system_prompt = COMPLETE_PROGRAM_RULES + RAW_PROFIT_RULES
    name = "funsearch"
    state_key = "funsearch_state"
    artifact_kind = "complete_algorithm"
    program_entrypoint = "solve"

    def __init__(self, num_islands=10, functions_per_prompt=2,
                 reset_period=14400, cluster_temperature=0.1,
                 temperature_period=30000, samples_per_prompt=4):
        self.evaluation_source_sha256 = evaluator.source_fingerprints()
        if samples_per_prompt < 1:
            raise ValueError("samples_per_prompt must be positive")
        self.samples_per_prompt = samples_per_prompt
        self.database_config = asdict(ProgramsDatabaseConfig(
            num_islands=num_islands,
            functions_per_prompt=functions_per_prompt,
            reset_period=reset_period,
            cluster_sampling_temperature_init=cluster_temperature,
            cluster_sampling_temperature_period=temperature_period))

    def _rank_candidates(self, candidates):
        """按工作流的选择规则排序最终候选。"""
        return _rank(candidates)

    def _restore(self, context: DesignContext) -> List[_ScoredCandidate]:
        saved = context.checkpoint_state.get(self.state_key, {})
        expected_version = "funsearch_unified_v1"
        if isinstance(saved, Mapping) and saved.get("candidates") and saved.get("implementation_version") != expected_version:
            raise ValueError("设计检查点的算法接口版本不匹配，请使用新的实验目录")
        members = saved.get("candidates", []) if isinstance(saved, Mapping) else []
        restored: List[_ScoredCandidate] = []
        for item in members:
            if not isinstance(item, Mapping):
                continue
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

    def _save_state(
        self, context: DesignContext, candidates: Sequence[_ScoredCandidate]
    ) -> None:
        context.checkpoint(self.state_key, {
            "candidates": [asdict(item) for item in candidates],
            "program_database": self._search_engine._database.state_dict(),
            "sample_count": self._search_engine._tot_sample_nums,
            "implementation_version": "funsearch_unified_v1",
        })

    def _make_candidate(
        self,
        task: DesignTask,
        response: str,
        generation: int,
        parents: Sequence[_ScoredCandidate],
        context: DesignContext,
        candidates: List[_ScoredCandidate],
        llm_call=None,
    ) -> _ScoredCandidate:
        try:
            source = self._extract_source(response)
        except Exception:
            source = response.strip()
        context._check_time()
        mean_reward, legality_rate, details, error = self._evaluate(
            task, source, context
        )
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
                "call": llm_call,
                "mean_reward": mean_reward,
                "legality_rate": legality_rate,
                "valid": legality_rate == 1.0 and not error,
                "per_instance": details,
                "error": error,
            }, reserved=True
        )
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
                "llm_call": llm_call,
                "mean_reward": mean_reward,
                "legality_rate": legality_rate,
                "per_instance": details,
                "error": error,
                "prompt_sha256": next(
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
        return candidate

    def _runtime_metadata(self, context=None):
        result = {"entrypoint": "solve", "implementation_version": "research_v2",
                  "online_time_limit_s": context.budget.online_time_limit_s if context else None,
                  "allowed_imports": list(ALLOWED_IMPORTS)}
        result.update({"search_engine": "FunSearch", "search_version": "funsearch_unified_v1",
                       "score": "mean_raw_profit",
                       "samples_per_prompt": self.samples_per_prompt,
                       "database_config": self.database_config})
        return result

    def _search(self, task: DesignTask, context: DesignContext) -> WorkflowResult:
        candidates = self._restore(context)
        runtime = _ProjectRuntime(self, task, context, candidates)
        saved = context.checkpoint_state.get(self.state_key, {})
        self._search_engine = FunSearch(runtime=runtime, num_samplers=1, num_evaluators=1,
                                 samples_per_prompt=self.samples_per_prompt, max_sample_nums=None,
                                 db_config=ProgramsDatabaseConfig(**self.database_config),
                                 resume_mode=bool(saved.get("program_database", {}).get("islands")
                                                  and any(saved["program_database"]["counts"])))
        if saved.get("program_database"):
            self._search_engine._database.load_state_dict(saved["program_database"])
            self._search_engine._tot_sample_nums = saved["sample_count"]
        try:
            self._search_engine.run()
        except BudgetExceeded:
            self._save_state(context, candidates)

        ranked = self._rank_candidates(candidates)
        if not ranked:
            return WorkflowResult(
                workflow=self.name,
                metadata={ "candidate_count": 0, "best": None},
                status="invalid",
            )
        best = ranked[0]
        status = "best" if best.legality_rate == 1.0 and not best.error else "best_invalid"
        validation_metrics = None
        if task.validation_problems:
            if (context.elapsed_s >= context.budget.max_design_time_s):
                validation_metrics = {"status": "budget_exhausted"}
            else:
                try:
                    validation_reward, validation_rate, validation_rows, validation_error = self._evaluate(
                        task,
                        best.source,
                        context,
                        problems=task.validation_problems,
                        split="validation",
                    )
                    context.record_evaluation({
                        "workflow": self.name,
                        "split": "validation",
                        "candidate_sha256": best.source_sha256,
                        "mean_reward": validation_reward,
                        "legality_rate": validation_rate,
                        "error": validation_error,
                        "per_instance": validation_rows,
                    }, reserved=True)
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
        complete_budget = context.calls >= context.budget.max_llm_calls
        result_status = ("complete" if complete_budget else "budget_exhausted") if status == "best" else "invalid"
        return WorkflowResult(
            workflow=self.name,
            artifacts=(artifact,),
            metadata={

                "configured_budget_completed": complete_budget,
                "paper_main_budget_completed": False,
                "completed_generations": context.generations,
                "termination_reason": "llm_call_budget_completed" if complete_budget else "configured_budget_exhausted",
                "invalid_reason": best.error if status == "best_invalid" else "",
                "candidate_count": len(candidates),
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

    def _extract_source(self, response):
        return extract_algorithm_source(response)

    def _compile_program(self, source):
        return compile_complete_program(source)

    def _evaluate_instance(self, problem, program, seed, context):
        return execute_complete_program(problem, program, seed,
                                        min(context.budget.online_time_limit_s,
                                            max(0.01, context.budget.max_design_time_s - context.elapsed_s)), method=self.name)


    def _evaluate(self, task, source, context, problems=None, split="train"):
        """Delegate evaluation while preserving the method's objective and budget."""
        def execute(problem, program, seed):
            context._check_time()
            return self._evaluate_instance(problem, program, seed, context)

        return evaluator.evaluate_program(
            source, list(problems if problems is not None else task.training_problems),
            compile_program=self._compile_program,
            evaluate_one=lambda problem, program, index: evaluator.evaluate_instance(
                problem, program, execute=execute, seed=context.seed + index,
                index=index, split=split, objective="raw", schedule_format="full"),
            workflow=self.name, split=split,
        )

    def _artifact_schema(self):
        return {"type": "planning_problem"}, {"type": "schedule"}



class _ProjectRuntime:
    """Supply project I/O to the common engine; never select or register parents here."""

    template_program = '''def solve(problem, seed=0):
    """Build a feasible schedule by greedily inserting high-profit-rate tasks.

    Args:
        problem: Planning problem with validated candidate insertion.
        seed: Seed recorded in the returned schedule.

    Returns:
        A schedule containing only accepted candidate placements.
    """
    state = problem.initial_state()
    tasks = problem.snapshot.task_by_id()
    candidates = sorted(
        problem.candidates(),
        key=lambda candidate: (
            -tasks[candidate.task_id].profit / candidate.duration_s,
            -tasks[candidate.task_id].profit,
            candidate.window_end_s,
            candidate.candidate_id,
        ),
    )
    for candidate in candidates:
        if problem.remaining_time_s() <= 1.0:
            break
        if tasks[candidate.task_id].profit <= 0:
            continue
        # Let the environment find the earliest feasible start and check constraints.
        placement = problem.place(state, candidate.candidate_id)
        if placement.accepted:
            state = placement.state
    return problem.to_schedule(state, 'funsearch', seed)
'''

    def __init__(self, workflow, task, context, candidates):
        self.workflow, self.task, self.context = workflow, task, context
        self.candidates = candidates
        self.rng = np.random.RandomState(context.seed)
        self.parents = []
        self.generation = 0
        self.active_call = None
        self.sample_calls = []
        self.pending_error = None

    def can_sample(self):
        c = self.context
        return (c.calls < c.budget.max_llm_calls
                and c.elapsed_s < c.budget.max_design_time_s)

    def transaction(self):
        return self.context.checkpoint_transaction()

    def begin_sample(self, prompt):
        self.generation = self.context.begin_generation("funsearch")
        self.version = prompt.version_generated - 1
        by_hash = {c.source_sha256: c for c in self.candidates}
        self.parents = [by_hash[digest] for source in prompt.parent_sources
                        if (digest := _source_digest(source.strip())) in by_hash]
        self.context.events.append({"type": "funsearch_prompt", "island_id": prompt.island_id,
                                    "generation": self.generation,
                                    "parent_sources": list(prompt.parent_sources)})

    def draw_samples(self, prompts):
        result = []
        self.sample_calls = []
        self.pending_error = None
        c = self.context
        limit = int(min(len(prompts), c.budget.max_llm_calls - c.calls))
        for prompt in prompts[:limit]:
            try:
                response = self.context.request(
                    stage="funsearch", prompt=self.task.description + "\n" + prompt,
                    system_prompt=self.workflow.system_prompt +
                    "\nComplete only the final version of solve. Return its full function or indented body. "
                    "Keep imports and helper functions inside solve. Do not call earlier versions. "
                    "Maximize mean training profit; infeasible schedules are rejected.")
            except Exception as exc:
                self.pending_error = exc
                break
            self.sample_calls.append(c.calls)
            body = ""
            for block in code_fence_candidates(response):
                if block.lstrip("\n").startswith(("  ", "\t")):
                    try:
                        ast.parse("def solve(problem, seed=0):\n" + block.strip("\n"))
                    except SyntaxError:
                        pass
                    else:
                        body = block.strip("\n")
                        break
                source = block.strip()
                try:
                    tree = ast.parse(source)
                except SyntaxError:
                    # A completion body retains indentation and has no outer header.
                    try:
                        ast.parse("def solve(problem, seed=0):\n" + block.strip("\n"))
                    except SyntaxError:
                        continue
                    body = block.strip("\n")
                    break
                if (len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef)
                        and tree.body[0].name in {"solve", "solve_v%d" % self.version}
                        and not tree.body[0].decorator_list):
                    body = SampleTrimmer.auto_trim(source)
                    break
            result.append(body)
        return result

    def select_response(self, index):
        self.active_call = self.sample_calls[index]

    def evaluate_program_record_time(self, program):
        started = time.perf_counter()
        candidate = self.workflow._make_candidate(
            self.task, str(program), self.generation, self.parents, self.context, self.candidates,
            llm_call=self.active_call)
        score = candidate.mean_reward if candidate.legality_rate == 1.0 and not candidate.error else None
        return score, time.perf_counter() - started

    def invalid_response(self, response):
        self.context.record_evaluation({"workflow": "funsearch", "generation": self.generation,
            "call": self.active_call,
            "valid": False, "error": "Response is not a standalone solve function", "mean_reward": 0.0},
            reserved=True)

    def checkpoint(self, search):
        self.workflow._save_state(self.context, self.candidates)
