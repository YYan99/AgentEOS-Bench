"""Adapt the local ReEvo engine to scheduling tasks and project records."""

from __future__ import annotations

import hashlib
import time

import numpy as np

from eos.evaluation import evaluator
from eos.algorithms.reevo import evaluation as algorithm_evaluation
from eos.base.prompts import RAW_PROFIT_RULES
from eos.adapters.llm4ad.code import TextFunctionProgramConverter
from eos.base.context import SearchAlgorithm
from eos.base.context import BudgetExceeded, WorkflowResult
from eos.adapters.llm4ad.llm import SampleTrimmer
from eos.environment.planning.task_spec import COMPLETE_PROGRAM_RULES
from eos.evaluation.execution import ALLOWED_IMPORTS

from .reevo import ReEvo


UPSTREAM_COMMIT = "ffb6acf64497be93932c98d25369352efd3865cf"
SEARCH_VERSION = "reevo_llm4ad_ffb6acf_v1"
TEMPLATE = '''import math
import random
import time

def solve(problem, seed=0):
    """Return a feasible satellite schedule."""
    return {"selected_candidate_ids": [], "start_times_s": {}}
'''


def _digest(source):
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


class ReEvoAlgorithm(SearchAlgorithm):
    """Supply project interfaces without overriding ReEvo search decisions.

    Args:
        population_size: Retained population and offspring batch size.
        mutation_rate: Upstream elite mutation count is floor(rate * size).
    """
    system_prompt = COMPLETE_PROGRAM_RULES + RAW_PROFIT_RULES

    name = "reevo"
    state_key = "reevo_state"
    artifact_kind = "complete_algorithm"
    program_entrypoint = "solve"

    def __init__(self, population_size=20, mutation_rate=0.5):
        self.evaluation_source_sha256 = evaluator.source_fingerprints()
        if population_size < 1 or not 0 <= mutation_rate <= 1:
            raise ValueError("Invalid ReEvo population size or mutation rate")
        self.population_size = population_size
        self.mutation_rate = mutation_rate

    def _search(self, task, context):
        """Run one engine, then freeze the best feasible training candidate."""
        saved = context.checkpoint_state.get(self.state_key, {})
        if saved and saved.get("implementation_version") != SEARCH_VERSION:
            raise ValueError(
                "ReEvo checkpoint predates the pinned search; use a new run directory"
            )
        runtime = _ProjectRuntime(
            self, task, context, saved.get("candidates", [])
        )
        search = ReEvo(
            runtime=runtime,
            pop_size=self.population_size,
            mutation_rate=self.mutation_rate,
            max_sample_nums=None,
        )
        if saved:
            search.load_state_dict(saved["engine"])
        termination = "llm_call_budget_completed"
        try:
            search.run()
        except BudgetExceeded as exc:
            termination = str(exc)
        finally:
            runtime.checkpoint(search)

        valid = [item for item in runtime.candidates if item["valid"]]
        completed = context.calls >= context.budget.max_llm_calls
        metadata = {
            "implementation_version": SEARCH_VERSION,
            "upstream_commit": UPSTREAM_COMMIT,
            "configured_budget_completed": completed,
            "completed_generations": context.generations,
            "termination_reason": termination,
            "candidate_count": len(runtime.candidates),
            "sample_count": search._tot_sample_nums,
            "phase": search._state["phase"],
            "training_instance_count": len(task.training_problems),
            "population": search._population.state_dict(),
        }
        if not valid:
            metadata.update(best=None)
            return WorkflowResult(
                workflow=self.name, status="invalid", metadata=metadata
            )
        # Stable first-best selection matches the upstream profiler's strict improvement.
        best = max(valid, key=lambda item: item["mean_reward"])
        validation = None
        if task.validation_problems:
            try:
                validation = runtime.evaluate_source(
                    best["source"],
                    task.validation_problems,
                    split="validation",
                )
            except BudgetExceeded as exc:
                validation = {"status": "budget_exhausted", "error": str(exc)}
        artifact = runtime.save_artifact(
            best, status="best", validation=validation
        )
        status = "complete" if completed else "budget_exhausted"
        metadata.update(
            best={
                key: best[key]
                for key in (
                    "artifact_id",
                    "source_sha256",
                    "mean_reward",
                    "legality_rate",
                    "generation",
                    "per_instance",
                )
            },
            validation=validation,
        )
        runtime.checkpoint(search)
        return WorkflowResult(
            workflow=self.name,
            artifacts=(artifact,),
            metadata=metadata,
            status=status,
        )


class _ProjectRuntime:
    """Provide I/O and fitness; the engine owns all evolutionary state."""

    template_program = TEMPLATE

    def __init__(self, workflow, task, context, candidates):
        self.workflow = workflow
        self.task = task
        self.context = context
        self.candidates = list(candidates)
        self.task_description = task.description
        self.rng = np.random.RandomState(context.seed)

    def check_budget(self, *, needs_request=True):
        """Stop before the next phase without changing its pending search state."""
        context = self.context
        context._check_time()
        if needs_request and context.calls >= context.budget.max_llm_calls:
            raise BudgetExceeded("Maximum LLM call budget reached")

    def request(self, prompt, stage, *, code):
        """Record upstream prompts and trim code with the common base API."""
        response = self.context.request(
            stage="reevo_" + stage,
            prompt=prompt,
            system_prompt=(
                self.workflow.system_prompt
                + "\nImplement only the requested function version. "
                "Keep additional imports and helper functions inside it. "
                "Do not call earlier function versions. "
                "Write generated code, comments, and docstrings in English."
                if code
                else "Follow the reflection instructions in the user message."
            ),
        )
        return (
            SampleTrimmer.auto_trim(response)
            if code and response.strip()
            else response
        )

    def invalid_response(self, stage):
        """Record conversion failure without inventing an upstream evaluation."""
        self.context._record_event(
            {
                "type": "reevo_parse_failure",
                "stage": stage,
                "call": self.context.calls,
            }
        )

    def population_completed(self, generation):
        # Commit completed work even when evaluation consumed the last time slice.
        self.context.generations += 1
        self.context._record_event(
            {
                "type": "generation",
                "label": "reevo_population",
                "generation": generation,
                "at": time.time(),
            }
        )

    def evaluate_source(self, source, problems, *, split="train"):
        """Delegate raw-profit evaluation and its existing budget accounting."""
        context = self.context
        result = algorithm_evaluation.evaluate_reevo(
            source, problems, self.workflow.name, seed=context.seed,
            time_limit_s=context.budget.online_time_limit_s,
            remaining_time=lambda: context.budget.max_design_time_s - context.elapsed_s,
            check_time=context._check_time, split=split)
        context.record_evaluation({
            "workflow": self.workflow.name, "split": split, "call": context.calls,
            "candidate_sha256": _digest(source), **result,
        }, reserved=True)
        return result

    def evaluate(self, program, stage, parents):
        """Expose feasible mean training profit as fitness; failures are None."""
        started = time.perf_counter()
        source = str(program)
        metrics = self.evaluate_source(source, self.task.training_problems)
        by_hash = {item["source_sha256"]: item for item in self.candidates}
        parent_ids = []
        for parent in parents:
            parent_program = TextFunctionProgramConverter.function_to_program(
                parent, self.template_program
            )
            item = by_hash.get(_digest(str(parent_program)))
            if item is not None and item["source_sha256"] != _digest(source):
                parent_ids.append(item["artifact_id"])
        candidate = {
            "source": source,
            "source_sha256": _digest(source),
            "generation": self.context.generations + 1,
            "operator": stage,
            "parent_ids": parent_ids,
            "llm_call": self.context.calls,
            **metrics,
        }
        artifact = self.save_artifact(
            candidate, status="evaluated" if metrics["valid"] else "invalid"
        )
        candidate["artifact_id"] = artifact.artifact_id
        self.candidates.append(candidate)
        score = metrics["mean_reward"] if metrics["valid"] else None
        return score, time.perf_counter() - started

    def save_artifact(self, candidate, *, status, validation=None):
        """Persist a replayable full program with search provenance."""
        metadata = {
            key: value
            for key, value in candidate.items()
            if key not in {"source", "parent_ids", "artifact_id"}
        }
        metadata.update(
            {
                "workflow": "reevo",
                "implementation_version": "research_v2",
                "search_version": SEARCH_VERSION,
                "upstream_commit": UPSTREAM_COMMIT,
                "selected_as_best": status == "best",
                "validation": validation,
                "runtime": {
                    "entrypoint": "solve",
                    "implementation_version": "research_v2",
                    "search_engine": "ReEvo",
                    "score": "mean_raw_profit",
                    "online_time_limit_s": self.context.budget.online_time_limit_s,
                    "allowed_imports": list(ALLOWED_IMPORTS),
                },
            }
        )
        return self.context.save_artifact(
            "complete_algorithm",
            candidate["source"],
            metadata=metadata,
            parent_ids=candidate["parent_ids"],
            entrypoint="solve",
            status=status,
            input_schema={"type": "planning_problem"},
            output_schema={"type": "schedule"},
        )

    def checkpoint(self, search):
        self.context.checkpoint(
            self.workflow.state_key,
            {
                "implementation_version": SEARCH_VERSION,
                "candidates": self.candidates,
                "engine": search.state_dict(),
            },
        )
