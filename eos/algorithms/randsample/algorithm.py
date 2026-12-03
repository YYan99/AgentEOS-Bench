"""Sample complete schedules independently and freeze the training-best program."""

from eos.base.context import SearchAlgorithm

import hashlib
from pathlib import Path

from eos.evaluation import evaluator
from eos.base.prompts import NORMALIZED_PROFIT_RULES
from eos.environment.planning.task_spec import COMPLETE_PROGRAM_RULES
from eos.base.code import extract_algorithm_source
from eos.evaluation.execution import (
    ALLOWED_IMPORTS, compile_complete_program, execute_complete_program,
)
from .prompt import sample_prompt

from . import parallel_evaluation


class RandSampleAlgorithm(SearchAlgorithm):
    """Adapt independent random samples to the complete-program interface."""
    system_prompt = COMPLETE_PROGRAM_RULES + NORMALIZED_PROFIT_RULES

    name = "randsample"
    state_key = "randsample_state"
    artifact_kind = "complete_algorithm"
    program_entrypoint = "solve"
    repair_invalid_candidates = False

    def __init__(self, num_samplers=16, num_instance_workers=8,
                 max_inflight_candidates=16, request_timeout_s=120):
        self.evaluation_source_sha256 = evaluator.source_fingerprints()
        self.num_samplers = int(num_samplers)
        self.num_instance_workers = int(num_instance_workers)
        self.max_inflight_candidates = int(max_inflight_candidates)
        self.request_timeout_s = float(request_timeout_s)
        if min(self.num_samplers, self.num_instance_workers, self.max_inflight_candidates, self.request_timeout_s) <= 0:
            raise ValueError("Worker counts, in-flight limit, and request timeout must be positive")
        self.parallel_enabled = True
        self.scheduler_sha256 = hashlib.sha256(Path(__file__).with_name("parallel.py").read_bytes()).hexdigest()
        self.evaluator_sha256 = hashlib.sha256(Path(parallel_evaluation.__file__).read_bytes()).hexdigest()
        self.local_source_sha256 = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(__file__).parent.glob("*.py"))
        }

    _evaluate_one = parallel_evaluation.evaluate_one


    def _prompt(self, task, generation, parents):
        return sample_prompt(task)

    def _rank_candidates(self, candidates):
        # Stable ranking keeps the first feasible sample on ties.
        return sorted(candidates, key=lambda item: (
            bool(item.error) or item.legality_rate < 1.0, -item.mean_reward,
        ))

    def _runtime_metadata(self, context=None):
        return dict(entrypoint="solve", implementation_version="research_v2",
                    online_time_limit_s=context.budget.online_time_limit_s if context else None,
                    allowed_imports=list(ALLOWED_IMPORTS),
                    search_policy="independent_fixed_prompt",
                    selection="training_best_first_on_ties",
                    repair_invalid_candidates=False)

    def _search(self, task, context):
        from .parallel import design
        result = design(self, task, context)
        result.metadata.update(
            sampling_policy="independent_fixed_prompt",
            selection="training_best_first_on_ties",
            sample_attempts=context.calls,
            generation_unit="independent_sample",
            validation_selection=False,
        )
        return result

    def _extract_source(self, response):
        return extract_algorithm_source(response)

    def _compile_program(self, source):
        return compile_complete_program(source)

    def _evaluate_instance(self, problem, program, seed, context):
        return execute_complete_program(problem, program, seed,
                                        context.budget.online_time_limit_s, method=self.name)

    @staticmethod
    def _artifact_schema():
        return {"type": "planning_problem"}, {"type": "schedule"}
