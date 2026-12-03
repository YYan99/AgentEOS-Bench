"""Adapt asynchronous HillClimb to complete scheduling programs."""

from __future__ import annotations

from eos.base.context import SearchAlgorithm

import hashlib
from pathlib import Path

from eos.evaluation import evaluator
from eos.base.prompts import NORMALIZED_PROFIT_RULES
from eos.environment.planning.task_spec import COMPLETE_PROGRAM_RULES
from eos.evaluation.execution import ALLOWED_IMPORTS
from . import evaluation
from .prompt import improvement_prompt


class HillClimbAlgorithm(SearchAlgorithm):
    """Share one incumbent across concurrent sampling and evaluation lanes."""
    system_prompt = COMPLETE_PROGRAM_RULES + NORMALIZED_PROFIT_RULES

    name = 'hillclimb'
    state_key = 'hillclimb_complete_state'

    def __init__(self, num_samplers=4, num_evaluators=4, request_timeout_s=120):
        self.evaluation_source_sha256 = evaluator.source_fingerprints()
        self.num_samplers = int(num_samplers)
        self.num_evaluators = int(num_evaluators)
        self.request_timeout_s = float(request_timeout_s)
        if min(self.num_samplers, self.num_evaluators, self.request_timeout_s) <= 0:
            raise ValueError("Worker counts and request timeout must be positive")
        self.parallel_enabled = True
        self.scheduler_sha256 = hashlib.sha256(
            Path(__file__).with_name("parallel.py").read_bytes()
        ).hexdigest()
        self.local_source_sha256 = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(__file__).parent.glob("*.py"))
        }

    def _runtime_metadata(self, context=None):
        return dict(entrypoint="solve", implementation_version="research_v2",
                    online_time_limit_s=context.budget.online_time_limit_s if context else None,
                    allowed_imports=list(ALLOWED_IMPORTS),
                    search_policy="asynchronous_shared_incumbent",
                    num_samplers=self.num_samplers,
                    num_evaluators=self.num_evaluators,
                    evaluation_unit="candidate_program")


    def _prompt(self, task, best):
        return improvement_prompt(task, best)

    def _score(self, task, source, context, *, split='train', generation=0):
        """Evaluate one candidate without changing the shared run context."""
        context._check_time()
        problems = task.validation_problems if split == 'validation' else task.training_problems
        reward, rate, rows, error = self._evaluate(task, source, context, problems, split)
        if rate < 1.0 and not error:
            error = '; '.join(row['error'] for row in rows if not row['valid']) or 'Not all instances passed validation'
        metrics = {'mean_reward': reward, 'legality_rate': rate,
                   'per_instance': rows, 'error': error}
        return metrics

    def _artifact(self, source, metrics, context, generation, status, parent_ids=(), **extra):
        inputs, outputs = self._artifact_schema()
        return context.save_artifact('complete_algorithm', source, entrypoint='solve', status=status,
            parent_ids=parent_ids, input_schema=inputs, output_schema=outputs,
            metadata={'workflow': self.name, 'implementation_version': 'research_v2',
                      'runtime': self._runtime_metadata(context), 'generation': generation,
                      **metrics, **extra})

    def _search(self, task, context):
        from .parallel import design

        return design(self, task, context)

    _compile_program = evaluation.compile_program
    _extract_source = evaluation.extract_source
    _evaluate_instance = evaluation.evaluate_instance
    _evaluate_one = evaluation.evaluate_one
    _evaluate = evaluation.evaluate

    @staticmethod
    def _artifact_schema():
        return {"type": "planning_problem"}, {"type": "schedule"}
