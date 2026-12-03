"""HillClimb program parsing and training-instance evaluation."""

from __future__ import annotations


from eos.base.code import extract_algorithm_source
from eos.evaluation import evaluator
from eos.evaluation.execution import compile_complete_program, execute_complete_program


def compile_program(self, source):
    return compile_complete_program(source)


def extract_source(self, response):
    return extract_algorithm_source(response)

def evaluate_instance(self, problem, program, seed, context):
    return execute_complete_program(problem, program, seed,
                                    context.budget.online_time_limit_s, method=self.name)

def evaluate_one(self, problem, program, index, context, split):
    """Delegate instance evaluation while retaining execution settings."""
    context._check_time()
    return evaluator.evaluate_instance(
        problem, program, seed=context.seed + index, index=index, split=split,
        execute=lambda problem, program, seed: self._evaluate_instance(
            problem, program, seed, context),
    )

def evaluate(self, task, source, context, problems=None, split="train"):
    """Evaluate the selected split without changing search decisions."""
    return evaluator.evaluate_program(
        source, list(problems if problems is not None else task.training_problems),
        compile_program=self._compile_program,
        evaluate_one=lambda problem, program, index: self._evaluate_one(
            problem, program, index, context, split),
        workflow=self.name, split=split,
        record_event=getattr(context, "_record_event", None),
    )
