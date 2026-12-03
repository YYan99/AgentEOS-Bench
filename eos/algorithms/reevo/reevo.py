"""ReEvo search from LLM4AD commit ffb6acf64497be93932c98d25369352efd3865cf.

The project runtime only supplies I/O, evaluation, budgets, and persistence.
Selection, reflection timing, crossover, and mutation live in this module.
See eos/LLM4AD_LICENSE.txt for the upstream license and attribution.
"""

from __future__ import annotations

import concurrent.futures
import copy
import time
from dataclasses import asdict
from threading import Thread

from eos.adapters.llm4ad.code import Function, TextFunctionProgramConverter
from eos.adapters.llm4ad.llm import SampleTrimmer
from eos.evaluation.execution import SecureEvaluator

from .population import Population
from .prompt import ReEvoPrompt


def _initial_state():
    return {
        "phase": "short_reflection",
        "parents": [],
        "parents_same": False,
        "short_reflections": [],
        "long_reflections": [],
        "crossover_attempts": 0,
        "mutation_index": 0,
    }


class ReEvo:
    """Run the pinned upstream reflective evolutionary search.

    Args:
        llm: Native LLM4AD-compatible model interface.
        evaluation: Native evaluation interface with a function template.
        profiler: Optional native sample and population recorder.
        max_sample_nums: Evaluated-function limit in native mode.
        pop_size: Population size and offspring survival batch size.
        mutation_rate: Number of elite mutations divided by population size.
        num_samplers: Native sampling threads; project runtime uses one.
        num_evaluators: Native evaluation workers; project runtime uses one.
        runtime: Project I/O adapter, independent of search decisions.
        resume_mode: Skip initialization for a restored native population.
        debug_mode: Forward debugging to native model and evaluation.
        multi_thread_or_process_eval: Native evaluation pool type.
        **kwargs: Additional native evaluator settings.
    """

    def __init__(
        self,
        llm=None,
        evaluation=None,
        profiler=None,
        max_sample_nums=100,
        pop_size=20,
        mutation_rate=0.5,
        num_samplers=1,
        num_evaluators=1,
        *,
        runtime=None,
        resume_mode=False,
        debug_mode=False,
        multi_thread_or_process_eval="thread",
        **kwargs,
    ):
        if pop_size < 1 or not 0 <= mutation_rate <= 1:
            raise ValueError("Invalid ReEvo population size or mutation rate")
        if runtime is not None and (num_samplers != 1 or num_evaluators != 1):
            raise ValueError(
                "Project ReEvo uses one sampler and one evaluator"
            )
        self._runtime = runtime
        specification = runtime if runtime is not None else evaluation
        self._template_program_str = specification.template_program
        self._task_description_str = specification.task_description
        self._template_program = TextFunctionProgramConverter.text_to_program(
            self._template_program_str
        )
        self._function_to_evolve = (
            TextFunctionProgramConverter.program_to_function(
                self._template_program
            )
        )
        self._max_sample_nums = max_sample_nums
        self._pop_size = pop_size
        self._mutation_rate = mutation_rate
        self._num_samplers = num_samplers
        self._resume_mode = resume_mode
        self._population = Population(
            pop_size, rng=runtime.rng if runtime is not None else None
        )
        self._tot_sample_nums = 0
        self._state = _initial_state()
        self._pending_sample = None
        self._profiler = profiler
        self._evaluation_executor = None
        if runtime is None:
            llm.debug_mode = debug_mode
            self._sampler = SampleTrimmer(llm)
            self._evaluator = SecureEvaluator(
                evaluation, debug_mode=debug_mode, **kwargs
            )
            executor = (
                concurrent.futures.ThreadPoolExecutor
                if multi_thread_or_process_eval == "thread"
                else concurrent.futures.ProcessPoolExecutor
            )
            self._evaluation_executor = executor(max_workers=num_evaluators)
            if profiler is not None:
                profiler.record_parameters(llm, evaluation, self)

    def _can_continue(self, *, initializing=False):
        if self._runtime is not None:
            self._runtime.check_budget(
                needs_request=self._pending_sample is None
            )
        # The pinned upstream initialization is not capped by max_sample_nums.
        return (
            initializing
            or self._max_sample_nums is None
            or self._tot_sample_nums < self._max_sample_nums
        )

    def _checkpoint(self):
        if self._runtime is not None:
            self._runtime.checkpoint(self)

    def _reflect(self, prompt, stage):
        if self._runtime is not None:
            return self._runtime.request(prompt, stage, code=False)
        return self._sampler.llm.draw_sample(prompt)

    def _sample_evaluate_register(self, prompt, stage, parents):
        """Sample once, evaluate converted programs, and register upstream fitness."""
        start = time.perf_counter()
        if self._runtime is not None:
            if self._pending_sample is None:
                sample = self._runtime.request(prompt, stage, code=True)
                self._pending_sample = {
                    "sample": sample,
                    "sample_time": time.perf_counter() - start,
                }
                self._checkpoint()
            sample = self._pending_sample["sample"]
        else:
            sample = self._sampler.draw_sample(prompt)
        function = SampleTrimmer.sample_to_function(
            sample, self._template_program
        )
        if function is None:
            if self._runtime is not None:
                self._runtime.invalid_response(stage)
                self._pending_sample = None
            return
        program = TextFunctionProgramConverter.function_to_program(
            function, self._template_program
        )
        if program is None:
            if self._runtime is not None:
                self._runtime.invalid_response(stage)
                self._pending_sample = None
            return
        function.sample_time = (
            self._pending_sample["sample_time"]
            if self._runtime is not None
            else time.perf_counter() - start
        )
        if self._runtime is not None:
            score, elapsed = self._runtime.evaluate(program, stage, parents)
        else:
            score, elapsed = self._evaluation_executor.submit(
                self._evaluator.evaluate_program_record_time, program
            ).result()
        function.score = score
        function.evaluate_time = elapsed
        if self._profiler is not None:
            self._profiler.register_function(function, program=str(program))
            if hasattr(self._profiler, "register_population"):
                self._profiler.register_population(self._population)
        self._tot_sample_nums += 1
        generation = self._population.generation
        self._population.register_function(function)
        if (
            self._runtime is not None
            and self._population.generation != generation
        ):
            self._runtime.population_completed(self._population.generation)
        self._pending_sample = None

    def _iteratively_init_population(self):
        """Fill the initial population, accepting only valid evaluated functions."""
        while self._population.generation == 0 and self._can_continue(
            initializing=True
        ):
            prompt = ReEvoPrompt.get_pop_init_prompt(
                self._task_description_str, self._function_to_evolve
            )
            self._sample_evaluate_register(prompt, "init", [])
            self._checkpoint()

    def _evolution_step(self, state):
        """Advance one upstream phase, retaining pending parents for exact resume."""
        phase = state["phase"]
        if phase == "short_reflection":
            if not state["parents"]:
                selected = [self._population.selection() for _ in range(2)]
                state["parents_same"] = selected[0] is selected[1]
                state["parents"] = [asdict(parent) for parent in selected]
                self._checkpoint()
            parents = self._restore_parents(state)
            prompt = ReEvoPrompt.get_short_term_reflection_prompt(
                self._task_description_str, parents
            )
            reflection = self._reflect(prompt, "short_reflection")
            state["short_reflections"].append(reflection)
            state["phase"] = "crossover"
        elif phase == "crossover":
            parents = self._restore_parents(state)
            prompt = ReEvoPrompt.get_crossover_prompt(
                self._task_description_str,
                state["short_reflections"][-1],
                parents,
            )
            self._sample_evaluate_register(prompt, "crossover", parents)
            # Upstream counts crossover attempts even if conversion fails.
            state["crossover_attempts"] += 1
            state["parents"] = []
            state["parents_same"] = False
            state["phase"] = (
                "long_reflection"
                if state["crossover_attempts"] % self._pop_size == 0
                else "short_reflection"
            )
        elif phase == "long_reflection":
            prompt = ReEvoPrompt.get_long_term_reflection_prompt(
                self._task_description_str,
                state["long_reflections"][-1]
                if state["long_reflections"]
                else "",
                state["short_reflections"][-5:],
            )
            state["long_reflections"].append(
                self._reflect(prompt, "long_reflection")
            )
            state["mutation_index"] = 0
            state["phase"] = (
                "mutation"
                if int(self._mutation_rate * self._pop_size)
                else "short_reflection"
            )
        elif phase == "mutation":
            elite = self._population.elite_function
            prompt = ReEvoPrompt.get_elist_mutation_prompt(
                self._task_description_str,
                state["long_reflections"][-1],
                elite,
            )
            self._sample_evaluate_register(prompt, "mutation", [elite])
            state["mutation_index"] += 1
            if state["mutation_index"] >= int(
                self._mutation_rate * self._pop_size
            ):
                state["phase"] = "short_reflection"
        else:
            raise ValueError("Unknown ReEvo search phase: " + phase)

    @staticmethod
    def _restore_parents(state):
        """Preserve repeated-parent aliasing used by upstream prompt deepcopy."""
        parents = [Function(**item) for item in state["parents"]]
        if state["parents_same"]:
            parents[1] = parents[0]
        return parents

    def _iteratively_ga_evolve(self):
        state = self._state if self._num_samplers == 1 else _initial_state()
        while True:
            # Native upstream checks its sample cap after an entire mutation batch.
            native_mutation = (
                self._runtime is None and state["phase"] == "mutation"
            )
            if not self._can_continue(initializing=native_mutation):
                break
            self._evolution_step(state)
            self._checkpoint()

    def _multi_threaded_sampling(self, function):
        if self._num_samplers == 1:
            function()
            return
        threads = [Thread(target=function) for _ in range(self._num_samplers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    def run(self):
        """Initialize, evolve, and release native evaluation resources."""
        try:
            if not self._resume_mode:
                self._multi_threaded_sampling(
                    self._iteratively_init_population
                )
            self._multi_threaded_sampling(self._iteratively_ga_evolve)
        finally:
            if self._evaluation_executor is not None:
                self._evaluation_executor.shutdown(cancel_futures=True)
            if self._profiler is not None:
                self._profiler.finish()
            if self._runtime is None:
                self._sampler.llm.close()

    def state_dict(self):
        """Capture population, pending phase, counters, reflections, and RNG."""
        state = {
            "population": self._population.state_dict(),
            "sample_count": self._tot_sample_nums,
            "search": copy.deepcopy(self._state),
            "pending_sample": copy.deepcopy(self._pending_sample),
        }
        if self._runtime is not None:
            rng = self._runtime.rng.get_state()
            state["rng"] = [rng[0], rng[1].tolist(), *rng[2:]]
        return state

    def load_state_dict(self, state):
        """Restore the next operation, including an already reflected parent pair."""
        self._population.load_state_dict(state["population"])
        self._tot_sample_nums = state["sample_count"]
        self._state = copy.deepcopy(state["search"])
        self._pending_sample = copy.deepcopy(state["pending_sample"])
        if self._runtime is not None:
            self._runtime.rng.set_state(tuple(state["rng"]))
