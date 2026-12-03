# Module Name: FunSearch
# Last Revision: 2025/2/16
# This file is part of the LLM4AD project (https://github.com/Optima-CityU/llm4ad).
#
# Reference:
#   - Bernardino Romera-Paredes, Mohammadamin Barekatain, Alexander Novikov, Matej Balog, M. Pawan Kumar, Emilien Dupont, Francisco JR Ruiz et al.
#       "Mathematical discoveries from program search with large language models."
#       Nature 625, no. 7995 (2024): 468-475.
#
# ------------------------------- Copyright --------------------------------
# Copyright (c) 2025 Optima Group.
#
# Permission is granted to use the LLM4AD platform for research purposes.
# All publications, software, or other works that utilize this platform
# or any part of its codebase must acknowledge the use of "LLM4AD" and
# cite the following reference:
#
# Fei Liu, Rui Zhang, Zhuoliang Xie, Rui Sun, Kai Li, Xi Lin, Zhenkun Wang,
# Zhichao Lu, and Qingfu Zhang, "LLM4AD: A Platform for Algorithm Design
# with Large Language Model," arXiv preprint arXiv:2412.17287 (2024).
#
# For inquiries regarding commercial use or licensing, please contact
# http://www.llm4ad.com/contact.html
# --------------------------------------------------------------------------

from __future__ import annotations

import concurrent.futures
from contextlib import nullcontext
import io
import tokenize
from eos.base.context import BudgetExceeded
import time
from threading import Thread
import traceback
from typing import Optional, Literal

from . import programs_database
from .programs_database import ProgramsDatabaseConfig
from eos.adapters.llm4ad.code import Function, Program, TextFunctionProgramConverter
from eos.evaluation.execution import Evaluation, SecureEvaluator
from eos.adapters.llm4ad.llm import LLM, SampleTrimmer
from .profiler import FunSearchProfiler
from eos.adapters.llm4ad.profiler import ProfilerBase


class FunSearch:
    def __init__(self,
                 llm: LLM = None,
                 evaluation: Evaluation = None,
                 profiler: ProfilerBase = None,
                 num_samplers: int = 4,
                 num_evaluators: int = 4,
                 samples_per_prompt: int = 4,
                 max_sample_nums: Optional[int] = 20,
                 *,
                 runtime=None,
                 db_config: ProgramsDatabaseConfig = None,
                 resume_mode: bool = False,
                 debug_mode: bool = False,
                 multi_thread_or_process_eval: Literal['thread', 'process'] = 'thread',
                 **kwargs):
        """运行 LLM4AD 函数搜索。

        llm、evaluation、profiler 分别提供模型、评价和本地记录接口。
        num_samplers、num_evaluators 控制采样和评价并发；samples_per_prompt 指定每个提示的采样批量。
        max_sample_nums 限制已转换为程序的候选数量，并行批次可能超过该数值。
        resume_mode 跳过模板初始化；debug_mode 输出调试信息。
        multi_thread_or_process_eval 选择线程或进程评价；kwargs 传给公共执行器。"""
        # arguments and keywords
        self._runtime = runtime
        self._template_program_str = (runtime.template_program if runtime else evaluation.template_program)
        self._max_sample_nums = max_sample_nums
        self._num_samplers = num_samplers
        self._num_evaluators = num_evaluators
        self._samples_per_prompt = samples_per_prompt
        self._debug_mode = debug_mode
        self._resume_mode = resume_mode

        # function to be evolved
        self._function_to_evolve: Function = TextFunctionProgramConverter.text_to_function(self._template_program_str)
        self._function_to_evolve_name: str = self._function_to_evolve.name
        self._template_program: Program = TextFunctionProgramConverter.text_to_program(self._template_program_str)

        # population, sampler, and evaluator
        self.db_config = db_config or ProgramsDatabaseConfig()
        self._database = programs_database.ProgramsDatabase(
            self.db_config,
            self._template_program,
            self._function_to_evolve_name,
            rng=runtime.rng if runtime else None,
        )
        self._sampler = runtime if runtime else SampleTrimmer(llm)
        if llm is not None:
            llm.debug_mode = debug_mode
        self._evaluator = runtime if runtime else SecureEvaluator(evaluation, debug_mode=debug_mode, **kwargs)
        self._profiler = profiler

        # statistics
        self._tot_sample_nums = 0

        # multi-thread executor for evaluation
        assert multi_thread_or_process_eval in ['thread', 'process']
        if runtime is not None:
            self._evaluation_executor = None
        elif multi_thread_or_process_eval == 'thread':
            self._evaluation_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=self._num_evaluators
            )
        else:
            self._evaluation_executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=self._num_evaluators
            )

        # threads for sampling
        self._sampler_threads = [
            Thread(target=self._sample_evaluate_register) for _ in range(self._num_samplers)
        ]

        # pass parameters to profiler
        if profiler is not None:
            self._profiler.record_parameters(llm, evaluation, self)  # ZL: necessary

    def _can_sample(self):
        if self._runtime:
            return self._runtime.can_sample()
        return self._max_sample_nums is None or self._tot_sample_nums < self._max_sample_nums

    def _checkpoint(self):
        if self._runtime:
            self._runtime.checkpoint(self)

    def _transaction(self):
        return self._runtime.transaction() if self._runtime else nullcontext()

    def _sample_evaluate_register(self):
        # Both entry points use this sampling/evaluation/registration loop.
        while self._can_sample():
            try:
                with self._transaction():
                    prompt = self._database.get_prompt()
                    if self._runtime:
                        self._runtime.begin_sample(prompt)
                    started = time.time()
                    responses = self._sampler.draw_samples([prompt.code] * self._samples_per_prompt)
                    sample_time = (time.time() - started) / max(1, len(responses))
                    programs = []
                    response_indices = []
                    for response_index, response in enumerate(responses):
                        if self._runtime:
                            self._runtime.select_response(response_index)
                        try:
                            # Restore recursive calls to the generated version too.
                            version_name = f'{self._function_to_evolve_name}_v{prompt.version_generated - 1}'
                            tokens = tokenize.generate_tokens(io.StringIO(response).readline)
                            body = tokenize.untokenize(
                                token._replace(string=self._function_to_evolve_name)
                                if token.type == tokenize.NAME and token.string == version_name else token
                                for token in tokens)
                            program = SampleTrimmer.sample_to_program(body, self._template_program)
                        except (ValueError, SyntaxError, tokenize.TokenError, IndentationError):
                            program = None
                        if program is not None:
                            programs.append(program)
                            response_indices.append(response_index)
                        elif self._runtime:
                            self._runtime.invalid_response(response)
                    if self._evaluation_executor is None:
                        scores_times = []
                        for index, program in zip(response_indices, programs):
                            self._runtime.select_response(index)
                            scores_times.append(self._evaluator.evaluate_program_record_time(program))
                    else:
                        futures = [self._evaluation_executor.submit(
                            self._evaluator.evaluate_program_record_time, p) for p in programs]
                        scores_times = [f.result() for f in futures]
                    for program, (score, eval_time) in zip(programs, scores_times):
                        self._tot_sample_nums += 1
                        function = TextFunctionProgramConverter.program_to_function(program)
                        if function is None:
                            continue
                        if score is not None:
                            self._database.register_function(function, prompt.island_id, score)
                        if self._profiler is not None:
                            function.score = score
                            function.sample_time = sample_time
                            function.evaluate_time = eval_time
                            self._profiler.register_function(function, program=str(program))
                            if isinstance(self._profiler, FunSearchProfiler):
                                self._profiler.register_program_db(self._database)
                    self._checkpoint()
                    if self._runtime and self._runtime.pending_error is not None:
                        raise self._runtime.pending_error
            except BudgetExceeded:
                self._checkpoint()
                break
            except KeyboardInterrupt:
                raise
            except Exception:
                if self._runtime:
                    self._checkpoint()
                    raise
                if self._debug_mode:
                    raise
                continue

    def run(self):
        try:
            if not self._resume_mode:
                with self._transaction():
                    score, eval_time = self._evaluator.evaluate_program_record_time(self._template_program)
                    if score is None:
                        raise RuntimeError('The template must have a valid finite score.')
                    self._database.register_function(self._function_to_evolve, None, score)
                    if self._profiler:
                        self._function_to_evolve.score = score
                        self._function_to_evolve.evaluate_time = eval_time
                        self._profiler.register_function(self._function_to_evolve, program=str(self._template_program))
                    self._checkpoint()
            if self._runtime:
                self._sample_evaluate_register()
            else:
                for thread in self._sampler_threads:
                    thread.start()
                for thread in self._sampler_threads:
                    thread.join()
        finally:
            if self._evaluation_executor is not None:
                self._evaluation_executor.shutdown(wait=True, cancel_futures=True)
            if self._profiler is not None:
                self._profiler.finish()
            if self._runtime is None:
                self._sampler.llm.close()
