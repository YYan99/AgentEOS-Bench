"""候选程序的检查、限时执行与函数模板评价。"""

from __future__ import annotations

import ast
import builtins
from contextlib import redirect_stdout
import json
import math
import multiprocessing
import os
import subprocess
import sys
import time
import traceback
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, List, Literal, Optional, Sequence

from eos.base.code import ALLOWED_IMPORTS
from eos.base.models import Instance, Schedule, ValidationResult, instance_from_dict
from .validation import retain_validation
from .instance_transport import serialized_instance
from eos.adapters.llm4ad.code import ModifyCode, Program, TextFunctionProgramConverter


@dataclass(frozen=True)
class SandboxReport:
    valid: bool
    errors: Sequence[str] = field(default_factory=tuple)
    imports: Sequence[str] = field(default_factory=tuple)


@dataclass(frozen=True)
class AlgorithmRunResult:
    """The execution result of an algorithm candidate in an independent Python process."""

    valid: bool
    schedule: Optional[Schedule] = None
    errors: Sequence[str] = field(default_factory=tuple)
    runtime_s: float = 0.0
    timed_out: bool = False
    validation: Optional[ValidationResult] = None




def _normalize_schedule_fields(selected_ids, start_times):
    """在跨进程序列化前校验字段，防止整数截断和时间键合并。"""
    from eos.environment.planning.rules import parse_candidate_id, parse_start_time

    if not isinstance(selected_ids, (list, tuple)) or not isinstance(start_times, Mapping):
        raise ValueError("排程必须提供候选编号列表和开始时间映射")
    ids = [parse_candidate_id(value) for value in selected_ids]
    starts = {}
    for key, value in start_times.items():
        candidate_id = parse_candidate_id(key)
        if candidate_id in starts:
            raise ValueError("开始时间映射包含重复候选编号：%d" % candidate_id)
        starts[candidate_id] = parse_start_time(value)
    return ids, starts

def run_python_worker(arguments, *, timeout_s=None, cwd=None, isolated=True, text=True,
                      encoding=None, input_data=None):
    """统一启动限时 Python 子进程；文本通道使用 UTF-8，字节模式保持原样。"""
    command = [sys.executable]
    if isolated:
        command.append("-I")
    if text:
        # 隔离解释器忽略环境变量，必须显式统一子进程编码和父进程解码。
        command.extend(("-X", "utf8"))
    command.extend(str(argument) for argument in arguments)
    options = {
        "cwd": cwd,
        "capture_output": True,
        "timeout": timeout_s,
        "close_fds": True,
        "text": text,
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
    }
    if text:
        options["encoding"] = encoding or "utf-8"
    if input_data is not None:
        options["input"] = input_data
    return subprocess.run(command, **options)


def validate_source(source: str, allowed_imports: Sequence[str] = ()) -> SandboxReport:
    """检查候选代码语法及导入白名单，不限制内置函数或属性访问。"""
    errors: List[str] = []
    imports: List[str] = []
    try:
        tree = ast.parse(source, mode="exec")
    except (SyntaxError, RecursionError) as exc:
        return SandboxReport(False, ("Syntax error: %s" % exc,))

    allowed = set(allowed_imports)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.level:
                errors.append("不允许相对导入")
            names = ([node.module.split(".")[0]] if isinstance(node, ast.ImportFrom) and node.module
                     else [item.name.split(".")[0] for item in node.names])
            imports.extend(names)
            for name in names:
                if name not in allowed:
                    errors.append("Importing module is prohibited: %s" % name)
    return SandboxReport(not errors, tuple(dict.fromkeys(errors)), tuple(imports))


def validate_algorithm_source(
    source: str, allowed_imports: Sequence[str] = ALLOWED_IMPORTS
) -> SandboxReport:
    """检查完整调度算法的入口签名与导入白名单。"""
    report = validate_source(source, allowed_imports=allowed_imports)
    errors = list(report.errors)
    try:
        tree = ast.parse(source, mode="exec")
    except (SyntaxError, RecursionError) as exc:
        return SandboxReport(False, ("Source code cannot be parsed: %s" % exc,))

    entrypoints = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "solve"
    ]
    if len(entrypoints) != 1:
        errors.append("Must define exactly one solve(problem, seed=0) function")
    else:
        args = entrypoints[0].args
        positional = list(getattr(args, "posonlyargs", [])) + list(args.args)
        if len(positional) != 2 or [item.arg for item in positional] != ["problem", "seed"]:
            errors.append("solve function parameters must be solve(problem, seed=0)")
        if args.vararg or args.kwarg or args.kwonlyargs:
            errors.append("solve does not allow variable arguments or keyword-only arguments")
    return SandboxReport(not errors, tuple(dict.fromkeys(errors)), report.imports)


@lru_cache(maxsize=128)
def _checked_algorithm_source(source, allowed_imports, validator):
    """Reuse immutable host checks for the exact source and import policy."""
    return validator(source, allowed_imports=allowed_imports)


def run_algorithm_source(
    source: str,
    instance: Instance,
    seed: int = 0,
    timeout_s: float = 10.0,
    allowed_imports: Sequence[str] = ALLOWED_IMPORTS,
) -> AlgorithmRunResult:
    """Run candidate algorithm in an independent subprocess and return the schedule to the platform for validation.

    This is lightweight isolation for a personal research platform: static checks, independent interpreter, and wall-clock timeout.
    It is not an OS-level security sandbox and does not provide memory limits or network isolation.
    """
    report = _checked_algorithm_source(source, tuple(allowed_imports), validate_algorithm_source)
    if not report.valid:
        return AlgorithmRunResult(False, errors=report.errors)

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    worker = ("import sys; sys.path.insert(0, sys.argv[1]); "
              "from eos.evaluation.execution import _worker_main; _worker_main()")
    timeout = max(0.01, float(timeout_s)) if timeout_s is not None and math.isfinite(float(timeout_s)) else None
    started = time.perf_counter()
    try:
        request = ('{"source":' + json.dumps(source, ensure_ascii=False)
                   + ',"instance":' + serialized_instance(instance) + '}')
        try:
            remaining = None if timeout is None else max(0.001, started + timeout - time.perf_counter())
            completed = run_python_worker(
                ["-c", worker, root, str(int(seed)),
                 str(started + timeout) if timeout is not None else "inf",
                 json.dumps(list(allowed_imports))],
                cwd=root,
                timeout_s=remaining,
                input_data=request,
            )
        except subprocess.TimeoutExpired:
            return AlgorithmRunResult(
                False,
                errors=("Candidate algorithm exceeded %.3f second runtime limit" % timeout,),
                runtime_s=time.perf_counter() - started,
                timed_out=True,
            )
        try:
            payload = json.loads(completed.stdout)
        except ValueError:
            detail = completed.stderr.strip() or completed.stdout.strip() or "Subprocess did not return a result"
            return AlgorithmRunResult(
                False,
                errors=("Candidate algorithm process failed: %s" % detail[-2000:],),
                runtime_s=time.perf_counter() - started,
            )
        if completed.returncode != 0 or not payload.get("ok"):
            message = str(payload.get("error") or completed.stderr.strip() or "Algorithm process failed")
            if payload.get("traceback"):
                message += "\n" + str(payload["traceback"])
            return AlgorithmRunResult(
                False,
                errors=(message[-2000:],),
                runtime_s=float(payload.get("runtime_s", time.perf_counter() - started)),
            )
        item = payload["schedule"]
        selected_ids, start_times = _normalize_schedule_fields(
            item["selected_candidate_ids"], item["start_times_s"]
        )
        schedule = Schedule(
            selected_candidate_ids=selected_ids,
            method=str(item.get("method", "generated_algorithm")),
            seed=int(item.get("seed", seed)),
            status=str(item.get("status", "ok")),
            backend=str(item.get("backend", "subprocess")),
            start_times_s=start_times,
        )
        from eos.environment.planning.rules import validate_schedule
        validation = validate_schedule(instance, schedule)
        if not validation.valid:
            return AlgorithmRunResult(False, schedule=schedule,
                errors=tuple(validation.errors), runtime_s=time.perf_counter() - started)
        return AlgorithmRunResult(
            True,
            schedule=schedule,
            runtime_s=float(payload.get("runtime_s", time.perf_counter() - started)),
            validation=validation,
        )
    except (OSError, TypeError, ValueError, KeyError) as exc:
        return AlgorithmRunResult(
            False,
            errors=("Unable to run candidate algorithm: %s: %s" % (type(exc).__name__, exc),),
            runtime_s=time.perf_counter() - started,
        )


# 以下函数模板兼容组件源自 LLM4AD，保留原许可说明。
# This file is part of the LLM4AD project (https://github.com/Optima-CityU/llm4ad).
# Last Revision: 2025/2/16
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


class Evaluation(ABC):
    def __init__(
            self,
            template_program: str | Program,
            task_description: str = '',
            use_numba_accelerate: bool = False,
            use_protected_div: bool = False,
            protected_div_delta: float = 1e-5,
            random_seed: int | None = None,
            timeout_seconds: int | float = None,
            *,
            exec_code: bool = True,
            safe_evaluate: bool = True,
            daemon_eval_process: bool = False,
            fork_proc: Literal['auto'] | bool = 'auto'
    ):
        """Evaluation interface for executing generated code.
        Args:
            use_numba_accelerate: Wrap the function with '@numba.jit(nopython=True)'.
            use_protected_div   : Modify 'a / b' => 'a / (b + delta)'. Maybe useful for mathematical tasks.
            protected_div_delta : Delta value in protected div.
            random_seed         : If is not None, set random seed in the first line of the function body.
            timeout_seconds     : Terminate the evaluation after timeout seconds.
            exec_code           : Using 'exec()' to compile the code and provide the callable function.
                If is set to 'False', the 'callable_func' argument in 'self.evaluate_program' is always 'None'.
                If is set to 'False', the user should provide the score of the program based on 'program_str' argument in 'self.evaluate_program'.
            safe_evaluate       : Evaluate in safe mode using a new process. If is set to False,
                the evaluation will not be terminated after timeout seconds. The user should consider how to
                terminate evaluating in time.
            daemon_eval_process : Set the evaluate process as a daemon process. If set to True,
                you can not set new processes in the evaluator. Which means in self.evaluate_program(),
                you can not create new processes.
            fork_proc           : This arg is valid when safe_evaluate=True, which determines to 'fork' process or 'spawn' a safe process.
                If set to 'auto', the process creating method will depend on OS. Set to 'True' to use 'fork', 'False' to use 'spawn'.

        -Assume that: use_numba_accelerate=True, self.use_protected_div=True, and self.random_seed=2024.
        -The original function:
        --------------------------------------------------------------------------------
        import numpy as np

        def f(a, b):
            a = np.random.random()
            return a / b
        --------------------------------------------------------------------------------
        -In the Evaluation phase, the modified function will be:
        --------------------------------------------------------------------------------
        import numpy as np
        import numba

        @numba.jit(nopython=True)
        def f():
            np.random.seed(2024)
            a = np.random.random()
            return _protected_div(a, b)

        def _protected_div(a, b, delta=1e-5):
            return a / (b + delta)
        --------------------------------------------------------------------------------
        As shown above, the 'import numba', 'numba.jit()' decorator, and '_protected_dev' will be added by this function.
        """
        self.template_program = template_program
        self.task_description = task_description
        self.use_numba_accelerate = use_numba_accelerate
        self.use_protected_div = use_protected_div
        self.protected_div_delta = protected_div_delta
        self.random_seed = random_seed
        self.timeout_seconds = timeout_seconds
        self.exec_code = exec_code
        self.safe_evaluate = safe_evaluate
        self.daemon_eval_process = daemon_eval_process
        self.fork_proc = fork_proc

    @abstractmethod
    def evaluate_program(self, program_str: str, callable_func: callable, **kwargs) -> Any | None:
        r"""Evaluate a given function. You can use compiled function (function_callable),
        as well as the original function strings for evaluation.
        Args:
            program_str: The function in string. You can _ignore this argument when implementation. (See below).
            callable_func: The callable heuristic function. You can call it using `callable_func(args, kwargs)`.
        Return:
            Returns the fitness value.

        Assume that: self.use_numba_accelerate = True, self.use_protected_div = True,
        and self.random_seed = 2024, the argument 'function_str' will be something like below:
        --------------------------------------------------------------------------------
        import numpy as np
        import numba

        @numba.jit(nopython=True)
        def f(a, b):
            np.random.seed(2024)
            a = a + np.random.random()
            return _protected_div(a, b)

        def _protected_div(a, b, delta=1e-5):
            return a / (b + delta)
        --------------------------------------------------------------------------------
        As shown above, the 'import numba', 'numba.jit()' decorator,
        and '_protected_dev' will be added by this function.
        """
        raise NotImplementedError('Must provide a evaluator for a function.')

class SecureEvaluator:
    def __init__(self,
                 evaluator: Evaluation,
                 debug_mode=False,
                 **kwargs):
        self._evaluator = evaluator
        self._debug_mode = debug_mode
        fork_proc = self._evaluator.fork_proc

        if self._evaluator.safe_evaluate:
            if fork_proc == 'auto':
                # force MacOS and Linux use 'fork' to generate new process
                if sys.platform.startswith('darwin') or sys.platform.startswith('linux'):
                    multiprocessing.set_start_method('fork', force=True)
            elif fork_proc is True:
                multiprocessing.set_start_method('fork', force=True)
            elif fork_proc is False:
                multiprocessing.set_start_method('spawn', force=True)

    def _modify_program_code(self, program_str: str) -> str:
        function_name = TextFunctionProgramConverter.text_to_function(program_str).name
        if self._evaluator.use_numba_accelerate:
            program_str = ModifyCode.add_numba_decorator(
                program_str, function_name=function_name
            )
        if self._evaluator.use_protected_div:
            program_str = ModifyCode.replace_div_with_protected_div(
                program_str, self._evaluator.protected_div_delta, self._evaluator.use_numba_accelerate
            )
        if self._evaluator.random_seed is not None:
            program_str = ModifyCode.add_numpy_random_seed_to_func(
                program_str, function_name, self._evaluator.random_seed
            )
        return program_str

    def evaluate_program(self, program: str | Program, **kwargs):
        try:
            program_str = str(program)
            # record function name BEFORE modifying program code
            function_name = TextFunctionProgramConverter.text_to_function(program_str).name

            program_str = self._modify_program_code(program_str)
            if self._debug_mode:
                print(f'DEBUG: evaluated program:\n{program_str}\n')

            # safe evaluate
            if self._evaluator.safe_evaluate:
                result_queue = multiprocessing.Queue()
                process = multiprocessing.Process(
                    target=self._evaluate_in_safe_process,
                    args=(program_str, function_name, result_queue),
                    kwargs=kwargs,
                    daemon=self._evaluator.daemon_eval_process
                )
                process.start()

                if self._evaluator.timeout_seconds is not None:
                    try:
                        # get the result in timeout seconds
                        result = result_queue.get(timeout=self._evaluator.timeout_seconds)
                        # after getting the result, terminate/kill the process
                        process.terminate()
                        process.join(timeout=5)
                        if process.is_alive():
                            process.kill()
                            process.join()
                    except:
                        # timeout
                        if self._debug_mode:
                            print(f'DEBUG: the evaluation time exceeds {self._evaluator.timeout_seconds}s.')
                        process.terminate()
                        process.join(timeout=5)
                        if process.is_alive():
                            process.kill()
                            process.join()
                        result = None
                else:
                    result = result_queue.get()
                    process.terminate()
                    process.join(timeout=5)
                    if process.is_alive():
                        process.kill()
                        process.join()
                return result
            else:
                return self._evaluate(program_str, function_name, **kwargs)
        except Exception as e:
            if self._debug_mode:
                print("DEBUG: Exception occurred in evaluate_program:")
                traceback.print_exc()  # 这将打印完整红色报错信息
            return None

    def evaluate_program_record_time(self, program: str | Program, **kwargs):
        evaluate_start = time.time()
        result = self.evaluate_program(program, **kwargs)
        return result, time.time() - evaluate_start

    def _evaluate_in_safe_process(self, program_str: str, function_name, result_queue: multiprocessing.Queue, **kwargs):
        try:
            if self._evaluator.exec_code:
                # compile the program, and maps the global func/var/class name to its address
                all_globals_namespace = {}
                # execute the program, map func/var/class to global namespace
                exec(program_str, all_globals_namespace)
                # get the pointer of 'function_to_run'
                program_callable = all_globals_namespace[function_name]
            else:
                program_callable = None

            # get evaluate result
            res = self._evaluator.evaluate_program(program_str, program_callable, **kwargs)
            result_queue.put(res)
        except Exception as e:
            if self._debug_mode:
                print("DEBUG: Exception occurred in evaluate_program:")
                traceback.print_exc()  # 这将打印完整红色报错信息
            result_queue.put(None)

    def _evaluate(self, program_str: str, function_name, **kwargs):
        try:
            if self._evaluator.exec_code:
                # compile the program, and maps the global func/var/class name to its address
                all_globals_namespace = {}
                # execute the program, map func/var/class to global namespace
                exec(program_str, all_globals_namespace)
                # get the pointer of 'function_to_run'
                program_callable = all_globals_namespace[function_name]
            else:
                program_callable = None

            # get evaluate result
            res = self._evaluator.evaluate_program(program_str, program_callable, **kwargs)
            return res
        except Exception as e:
            if self._debug_mode:
                print("DEBUG: Exception occurred in evaluate_program:")
                traceback.print_exc()  # 这将打印完整红色报错信息
            return None

@dataclass(frozen=True)
class CompleteProgram:
    source: str
    allowed_imports: tuple[str, ...] = tuple(ALLOWED_IMPORTS)

def compile_complete_program(
    source: str, *, allowed_imports=ALLOWED_IMPORTS,
) -> CompleteProgram:
    """Check a complete solver and retain its permitted imports."""
    report = _checked_algorithm_source(source, tuple(allowed_imports), validate_algorithm_source)
    if not report.valid:
        raise ValueError("Invalid complete algorithm: %s" % "; ".join(report.errors))
    return CompleteProgram(source, tuple(allowed_imports))

def execute_complete_program(problem, program: CompleteProgram, seed: int,
                             time_limit_s: float, *, method: str = None):
    if time_limit_s is None or math.isnan(float(time_limit_s)) or time_limit_s <= 0:
        raise ValueError("Complete algorithms require a positive runtime limit")
    result = run_algorithm_source(program.source, problem.snapshot, seed=seed,
                                  timeout_s=time_limit_s,
                                  allowed_imports=program.allowed_imports)
    if not result.valid or result.schedule is None:
        raise RuntimeError("Complete algorithm execution failed: %s" % "; ".join(result.errors))
    schedule = replace(result.schedule, method=method) if method is not None else result.schedule
    if result.validation is not None:
        retain_validation(problem.snapshot, schedule, result.validation)
    return schedule


def _candidate_builtins(allowed_imports):
    """提供全部内置函数，仅检查候选程序请求导入的模块。"""
    original_import = builtins.__import__
    allowed = set(allowed_imports)

    def import_module(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name.split(".")[0] not in allowed:
            raise ImportError("不允许导入模块：%s" % name)
        return original_import(name, globals, locals, fromlist, level)

    namespace = vars(builtins).copy()
    namespace["__import__"] = import_module
    return namespace


def _schedule_payload(value, seed):
    if isinstance(value, Schedule):
        schedule = value
    elif isinstance(value, dict):
        schedule = Schedule(
            selected_candidate_ids=value.get("selected_candidate_ids", []),
            method=str(value.get("method", "generated_algorithm")),
            seed=int(value.get("seed", seed)),
            status=str(value.get("status", "ok")),
            backend=str(value.get("backend", "subprocess")),
            start_times_s=value.get("start_times_s", {}),
        )
    else:
        raise TypeError("solve() must return a Schedule or schedule dictionary")

    selected_ids, start_times = _normalize_schedule_fields(
        schedule.selected_candidate_ids, schedule.start_times_s
    )
    return {
        "selected_candidate_ids": selected_ids,
        "method": str(schedule.method),
        "seed": int(schedule.seed),
        "status": str(schedule.status),
        "backend": str(schedule.backend),
        "start_times_s": {
            str(key): value
            for key, value in start_times.items()
        },
    }


def _worker_main():
    """Execute a candidate in the isolated child interpreter."""
    started = time.perf_counter()
    try:
        _project_root, raw_seed = sys.argv[1:3]
        from eos.environment.planning.problem import PlanningProblem

        seed = int(raw_seed)
        request = json.load(sys.stdin)
        problem = PlanningProblem(instance_from_dict(request['instance']))
        if len(sys.argv) > 3 and sys.argv[3] != "inf":
            problem.set_deadline(float(sys.argv[3]))
        source = request['source']
        allowed_imports = json.loads(sys.argv[4]) if len(sys.argv) > 4 else ALLOWED_IMPORTS
        namespace = {"__name__": "candidate_algorithm",
                     "__builtins__": _candidate_builtins(allowed_imports)}
        # 将候选的打印输出与执行器的 JSON 返回通道分开。
        with redirect_stdout(sys.stderr):
            exec(compile(source, '<candidate>', "exec"), namespace)
            schedule = namespace["solve"](problem, seed=seed)
        payload = {
            "ok": True,
            "schedule": _schedule_payload(schedule, seed),
            "runtime_s": time.perf_counter() - started,
        }
        print(json.dumps(payload, ensure_ascii=False))
    except Exception as exc:
        print(json.dumps({
            "ok": False,
            "error": "%s: %s" % (type(exc).__name__, exc),
            "traceback": traceback.format_exc()[-3000:],
            "runtime_s": time.perf_counter() - started,
        }, ensure_ascii=False))
        raise SystemExit(1)
