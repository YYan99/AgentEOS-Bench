# Copyright 2023 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# Modified for AgentEOS-Bench (adapted to LLM4AD/EOS adapter imports and checkpoint
# serialization).

"""通过岛、得分簇和程序抽样实现 FunSearch 程序数据库。"""
from __future__ import annotations

import copy
import dataclasses
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from eos.adapters.llm4ad.code import ModifyCode, Function, Program, TextFunctionProgramConverter


@dataclasses.dataclass(frozen=True)
class ProgramsDatabaseConfig:
    """配置程序数据库：提示函数数量、岛数量、重启间隔及簇采样温度的初值与周期。"""
    functions_per_prompt: int = 2
    num_islands: int = 10
    reset_period: int = 4 * 60 * 60
    cluster_sampling_temperature_init: float = 0.1
    cluster_sampling_temperature_period: int = 30_000

    def __post_init__(self):
        for name in ('functions_per_prompt', 'num_islands', 'cluster_sampling_temperature_period'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('reset_period', 'cluster_sampling_temperature_init'):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    """对一维有限数值执行带温度的稳定 softmax 归一化。"""
    try:
        if not np.all(np.isfinite(logits)):
            non_finites = set(logits[~np.isfinite(logits)])
            raise ValueError(f'`logits` contains non-finite value(s): {non_finites}')
        if not np.issubdtype(logits.dtype, np.floating):
            logits = np.array(logits, dtype=np.float32)

        scaled = logits / temperature
        weights = np.exp(scaled - np.max(scaled))
        result = weights / np.sum(weights)
        # Ensure that probabilities sum to 1 to prevent error in `np.random.choice`.
        index = np.argmax(result)
        result[index] = 1 - np.sum(result[0:index]) - np.sum(result[index + 1:])
        return result
    except TypeError as type_err:
        print(logits)
        raise type_err


@dataclasses.dataclass(frozen=True)
class Prompt:
    """数据库生成的采样提示。

    code 保存代码提示，version_generated 保存生成版本编号，
    island_id 指定父程序所在的岛，新程序也将登记到该岛。"""
    code: str
    version_generated: int
    island_id: int
    parent_sources: tuple[str, ...] = ()


class ProgramsDatabase:
    """按岛组织候选程序及各岛最佳得分。"""

    def __init__(
            self,
            config: ProgramsDatabaseConfig,
            template: Program,
            function_to_evolve: str,
            rng=None,
    ) -> None:
        self._rng = rng if rng is not None else np.random
        self._config: ProgramsDatabaseConfig = config
        self._template: Program = template
        self._function_to_evolve: str = function_to_evolve
        # Initialize empty islands.
        self._islands: list[Island] = []
        for _ in range(config.num_islands):
            self._islands.append(
                Island(template, function_to_evolve, config.functions_per_prompt,
                       config.cluster_sampling_temperature_init,
                       config.cluster_sampling_temperature_period, self._rng)
            )
        self._best_score_per_island: list[float] = ([-float('inf')] * config.num_islands)
        self._best_program_per_island: list[Function | None] = ([None] * config.num_islands)
        self._best_scores_per_test_per_island: list[Any | None] = ([None] * config.num_islands)
        self._last_reset_time: float = time.time()

    def get_prompt(self) -> Prompt:
        """随机选择一个岛并构建包含已有程序的提示。"""
        island_id = self._rng.randint(len(self._islands))
        code, version_generated = self._islands[island_id].get_prompt()
        return Prompt(code, version_generated, int(island_id),
                      tuple(str(f) for f in self._islands[island_id]._last_prompt_functions))

    @property
    def islands(self):
        return self._islands

    def _register_function_in_island(
            self,
            function: Function,
            island_id: int,
            score: int | float,
    ) -> None:
        """将函数登记到指定岛并更新该岛最佳程序。"""
        self._islands[island_id].register_function(function, score)
        if score > self._best_score_per_island[island_id]:
            self._best_program_per_island[island_id] = function
            self._best_scores_per_test_per_island[island_id] = score
            self._best_score_per_island[island_id] = score

    def register_function(
            self,
            function: Function,
            island_id: int | None,
            score: Any,
    ) -> None:
        """登记候选程序；初始化时加入所有岛，并检查重启周期。"""
        # In an asynchronous funsearch_impl we should consider the possibility of
        # registering a program on an island that had been reset after the prompt
        # was generated. Leaving that out here for simplicity.
        if island_id is None:
            # This is a program added at the beginning, so adding it to all islands.
            for island_id in range(len(self._islands)):
                self._register_function_in_island(function, island_id, score)
        else:
            self._register_function_in_island(function, island_id, score)

        # Check whether it is time to reset an island.
        if time.time() - self._last_reset_time > self._config.reset_period:
            self._last_reset_time = time.time()
            self.reset_islands()

    def reset_islands(self) -> None:
        """重置较弱的一半岛，并从保留岛选取创始程序。"""
        # We sort best scores after adding minor noise to break ties.
        indices_sorted_by_score: np.ndarray = np.argsort(
            self._best_score_per_island +
            self._rng.randn(len(self._best_score_per_island)) * 1e-6)
        num_islands_to_reset = self._config.num_islands // 2
        reset_islands_ids = indices_sorted_by_score[:num_islands_to_reset]
        keep_islands_ids = indices_sorted_by_score[num_islands_to_reset:]
        for island_id in reset_islands_ids:
            self._islands[island_id] = Island(
                self._template,
                self._function_to_evolve,
                self._config.functions_per_prompt,
                self._config.cluster_sampling_temperature_init,
                self._config.cluster_sampling_temperature_period, self._rng)
            self._best_score_per_island[island_id] = -float('inf')
            founder_island_id = self._rng.choice(keep_islands_ids)
            founder = self._best_program_per_island[founder_island_id]
            founder_scores = self._best_scores_per_test_per_island[founder_island_id]
            self._register_function_in_island(founder, island_id, founder_scores)

    def state_dict(self):
        """Export the database without losing duplicate entries or best-program ties."""
        random_state = self._rng.get_state()
        return {
            "config": dataclasses.asdict(self._config),
            "islands": [[{"score": float(score), "functions": [str(f) for f in cluster.programs]}
                         for score, cluster in island.clusters.items()] for island in self._islands],
            "counts": [island.get_num_programs() for island in self._islands],
            "best_scores": [float(s) if np.isfinite(s) else None for s in self._best_score_per_island],
            "best_programs": [str(f) if f is not None else None for f in self._best_program_per_island],
            "reset_elapsed_s": max(0.0, time.time() - self._last_reset_time),
            "random_state": [random_state[0], random_state[1].tolist(), *random_state[2:]],
        }

    def load_state_dict(self, state):
        """Restore a matching database; downtime does not advance its restart clock."""
        if state["config"] != dataclasses.asdict(self._config):
            raise ValueError("FunSearch database configuration differs from the checkpoint")
        if len(state["islands"]) != len(self._islands):
            raise ValueError("FunSearch island count differs from the checkpoint")
        for i, clusters in enumerate(state["islands"]):
            island = self._islands[i]
            island._clusters.clear()
            island._num_programs = 0
            for cluster in clusters:
                for source in cluster["functions"]:
                    island.register_function(TextFunctionProgramConverter.text_to_function(source), cluster["score"])
            island._num_programs = state["counts"][i]
        self._best_score_per_island = [s if s is not None else -float('inf') for s in state["best_scores"]]
        self._best_scores_per_test_per_island = list(self._best_score_per_island)
        self._best_program_per_island = [TextFunctionProgramConverter.text_to_function(s) if s else None
                                         for s in state["best_programs"]]
        self._last_reset_time = time.time() - state["reset_elapsed_s"]
        r = state["random_state"]
        self._rng.set_state((r[0], np.array(r[1], dtype=np.uint32), r[2], r[3], r[4]))


class Island:
    """程序数据库中的单个岛，按得分组织候选簇。"""

    def __init__(
            self,
            template: Program,
            function_to_evolve: str,
            functions_per_prompt: int,
            cluster_sampling_temperature_init: float,
            cluster_sampling_temperature_period: int,
            rng=None,
    ) -> None:
        self._rng = rng if rng is not None else np.random
        self._template: Program = template
        self._function_to_evolve: str = function_to_evolve
        self._functions_per_prompt: int = functions_per_prompt
        self._cluster_sampling_temperature_init = cluster_sampling_temperature_init
        self._cluster_sampling_temperature_period = (cluster_sampling_temperature_period)
        self._clusters: dict[Any, Cluster] = {}
        self._num_programs: int = 0

    @property
    def clusters(self):
        return self._clusters

    def get_num_programs(self) -> int:
        """返回已登记程序数量，供日志和温度调度使用。"""
        return self._num_programs

    def register_function(
            self,
            function: Function,
            score: int | float,
    ) -> None:
        """将程序加入当前岛中对应得分的簇。"""
        signature = score
        if signature not in self._clusters:
            self._clusters[signature] = Cluster(score, function, self._rng)
        else:
            self._clusters[signature].register_program(function)
        self._num_programs += 1

    def get_prompt(self) -> tuple[str, int]:
        """按得分簇与程序长度抽样，构建当前岛的提示。"""
        signatures = list(self._clusters.keys())
        cluster_scores = np.array(
            [self._clusters[signature].score for signature in signatures])

        # ------------------------------------------------------------------------------
        # Normalized the score
        # ------------------------------------------------------------------------------
        max_abs_score = float(np.abs(cluster_scores).max())
        if max_abs_score > 1:
            cluster_scores = cluster_scores.astype(float) / max_abs_score
        # ------------------------------------------------------------------------------

        # Convert scores to probabilities using softmax with temperature schedule.
        period = self._cluster_sampling_temperature_period
        temperature = self._cluster_sampling_temperature_init * (
                1 - (self._num_programs % period) / period)
        probabilities = _softmax(cluster_scores, temperature)

        # At the beginning of an experiment when we have few clusters, place fewer
        # programs into the prompt.
        functions_per_prompt = min(len(self._clusters), self._functions_per_prompt)

        idx = self._rng.choice(
            len(signatures), size=functions_per_prompt, p=probabilities)
        chosen_signatures = [signatures[i] for i in idx]
        implementations = []
        scores = []
        for signature in chosen_signatures:
            cluster = self._clusters[signature]
            implementations.append(cluster.sample_program())
            scores.append(cluster.score)

        indices = np.argsort(scores)
        sorted_implementations = [implementations[i] for i in indices]
        self._last_prompt_functions = sorted_implementations
        version_generated = len(sorted_implementations) + 1
        return self._generate_prompt(sorted_implementations), version_generated

    def _generate_prompt(self, implementations: Sequence[Function]) -> str:
        """将已有函数改名为递增版本并追加待生成函数的头部。"""
        implementations = copy.deepcopy(implementations)  # We will mutate these.

        # Format the names and docstrings of functions to be included in the prompt.
        versioned_functions: list[Function] = []
        for i, implementation in enumerate(implementations):
            new_function_name = f'{self._function_to_evolve}_v{i}'
            implementation.name = new_function_name
            # Update the docstring for all subsequent functions after `_v0`.
            if i >= 1:
                implementation.docstring = (
                    f'Improved version of `{self._function_to_evolve}_v{i - 1}`.')
            # If the function is recursive, replace calls to itself with its new name.
            implementation = ModifyCode.rename_function(
                str(implementation), self._function_to_evolve, new_function_name)
            versioned_functions.append(
                TextFunctionProgramConverter.text_to_function(implementation)
            )

        # Create the header of the function to be generated by the LLM.
        next_version = len(implementations)
        new_function_name = f'{self._function_to_evolve}_v{next_version}'
        header = dataclasses.replace(
            implementations[-1],
            name=new_function_name,
            body='',
            docstring=('Improved version of '
                       f'`{self._function_to_evolve}_v{next_version - 1}`.'),
        )
        versioned_functions.append(header)

        # Replace functions in the template with the list constructed here.
        prompt = dataclasses.replace(self._template, functions=versioned_functions)
        return str(prompt)


class Cluster:
    """同一岛内具有相同得分的程序簇。"""

    def __init__(self, score: float, implementation: Function, rng=None):
        self._rng = rng if rng is not None else np.random
        self._score = score
        self._programs: list[Function] = [implementation]
        self._lengths: list[int] = [len(str(implementation))]

    @property
    def score(self) -> float:
        """返回当前程序簇的得分。"""
        return self._score

    @property
    def programs(self):
        return self._programs

    def register_program(self, program: Function) -> None:
        """将程序及其源码长度加入当前簇。"""
        self._programs.append(program)
        self._lengths.append(len(str(program)))

    def sample_program(self) -> Function:
        """按长度偏好抽样，较短程序具有较高概率。"""
        normalized_lengths = (np.array(self._lengths) - min(self._lengths)) / (
                max(self._lengths) + 1e-6)
        probabilities = _softmax(-normalized_lengths, temperature=1.0)
        return self._rng.choice(self._programs, p=probabilities)  # noqa
