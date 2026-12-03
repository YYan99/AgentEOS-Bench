"""ReEvo population rules from LLM4AD commit ffb6acf64497be93932c98d25369352efd3865cf.

See eos/LLM4AD_LICENSE.txt for the upstream license and attribution.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict
from threading import Lock

import numpy as np

from eos.adapters.llm4ad.code import Function


class Population:
    """Keep upstream survival, duplicate handling, and rank-based selection."""

    def __init__(self, pop_size, generation=0, pop=None, *, rng=None):
        self._population = (
            []
            if pop is None
            else (pop if isinstance(pop, list) else pop._population)
        )
        self._pop_size = pop_size
        self._lock = Lock()
        self._next_gen_pop = []
        self._generation = generation
        self._rng = rng if rng is not None else np.random

    def __len__(self):
        return len(self._population)

    def __getitem__(self, item):
        return self._population[item]

    def __setitem__(self, key, value):
        self._population[key] = value

    @property
    def population(self):
        return self._population

    @property
    def elite_function(self):
        return copy.deepcopy(max(self._population, key=lambda f: f.score))

    @property
    def generation(self):
        return self._generation

    def survival(self):
        """Select the best population from parents and a full offspring batch."""
        pop = self._population + self._next_gen_pop
        self._population = sorted(pop, key=lambda f: f.score, reverse=True)[
            : self._pop_size
        ]
        self._next_gen_pop = []
        self._generation += 1

    def register_function(self, func):
        """Reject invalid initialization; penalize duplicates and later failures."""
        if self._generation == 0 and func.score is None:
            return
        if func.score is None:
            func.score = float("-inf")
        with self._lock:
            if self.has_duplicate_function(func):
                func.score = float("-inf")
            self._next_gen_pop.append(func)
            if len(self._next_gen_pop) >= self._pop_size:
                self.survival()

    def has_duplicate_function(self, func):
        """Preserve upstream duplicate-by-source OR duplicate-by-score semantics."""
        return any(
            str(f) == str(func) or func.score == f.score
            for f in self._population + self._next_gen_pop
        )

    def selection(self):
        """Sample a finite-score parent with probability proportional to 1/(r+n)."""
        funcs = sorted(
            (f for f in self._population if not math.isinf(f.score)),
            key=lambda f: f.score,
            reverse=True,
        )
        probabilities = np.array(
            [1 / (rank + len(funcs)) for rank in range(len(funcs))]
        )
        probabilities /= np.sum(probabilities)
        return self._rng.choice(funcs, p=probabilities)

    def state_dict(self):
        """Serialize both active and unfinished offspring populations."""
        return {
            "generation": self._generation,
            "population": [asdict(f) for f in self._population],
            "next_generation": [asdict(f) for f in self._next_gen_pop],
        }

    def load_state_dict(self, state):
        """Restore the exact population boundary without replaying selection."""
        self._generation = state["generation"]
        self._population = [Function(**item) for item in state["population"]]
        self._next_gen_pop = [
            Function(**item) for item in state["next_generation"]
        ]
