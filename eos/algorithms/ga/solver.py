"""同时搜索候选选择、安排顺序和开始时间的遗传算法。"""

from __future__ import annotations

import random
import time
import math
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, List, Optional, Tuple

from eos.base.models import Instance, PlanningState, Schedule
from eos.algorithms._search_insertion import first_insertion
from eos.algorithms.ga.insertion import insert_decoded_candidate
from eos.environment.planning.problem import PlanningProblem, ensure_problem


@dataclass(frozen=True)
class GAGenome:
    order: Tuple[int, ...]
    active: FrozenSet[int]
    start_hint: Tuple[Tuple[int, float], ...] = ()

    def hints(self) -> Dict[int, float]:
        return dict(self.start_hint)


def _ordered_crossover(first: Tuple[int, ...], second: Tuple[int, ...],
                       rng: random.Random) -> Tuple[int, ...]:
    if len(first) < 2:
        return tuple(first)
    left, right = sorted(rng.sample(range(len(first)), 2))
    right += 1
    child: List[Optional[int]] = [None] * len(first)
    child[left:right] = first[left:right]
    used = set(first[left:right])
    fill = iter(item for item in second if item not in used)
    for index in list(range(right, len(child))) + list(range(left)):
        child[index] = next(fill)
    return tuple(int(item) for item in child)


def _mutate_ga_genome(genome: Tuple[int, ...], rng: random.Random,
                      mutation_rate: float) -> Tuple[int, ...]:
    genes = list(genome)
    if len(genes) < 2 or rng.random() >= mutation_rate:
        return tuple(genes)
    left, right = sorted(rng.sample(range(len(genes)), 2))
    operation = rng.randrange(3)
    if operation == 0:
        genes[left], genes[right] = genes[right], genes[left]
    elif operation == 1:
        genes.insert(left, genes.pop(right))
    else:
        genes[left:right + 1] = reversed(genes[left:right + 1])
    return tuple(genes)


def _decode_research_genome(problem, genome: GAGenome, seed: int = 0,
                            fixed_state: Optional[PlanningState] = None):
    state = fixed_state or problem.initial_state()
    hints = genome.hints()
    complete = True
    for candidate_id in genome.order:
        if problem.remaining_time_s() <= 0:
            complete = False
            break
        if candidate_id not in genome.active or candidate_id in state.selected_candidate_ids:
            continue
        placed = insert_decoded_candidate(problem, state, candidate_id, hints.get(candidate_id))
        if placed is None:
            continue
        if placed.accepted:
            state = placed.state
    schedule = problem.to_schedule(state, method="ga", seed=seed,
                                   backend="python_ga_schedule_genome")
    normalized = GAGenome(genome.order, frozenset(state.selected_candidate_ids),
                          tuple(sorted((item, state.start_times_s[item])
                                       for item in state.selected_candidate_ids)))
    return normalized, schedule, complete


def _decode_ga_genome(problem, genome: Tuple[int, ...], seed: int = 0) -> Schedule:
    """兼容既有调用：将排列按全部启用的个体解码。"""
    return _decode_research_genome(problem, GAGenome(tuple(genome),
                                  frozenset(genome)), seed)[1]


def _profit_exchange(problem, genome, rng, attempts, fixed_state=None):
    """Try bounded profitable exchanges, then refill released capacity."""
    normalized, schedule, complete = _decode_research_genome(problem, genome, fixed_state=fixed_state)
    if not complete:
        return genome
    report = problem.validate(schedule)
    if not report.valid:
        return genome
    best, best_profit = normalized, report.selected_profit
    by_id = problem.snapshot.candidate_by_id()
    tasks = problem.snapshot.task_by_id()
    fixed_ids = set(fixed_state.selected_candidate_ids) if fixed_state else set()
    state = PlanningState(tuple(schedule.selected_candidate_ids), dict(schedule.start_times_s))
    pending = [item for item in genome.order if item not in normalized.active
               and problem.remaining_visits(state, by_id[item].task_id) > 0]
    pending.sort(key=lambda item: (-tasks[by_id[item].task_id].profit,
                                   tasks[by_id[item].task_id].duration_s, item))
    # Draw among promising task/window choices instead of retrying one target.
    shortlist = pending[:32]
    rng.shuffle(shortlist)
    for target in shortlist[:max(1, int(attempts))]:
        if problem.remaining_time_s() <= 0:
            break
        candidate = by_id[target]
        movable = [item for item in state.selected_candidate_ids if item not in fixed_ids
                   and by_id[item].satellite_id == candidate.satellite_id]
        movable.sort(key=lambda item: (tasks[by_id[item].task_id].profit /
                                      max(tasks[by_id[item].task_id].duration_s, 1e-9),
                                      tasks[by_id[item].task_id].profit, item))
        # Diversify the low-value removal choices while keeping exchanges small.
        low = movable[:12]
        rng.shuffle(low)
        for count in (1, 2):
            if problem.remaining_time_s() <= 0 or len(low) < count:
                break
            edited = problem.edit(state, remove_ids=low[:count], fixed_state=fixed_state)
            if not edited.accepted:
                continue
            placed = insert_decoded_candidate(problem, edited.state, target)
            if placed is None:
                continue
            trial = placed.state
            pool = [item for item in genome.order if item not in trial.selected_candidate_ids]
            pool.sort(key=lambda item: (-tasks[by_id[item].task_id].profit,
                                        by_id[item].window_end_s, item))
            for item in pool:
                if problem.remaining_time_s() <= 0:
                    break
                added = insert_decoded_candidate(problem, trial, item)
                if added is not None:
                    trial = added.state
            candidate_schedule = problem.to_schedule(trial, 'ga_exchange')
            checked = problem.validate(candidate_schedule)
            if checked.valid and checked.selected_profit > best_profit:
                active = frozenset(trial.selected_candidate_ids)
                order = tuple(trial.selected_candidate_ids) + tuple(
                    item for item in genome.order if item not in active)
                best = GAGenome(order, active, tuple(sorted(trial.start_times_s.items())))
                best_profit = checked.selected_profit
                state = trial
    return best


def _satellite_crossover(problem, first, second, rng):
    """Inherit whole satellite schedules rather than independent on/off bits."""
    by_id = problem.snapshot.candidate_by_id()
    satellite_ids = sorted({candidate.satellite_id for candidate in problem.snapshot.candidates})
    selected, hints = [], {}
    for satellite_id in satellite_ids:
        parent = first if rng.random() < 0.5 else second
        parent_hints = parent.hints()
        for item in parent.order:
            if item in parent.active and by_id[item].satellite_id == satellite_id:
                selected.append(item)
                if item in parent_hints:
                    hints[item] = parent_hints[item]
    active = frozenset(selected)
    rest = _ordered_crossover(first.order, second.order, rng)
    order = tuple(selected) + tuple(item for item in rest if item not in active)
    return GAGenome(order, active, tuple(sorted(hints.items())))


def _mutate_research_genome(problem, genome: GAGenome, rng: random.Random,
                            mutation_rate: float, time_mutation_rate: float,
                            local_repair_attempts: int,
                            fixed_state: Optional[PlanningState] = None) -> GAGenome:
    if rng.random() >= mutation_rate:
        return genome
    order = list(genome.order)
    active = set(genome.active)
    hints = genome.hints()
    fixed_ids = set(fixed_state.selected_candidate_ids) if fixed_state else set()
    movable = list(active - fixed_ids)
    operation = 3 if rng.random() < time_mutation_rate else rng.choice((0, 1, 2, 4))
    by_id = problem.snapshot.candidate_by_id()
    if operation in (1, 4):
        return _profit_exchange(problem, genome, rng, local_repair_attempts, fixed_state)
    if operation == 0:
        order = list(_mutate_ga_genome(tuple(order), rng, 1.0))
    elif operation == 2 and movable:
        old = rng.choice(movable)
        choices = [item for item in order if item not in active and
                   by_id[item].task_id == by_id[old].task_id]
        if choices:
            new = rng.choice(choices)
            active.remove(old)
            active.add(new)
            hints.pop(old, None)
            hints.pop(new, None)
            order.remove(new)
            order.insert(order.index(old), new)
    elif operation == 3 and movable:
        item = rng.choice(movable)
        selected = tuple(item for item in genome.order if item in active)
        state = PlanningState(selected, {item: hints[item] for item in selected if item in hints})
        partial = problem.edit(state, remove_ids=(item,), fixed_state=fixed_state)
        if partial.accepted:
            options = problem.start_options(partial.state, item)
            current = hints.get(item)
            alternatives = [value for value in options if current is None or abs(value - current) > 1e-6]
            if alternatives:
                hints[item] = rng.choice(alternatives)
    return GAGenome(tuple(order), frozenset(active), tuple(sorted(hints.items())))


def solve_ga(instance: Instance, population_size: int = 32, generations: int = 20,
             elite_size: int = 2, mutation_rate: float = 0.15,
             crossover_rate: float = 0.9, time_limit_s: float = 60.0,
             seed: int = 0, time_mutation_rate: float = 0.25,
             local_repair_attempts: int = 2,
             fixed_state: Optional[PlanningState] = None,
             generation_callback: Optional[Callable[[int, Schedule, float], None]] = None,
             initial_state: Optional[PlanningState] = None,
             trace: Optional[List[dict]] = None) -> Schedule:
    if not math.isfinite(float(time_limit_s)) or (time_limit_s < 0 and time_limit_s != -1):
        raise ValueError("GA 运行时限必须为有限的非负数，或用 -1 表示无限制")
    problem = PlanningProblem(ensure_problem(instance).snapshot)
    if time_limit_s != -1:
        problem.set_deadline(time.perf_counter() + float(time_limit_s))
    if fixed_state is not None and not problem.validate(problem.to_schedule(fixed_state, "fixed_history")).valid:
        raise ValueError("GA fixed historical schedule is invalid")
    if initial_state is not None:
        if not problem.validate(problem.to_schedule(initial_state, "initial_state")).valid:
            raise ValueError("GA initial schedule is invalid")
        if fixed_state is not None and any(
            item not in initial_state.selected_candidate_ids
            or initial_state.start_times_s[item] != fixed_state.start_times_s[item]
            for item in fixed_state.selected_candidate_ids
        ):
            raise ValueError("GA initial schedule changes fixed history")
    ids = tuple(item.candidate_id for item in problem.snapshot.candidates)
    if not ids or time_limit_s == 0:
        return problem.to_schedule(initial_state or fixed_state or problem.initial_state(), "ga", seed=seed,
                                   status="time_limit" if time_limit_s == 0 else "ok")
    population_size = max(2, int(population_size))
    elite_size = max(1, min(int(elite_size), population_size))
    rng = random.Random(seed)
    population = []
    for _ in range(population_size):
        order = list(ids)
        rng.shuffle(order)
        active = frozenset(item for item in order if rng.random() < 0.8)
        population.append(GAGenome(tuple(order), active))
    cache: Dict[GAGenome, Tuple[float, Schedule, GAGenome]] = {}
    counts = {"cache_hits": 0, "decoded": 0}
    stages = {"decode_s": 0.0, "validation_s": 0.0, "reproduction_s": 0.0}
    search_started = time.perf_counter()
    if initial_state is not None:
        # Replace one random individual; retain the population size and RNG stream.
        selected = tuple(initial_state.selected_candidate_ids)
        active = frozenset(selected)
        genome = GAGenome(selected + tuple(item for item in ids if item not in active),
                          active, tuple(sorted(initial_state.start_times_s.items())))
        population[0] = genome
        schedule = problem.to_schedule(initial_state, "ga", seed=seed)
        cache[genome] = (problem.validate(schedule).selected_profit, schedule, genome)

    phenotype_cache = {}

    def evaluate(genome: GAGenome):
        # Inactive genes do not affect decoding; retain their order for breeding.
        key = (tuple(item for item in genome.order if item in genome.active),
               tuple((item, start) for item, start in genome.start_hint if item in genome.active))
        if genome not in cache and key in phenotype_cache:
            value, schedule, normalized = phenotype_cache[key]
            counts["cache_hits"] += 1
            return value, schedule, GAGenome(genome.order, normalized.active, normalized.start_hint)
        if genome not in cache:
            tick = time.perf_counter()
            normalized, schedule, complete = _decode_research_genome(problem, genome, seed, fixed_state)
            stages["decode_s"] += time.perf_counter() - tick
            counts["decoded"] += 1
            tick = time.perf_counter()
            report = problem.validate(schedule)
            stages["validation_s"] += time.perf_counter() - tick
            value = float(report.selected_profit) if report.valid else float("-inf")
            result = (value, schedule, normalized)
            if complete:
                cache[genome] = result
                phenotype_cache[key] = result
                # Accepted starts are preferred exactly on replay. Removed candidates
                # never changed state, so the normalized genome reproduces this plan.
                if report.valid:
                    cache.setdefault(normalized, result)
            return result
        counts["cache_hits"] += 1
        return cache[genome]

    best = problem.to_schedule(initial_state or fixed_state or problem.initial_state(), "ga", seed=seed)
    best_score = problem.validate(best).selected_profit
    for generation in range(max(0, int(generations)) + 1):
        scored = []
        for genome in population:
            if problem.remaining_time_s() <= 0:
                break
            score, schedule, normalized = evaluate(genome)
            scored.append((score, normalized, schedule))
            if score > best_score:
                best_score, best = score, schedule
        if trace is not None:
            trace.append(dict(generation=generation, evaluated=len(scored),
                population_size=len(population), complete_generation=len(scored)==len(population),
                best_profit=best_score, elapsed_s=time.perf_counter()-search_started,
                counts=dict(counts), stages=dict(stages)))
        if scored and generation_callback is not None:
            generation_callback(generation, best, best_score)
        if not scored or generation >= generations or problem.remaining_time_s() <= 0:
            break
        reproduction_started = time.perf_counter()
        scored.sort(key=lambda item: item[0], reverse=True)
        next_population = [item[1] for item in scored[:elite_size]]

        def tournament() -> GAGenome:
            return max((rng.choice(scored) for _ in range(min(3, len(scored)))),
                       key=lambda item: item[0])[1]

        while len(next_population) < population_size and problem.remaining_time_s() > 0:
            first, second = tournament(), tournament()
            if rng.random() < crossover_rate:
                child = _satellite_crossover(problem, first, second, rng)
            else:
                child = first
            next_population.append(_mutate_research_genome(
                problem, child, rng, mutation_rate, time_mutation_rate,
                local_repair_attempts, fixed_state))
        population = next_population
        stages["reproduction_s"] += time.perf_counter() - reproduction_started
    return best
