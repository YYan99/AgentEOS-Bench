"""运行几个可直接核对答案的卫星排程小例子。"""

from dataclasses import replace

from eos.algorithms.greedy.solver import solve_greedy
from eos.base.models import Candidate, Instance, Satellite, Schedule, Task
from eos.environment.planning.problem import PlanningProblem
from eos.environment.planning.rules import (
    TIME_TOLERANCE_S, find_earliest_feasible_start, validate_schedule,
)


def small_instance():
    satellite = Satellite('S1', 7_000_000.0, 0.0, 0.0, 0.0)
    first = Task('T1', 0.0, 0.0, 0.0, 40.0, 10.0, 8.0, 'S1', 0.0)
    second = replace(first, task_id='T2', profit=6.0)
    windows = [
        Candidate(1, 'S1', 'T1', 'W1', 0.0, 35.0, 10.0, 90.0, 0.0),
        Candidate(2, 'S1', 'T2', 'W2', 0.0, 35.0, 10.0, 90.0, 0.0),
    ]
    return Instance('small-case', 'small', 0, 'handwritten', 40.0, 1.0,
                    6_378_137.0, 3.986004418e14, 7.292115e-5, 0.0,
                    5.0, 30.0, 0.0, [satellite], [first, second], windows)


def run_checks():
    instance = small_instance()
    schedule = solve_greedy(PlanningProblem(instance))
    report = validate_schedule(instance, schedule)
    assert report.valid and report.selected_profit == 14.0
    assert sorted(schedule.start_times_s.values()) == [0.0, 10.0 - TIME_TOLERANCE_S]
    too_early = Schedule([1, 2], 'handwritten',
                         start_times_s={1: 0.0, 2: 10.0 - 2 * TIME_TOLERANCE_S})
    assert not validate_schedule(instance, too_early).valid

    conflict = Schedule([1, 2], 'handwritten', start_times_s={1: 0.0, 2: 0.0})
    assert not validate_schedule(instance, conflict).valid
    bad_time = Schedule([1], 'handwritten', start_times_s={1: float('nan')})
    assert not validate_schedule(instance, bad_time).valid

    restricted = replace(instance, candidates=instance.candidates[:1],
                         forbidden_windows={'S1': [(0.0, 12.0)]},
                         environment_config={'enable_forbidden_windows': True})
    start = find_earliest_feasible_start(restricted, [], {}, 1)
    assert start == 12.0 - TIME_TOLERANCE_S
    assert validate_schedule(restricted, Schedule([1], 'handwritten',
                                                 start_times_s={1: start})).valid
    assert not validate_schedule(restricted, Schedule([1], 'handwritten',
        start_times_s={1: 12.0 - 2 * TIME_TOLERANCE_S})).valid

    print('Small cases passed: scheduling, conflicts, invalid times, forbidden windows.')


if __name__ == '__main__':
    raise SystemExit('Use python -m eos check-small-cases')
