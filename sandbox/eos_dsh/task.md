# Satellite scheduling development task

Implement `/workspace/solution.py` with `solve(problem, seed=0)` and evaluate it
on the five supplied training instances. Develop the algorithm yourself using
the supplied environment and feedback. This is a development run, not an EoH
search or a held-out benchmark.

## Objective and environment

Maximize feasible observation profit. Each instance has 300 tasks, three
satellites, and an 86400-second horizon. A candidate is a satellite visibility
window for a task; choose candidates and continuous start times. Observe each
task at most once. The entire observation must fit its window and the task's
release/deadline. Same-satellite observations must have a 10-second gap.
Observation consumes 0.1 Wh and 2 MB per second, with 100 Wh and 2000 MB per
satellite over the whole horizon. Resources do not reset per orbit. Profit is
the task priority and does not depend on start time in these instances.

The read-only historical EOS package contains the authoritative constraints.
The five readable training instances are in `/data/train`. No historical
solutions, validation cases, test cases, or earlier experiment results are
provided.

## Function contract

`problem` is a PlanningProblem object. `problem.snapshot` is an Instance
property, not a method. `problem.snapshot.task_by_id()` returns Task objects
keyed by task_id. Task fields include profit, duration_s, release_s, deadline_s,
energy_wh, and data_mb. `problem.candidates()` returns Candidate objects with
candidate_id, task_id, satellite_id, window_start_s, window_end_s, duration_s.
Candidate identifiers are integers; task and satellite identifiers are strings.

- `problem.initial_state()` returns an empty PlanningState.
- `problem.place(state, candidate_id, start_s=None)` tries an insertion. The
  result has accepted, state, and errors. Use result.state only if accepted.
- `problem.edit(state, remove_ids=(), additions=())` removes candidates and/or
  inserts `(candidate_id, numeric_start_time)` pairs, returning the same result
  shape. It does not mutate the old state. additions cannot contain None times.
- `problem.start_options(state, candidate_id, preferred_start_s=None)` returns
  feasible start-time options.
- `problem.profit(state)` validates a state and returns its profit.
- `problem.remaining_time_s()` returns the remaining execution time. Leave time
  to return the final answer within the 60-second per-instance limit.

Return exactly the following schedule fields:

```python
def solve(problem, seed=0):
    state = problem.initial_state()
    # Construct and improve the schedule.
    return {
        "selected_candidate_ids": list(state.selected_candidate_ids),
        "start_times_s": dict(state.start_times_s),
    }
```

Allowed solver imports: math, random, time, heapq, bisect, collections,
itertools, functools, operator, statistics, copy. Use random.Random(seed) when
randomness is needed. Do not modify the problem data or execution deadline.
Your development shell can inspect the environment, but the submitted solve
function must implement its own algorithm using this contract.

## Evaluate

```bash
/opt/venv/bin/python /opt/experiment/evaluate.py /workspace/solution.py
```

This command executes all five cases with seeds 0 through 4 and a 60-second
limit per case. Allow up to five minutes for the command. It reports each
case's validity, profit, normalized profit, time, and errors. Normalized profit
is profit divided by the total profit of tasks with candidates. Failed runs
score zero. The summary is the mean across all five cases.

Each submission saves a copy of the source and the resulting schedules under
`/workspace/evaluations/`. Read feedback, repair any errors, and leave a working
`solution.py` with a completed evaluation of all five training cases. Report
the measured scores and the output directory. The evaluator, installed EOS
package, and input data are read-only.
