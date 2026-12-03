"""Expose satellite planning through the Gymnasium reinforcement learning API.

An episode builds one schedule. The agent chooses an observation candidate;
``PlanningProblem`` places it at the earliest feasible time and checks all
scheduling constraints. The default mode lets the agent choose any candidate
or STOP. An optional mode considers tasks in descending profit order and lets
the agent choose a candidate for the current task or SKIP that task.

This module owns the RL interface, not the scheduling rules or the learning
algorithm. PPO, DQN, or a custom agent can use the same observations and actions.
Gymnasium remains optional for users who only run the other project algorithms.
"""

from __future__ import annotations

from numbers import Integral
from typing import Any

import numpy as np

from ...base.models import Schedule
from ...environment.planning.problem import PlanningProblem

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # Other algorithms can still be imported without Gymnasium.
    gym = None
    spaces = None


_EnvBase = gym.Env if gym is not None else object

# Every row describes the candidate at the corresponding action index. Keep
# these names next to the encoding below so policy authors can inspect columns
# without relying on unexplained numeric offsets.
CANDIDATE_FEATURE_NAMES = (
    "profit",
    "duration_s",
    "window_start_fraction",
    "window_end_fraction",
    "window_slack_s",
    "deadline_slack_s",
    "task_index",
    "satellite_index",
    "orbit_index",
    "energy_wh",
    "data_mb",
    "energy_capacity_wh",
    "storage_capacity_mb",
    "earliest_start_s",
    "scheduled_start_s",
    "marginal_profit",
)


def _positive_integer(name: str, value: int) -> int:
    """Reject fractional counts and booleans instead of silently rounding them."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


class SatellitePlanningEnv(_EnvBase):
    """Build schedules with a fixed-size, discrete candidate-selection interface.

    Args:
        problem: The planning problem used by the first episode.
        max_steps: Maximum decisions per episode, including rejected actions
            and STOP. Defaults to ``max_candidates + 1``.
        max_candidates: Number of candidate slots. Defaults to the initial
            candidate count, with at least one slot for an empty problem.
        max_tasks: Number of task slots, inferred like ``max_candidates``.
        invalid_action_penalty: Finite, nonpositive reward for an unavailable
            action. Successful actions receive the actual profit increment.
        decision_mode: ``global`` preserves unrestricted candidate selection.
            ``profit_ordered`` processes tasks in descending base profit order,
            with original task order breaking ties. Only the current task's
            feasible candidates are available. Tasks without feasible candidates
            are advanced automatically, without consuming a decision or reward.

    Action contract:
        Actions ``0 .. max_candidates - 1`` index the current candidate list;
        they are NOT candidate IDs. The final slot, ``control_action``, means
        STOP in global mode and SKIP CURRENT TASK in profit-ordered mode. Both
        controls have zero reward. ``stop_action`` and ``skip_action`` are
        readable aliases for this same fixed slot. Padding,
        selected candidates, and infeasible candidates are masked out. Integer
        actions outside the space also receive the invalid-action penalty.
        Non-integer actions raise ValueError without consuming a step.

        Candidate rows and both tensor spaces stay identical between modes.
        In profit-ordered mode, the nonzero candidate mask identifies the active
        task; its ID is also returned in info. A successful visit keeps the same
        task active while it has feasible required revisits. SKIP abandons its
        remaining visits for this episode. Step enforces the ordering even when
        an agent ignores the mask. No global STOP is offered in this mode.

    Observation contract:
        ``candidate_features`` has shape ``(max_candidates, 16)``. Column names
        are available as ``candidate_feature_names``. Times are in seconds,
        except the two window fractions, which are relative to the horizon.
        Profit and resource quantities retain their original units. Policies
        can apply their own normalization without changing environment rewards.

        ``candidate_present`` and ``task_present`` distinguish real rows from
        zero padding. ``candidate_mask`` marks actions allowed by feasibility
        AND the selected decision mode;
        ``selected_mask`` marks already scheduled candidates. Task visit arrays
        use the core's effective visit limit, including single-observation mode.
        ``steps_remaining`` and ``total_profit`` are one-element arrays.

        Task and satellite indices refer to the ID tuples in reset's ``info``.
        A start time of -1 means unavailable or not scheduled. Capacity -1
        means the corresponding resource constraint is disabled or unlimited;
        missing task consumption is zero. Orbit -1 means the index is absent.
        Padded rows are zero and must be interpreted with the presence masks.

        These are compact policy features, not a full serialization of every
        constraint. Resource columns describe demand and capacity, not guessed
        remaining budgets: the core also accounts for maneuvers and orbit resets.

    Episode contract:
        Call reset before the first step and after either end flag is true.
        Global STOP or exhaustion of available candidates sets ``terminated``.
        Profit-ordered episodes finish after all tasks are handled or skipped.
        Hitting
        only the step budget sets ``truncated`` so a learning algorithm can
        bootstrap from the final observation. No further steps are accepted.

        Use ``reset(options={"problem": another_problem})`` to change instances.
        Both spaces remain unchanged. Set capacities for the whole dataset at
        construction; oversized instances raise rather than dropping candidates.
        Treat each problem snapshot as read-only throughout an episode.

    Example:
        env = SatellitePlanningEnv(problem, max_candidates=500, max_tasks=100)
        observation, info = env.reset(seed=7)
        while True:
            # Replace this random policy with any compatible learning agent.
            action = env.np_random.choice(np.flatnonzero(env.action_masks()))
            observation, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        schedule = env.to_schedule(method="random_policy")
    """

    metadata = {"render_modes": []}
    candidate_feature_names = CANDIDATE_FEATURE_NAMES

    def __init__(
        self,
        problem: PlanningProblem,
        max_steps: int | None = None,
        *,
        max_candidates: int | None = None,
        max_tasks: int | None = None,
        invalid_action_penalty: float = -1.0,
        decision_mode: str = "global",
    ) -> None:
        if gym is None:
            raise RuntimeError(
                'Gymnasium is required. Install the optional dependency with '
                'python -m pip install -e ".[gym]"'
            )
        super().__init__()
        if not isinstance(problem, PlanningProblem):
            raise TypeError("problem must be a PlanningProblem")
        if not isinstance(decision_mode, str) or decision_mode not in {"global", "profit_ordered"}:
            raise ValueError("decision_mode must be 'global' or 'profit_ordered'")
        self.decision_mode = decision_mode
        # A policy must not confuse two equally shaped spaces whose last action
        # has different meanings. None preserves the original checkpoint contract.
        self.action_semantics = (None if decision_mode == "global" else
                                 "profit_ordered_candidate_or_skip_v1")

        self.max_candidates = _positive_integer(
            "max_candidates",
            max(1, len(problem.candidates())) if max_candidates is None else max_candidates,
        )
        self.max_tasks = _positive_integer(
            "max_tasks",
            max(1, len(problem.snapshot.tasks)) if max_tasks is None else max_tasks,
        )
        self.max_steps = _positive_integer(
            "max_steps", self.max_candidates + 1 if max_steps is None else max_steps,
        )
        self.invalid_action_penalty = float(invalid_action_penalty)
        if not np.isfinite(self.invalid_action_penalty) or self.invalid_action_penalty > 0:
            raise ValueError("invalid_action_penalty must be finite and nonpositive")

        # Spaces describe tensor shapes for the entire lifetime of the model.
        # They must not be rebuilt when reset switches to a smaller instance.
        self.control_action = self.max_candidates
        self.stop_action = self.control_action
        self.skip_action = self.control_action
        self.action_space = spaces.Discrete(self.max_candidates + 1)
        self.observation_space = spaces.Dict({
            "candidate_features": spaces.Box(
                -np.inf, np.inf,
                shape=(self.max_candidates, len(CANDIDATE_FEATURE_NAMES)),
                dtype=np.float32,
            ),
            "candidate_present": spaces.MultiBinary(self.max_candidates),
            "candidate_mask": spaces.MultiBinary(self.max_candidates),
            "selected_mask": spaces.MultiBinary(self.max_candidates),
            "task_present": spaces.MultiBinary(self.max_tasks),
            # Visit requirements may differ between instances. An unbounded
            # integer Box avoids rebuilding spaces for each revisit count.
            "task_visit_counts": spaces.Box(0, np.inf, (self.max_tasks,), np.int64),
            "remaining_visit_counts": spaces.Box(0, np.inf, (self.max_tasks,), np.int64),
            "steps_remaining": spaces.Box(0, self.max_steps, (1,), np.int64),
            "total_profit": spaces.Box(-np.inf, np.inf, (1,), np.float32),
        })
        self._bind_problem(problem)
        self._observation_cache: dict[str, np.ndarray] | None = None
        self._episode_done = False
        self._episode_seed = 0

    def _bind_problem(self, problem: PlanningProblem) -> None:
        """Check the new instance before replacing the current action mapping."""
        if not isinstance(problem, PlanningProblem):
            raise TypeError("problem must be a PlanningProblem")
        candidates = tuple(problem.candidates())
        tasks = tuple(problem.snapshot.tasks)
        satellites = tuple(problem.snapshot.satellites)
        if len(candidates) > self.max_candidates or len(tasks) > self.max_tasks:
            raise ValueError(
                f"Instance needs {len(candidates)} candidate slots and {len(tasks)} task slots; "
                f"capacities are {self.max_candidates} and {self.max_tasks}"
            )

        candidate_ids = tuple(item.candidate_id for item in candidates)
        task_ids = tuple(item.task_id for item in tasks)
        satellite_ids = tuple(item.satellite_id for item in satellites)
        for name, ids in (("candidate", candidate_ids), ("task", task_ids),
                          ("satellite", satellite_ids)):
            if len(set(ids)) != len(ids):
                raise ValueError(f"Instance contains duplicate {name} IDs")
        task_indices = {task_id: index for index, task_id in enumerate(task_ids)}
        satellite_indices = {sat_id: index for index, sat_id in enumerate(satellite_ids)}
        for candidate in candidates:
            if candidate.task_id not in task_indices or candidate.satellite_id not in satellite_indices:
                raise ValueError(f"Candidate {candidate.candidate_id} references an unknown task or satellite")

        self.problem = problem
        self._candidates = candidates
        self._candidate_ids = candidate_ids
        self._task_ids = task_ids
        self._satellite_ids = satellite_ids
        self._tasks = {task.task_id: task for task in tasks}
        self._satellites = {sat.satellite_id: sat for sat in satellites}
        self._task_indices = task_indices
        self._satellite_indices = satellite_indices
        # Python's stable sort keeps the snapshot order for equal profits.
        # Sorting task IDs, rather than candidates, preserves action-row indices.
        self._task_order = tuple(task.task_id for task in sorted(tasks, key=lambda task: -task.profit))
        self._task_candidate_rows = {task_id: [] for task_id in task_ids}
        for index, candidate in enumerate(candidates):
            self._task_candidate_rows[candidate.task_id].append(index)
        self._task_cursor = 0

    @property
    def current_task_id(self) -> str | None:
        """Identify the ordered mode's active task, or None after exhaustion."""
        if self.decision_mode == "global" or self._task_cursor >= len(self._task_order):
            return None
        return self._task_order[self._task_cursor]

    def _ordered_candidate_mask(self, feasible_mask: np.ndarray) -> np.ndarray:
        """Advance past impossible/completed tasks, then expose one task only.

        The core already applied visit limits and scheduling constraints to
        feasible_mask. Reusing that result avoids inventing a second feasibility
        rule. Automatic advances have no choices to learn and produce no reward.
        """
        allowed = np.zeros_like(feasible_mask)
        while self.current_task_id is not None:
            rows = self._task_candidate_rows[self.current_task_id]
            if feasible_mask[rows].any():
                allowed[rows] = feasible_mask[rows]
                break
            self._task_cursor += 1
        return allowed

    def reset(
        self, *, seed: int | None = None, options: dict | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Start an empty schedule, optionally using another instance that fits."""
        options = {} if options is None else options
        if set(options) - {"problem"}:
            raise ValueError("reset options only supports the 'problem' key")
        self._bind_problem(options.get("problem", self.problem))
        self._observation_cache = None
        # Gymnasium creates np_random here. The environment itself is
        # deterministic; an agent or instance sampler may use this generator.
        super().reset(seed=seed)
        if seed is not None:
            self._episode_seed = int(seed)
        self._state = self.problem.initial_state()
        self._steps = 0
        self._episode_done = False
        self._total_profit = self.problem.profit(self._state)
        self._refresh_observation()
        info = self._info("reset")
        info.update(candidate_ids=self._candidate_ids, task_ids=self._task_ids,
                    satellite_ids=self._satellite_ids)
        if self.decision_mode == "profit_ordered":
            info["task_order"] = self._task_order
        return self._observation(), info

    def _resource_capacity(self, satellite, resource: str) -> float:
        """Expose configured limits; leave resource accounting to the core."""
        config = self.problem.snapshot.environment_config
        if not config.get(f"enable_{resource}_constraints", False):
            return -1.0
        field = "energy_capacity_wh" if resource == "energy" else "storage_capacity_mb"
        value = getattr(satellite, field)
        if value is None:
            value = config.get(field, float("inf"))
        return float(value) if np.isfinite(value) else -1.0

    def _refresh_observation(self) -> None:
        """Build features and masks once for the current planning state.

        ``place`` returns a trial state without changing the current state. It
        lets us obtain feasibility, actual start time, and profit from the same
        rules used by step, including user-supplied validation overrides.
        We keep arrays, not all trial schedules, to avoid quadratic storage.
        """
        features = np.zeros((self.max_candidates, len(CANDIDATE_FEATURE_NAMES)), np.float32)
        candidate_present = np.zeros(self.max_candidates, np.int8)
        candidate_mask = np.zeros(self.max_candidates, np.int8)
        selected_mask = np.zeros(self.max_candidates, np.int8)
        task_present = np.zeros(self.max_tasks, np.int8)
        visit_counts = np.zeros(self.max_tasks, np.int64)
        remaining_counts = np.zeros(self.max_tasks, np.int64)
        selected = set(self._state.selected_candidate_ids)
        visits = self.problem.task_visit_counts(self._state.selected_candidate_ids)

        for index, task_id in enumerate(self._task_ids):
            task_present[index] = 1
            visit_counts[index] = visits.get(task_id, 0)
            remaining_counts[index] = self.problem.remaining_visits(self._state, task_id)

        for index, candidate in enumerate(self._candidates):
            candidate_id = candidate.candidate_id
            task = self._tasks[candidate.task_id]
            satellite = self._satellites[candidate.satellite_id]
            base = self.problem.candidate_features(self._state, candidate_id)
            candidate_present[index] = 1
            selected_mask[index] = int(candidate_id in selected)
            earliest_start = -1.0
            marginal_profit = 0.0

            if candidate_id not in selected:
                trial = self.problem.place(self._state, candidate_id)
                if trial.accepted:
                    candidate_mask[index] = 1
                    earliest_start = float(trial.start_s)
                    # Placement already validated this trial. Reuse that
                    # report, with a fallback for custom PlanningProblem code.
                    profit = (trial.validation.selected_profit if trial.validation is not None
                              else self.problem.profit(trial.state))
                    marginal_profit = float(profit) - self._total_profit

            row = {
                "profit": base["profit"],
                "duration_s": float(task.duration_s),
                "window_start_fraction": base["window_start_fraction"],
                "window_end_fraction": base["window_end_fraction"],
                "window_slack_s": base["window_slack_s"],
                "deadline_slack_s": base["deadline_slack_s"],
                "task_index": self._task_indices[candidate.task_id],
                "satellite_index": self._satellite_indices[candidate.satellite_id],
                "orbit_index": -1 if candidate.orbit_index is None else candidate.orbit_index,
                "energy_wh": 0.0 if task.energy_wh is None else task.energy_wh,
                "data_mb": 0.0 if task.data_mb is None else task.data_mb,
                "energy_capacity_wh": self._resource_capacity(satellite, "energy"),
                "storage_capacity_mb": self._resource_capacity(satellite, "storage"),
                "earliest_start_s": earliest_start,
                "scheduled_start_s": self._state.start_times_s.get(candidate_id, -1.0),
                "marginal_profit": marginal_profit,
            }
            features[index] = [row[name] for name in CANDIDATE_FEATURE_NAMES]

        if not np.isfinite(features).all() or not np.isfinite(np.float32(self._total_profit)):
            raise ValueError("Instance features and schedule profit must be finite float32 values")
        if self.decision_mode == "profit_ordered":
            candidate_mask = self._ordered_candidate_mask(candidate_mask)
        self._observation_cache = {
            "candidate_features": features,
            "candidate_present": candidate_present,
            "candidate_mask": candidate_mask,
            "selected_mask": selected_mask,
            "task_present": task_present,
            "task_visit_counts": visit_counts,
            "remaining_visit_counts": remaining_counts,
        }

    def _require_reset(self) -> None:
        """Report lifecycle mistakes before reading an uninitialized schedule."""
        if self._observation_cache is None:
            raise gym.error.ResetNeeded("Call reset() before using the environment")

    def _observation(self) -> dict[str, np.ndarray]:
        """Return independent arrays so caller edits cannot change future masks."""
        self._require_reset()
        observation = {name: values.copy() for name, values in self._observation_cache.items()}
        observation["steps_remaining"] = np.asarray([self.max_steps - self._steps], np.int64)
        observation["total_profit"] = np.asarray([self._total_profit], np.float32)
        return observation

    def action_masks(self) -> np.ndarray:
        """Return one boolean per action, with True meaning available.

        This is an extension to Gymnasium, also understood by MaskablePPO.
        Agents must actually apply the mask when choosing actions. The control
        action, STOP or SKIP, is always included, even for an empty problem.
        """
        self._require_reset()
        return np.concatenate((self._observation_cache["candidate_mask"].astype(bool), [True]))

    def _info(self, reason: str) -> dict[str, Any]:
        """Keep diagnostic values separate from the numeric policy observation."""
        info = {
            "instance_id": self.problem.snapshot.instance_id,
            "reason": reason,
            "action_mask": self.action_masks(),
            "total_profit": self._total_profit,
            "steps": self._steps,
            "selected_count": len(self._state.selected_candidate_ids),
        }
        if self.decision_mode == "profit_ordered":
            info.update(decision_mode=self.decision_mode, current_task_id=self.current_task_id)
        return info

    def step(self, action: int) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Apply one decision and return Gymnasium's five transition values.

        Invalid integer actions consume the step budget but preserve the
        schedule. Their penalty is separate from total_profit, so training
        returns never replace the benchmark's independently validated score.
        """
        self._require_reset()
        if self._episode_done:
            raise gym.error.ResetNeeded("The episode has ended; call reset() before step()")
        # Discrete policies sometimes return a zero-dimensional NumPy array.
        # Accept that form, but never truncate a float such as 1.7 to action 1.
        if isinstance(action, np.ndarray) and action.shape == ():
            action = action.item()
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, Integral):
            raise ValueError("action must be an integer scalar")
        action = int(action)
        self._steps += 1
        reward = self.invalid_action_penalty
        reason = "invalid_action"
        errors = []
        handled_task_id = self.current_task_id

        if action == self.control_action:
            if self.decision_mode == "profit_ordered":
                reward, reason = 0.0, "skip_task"
                if self.current_task_id is not None:
                    self._task_cursor += 1
                self._refresh_observation()
            else:
                reward, reason = 0.0, "stop"
        elif (0 <= action < len(self._candidate_ids)
              and self.decision_mode == "profit_ordered"
              and self._candidates[action].task_id != self.current_task_id):
            # Masks help agents choose correctly; the environment must still
            # enforce the contract when a caller submits an out-of-order action.
            reason = "out_of_turn"
        elif 0 <= action < len(self._candidate_ids):
            # Always check through the core, even if a policy ignored its mask.
            result = self.problem.place(self._state, self._candidate_ids[action])
            if result.accepted:
                new_profit = (result.validation.selected_profit if result.validation is not None
                              else self.problem.profit(result.state))
                reward = float(new_profit) - self._total_profit
                self._state = result.state
                self._total_profit = float(new_profit)
                reason = "placed"
                self._refresh_observation()
            else:
                reason, errors = "infeasible", list(result.errors)

        # Natural termination takes precedence when the last permitted action
        # also completes the schedule. A pure time limit is a truncation.
        no_candidates = not self._observation_cache["candidate_mask"].any()
        stopped = self.decision_mode == "global" and action == self.stop_action
        terminated = bool(stopped or no_candidates)
        truncated = bool(not terminated and self._steps >= self.max_steps)
        self._episode_done = terminated or truncated
        info = self._info(reason)
        if self.decision_mode == "profit_ordered":
            info["handled_task_id"] = handled_task_id
        if errors:
            info["errors"] = errors
        if self._episode_done:
            info["episode_end_reason"] = (
                "stop" if stopped else "step_limit" if truncated else
                "tasks_exhausted" if self.decision_mode == "profit_ordered" else
                "no_feasible_candidates"
            )
        return self._observation(), float(reward), terminated, truncated, info

    def to_schedule(self, method: str = "rl") -> Schedule:
        """Export the current schedule, including after truncation or STOP.

        Export does not end the episode. Evaluation should still validate this
        Schedule independently, just as it does for every other algorithm.
        """
        self._require_reset()
        return self.problem.to_schedule(
            self._state, method=method, seed=self._episode_seed, backend="gymnasium",
        )
