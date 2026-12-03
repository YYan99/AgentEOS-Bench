"""EOS-Bench task-local PPO interface using this project's planning kernel."""
from collections import Counter
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class EOSBenchPlanningEnv(gym.Env):
    """Process priority-ordered tasks with compact state and local actions.

    Action zero skips the task; remaining slots hold feasible placements in
    window order. Rewards remain exact project profit increments, including
    zero for skipping. Revisit requirements are delegated to the kernel.
    """
    candidate_feature_names = ("priority", "duration", "remaining_tasks", "load_mean", "load_std")
    action_semantics = "eos_bench_local_raw_v1"

    def __init__(self, problem, *, max_candidates=255, max_tasks=300,
                 max_steps=2049, invalid_action_penalty=-1.0, decision_mode="eos_bench"):
        super().__init__()
        self.problem = problem
        self.max_candidates = int(255 if max_candidates is None else max_candidates)
        self.max_tasks = int(len(problem.snapshot.tasks) if max_tasks is None else max_tasks)
        self.max_steps = int(2049 if max_steps is None else max_steps)
        self.invalid_action_penalty = float(invalid_action_penalty)
        self.decision_mode = decision_mode
        self.observation_space = spaces.Box(-np.inf, np.inf, (5,), np.float32)
        self.action_space = spaces.Discrete(self.max_candidates + 1)
        self._ready = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.problem = (options or {}).get("problem", self.problem)
        self._seed = seed or 0
        self._tasks = sorted(self.problem.snapshot.tasks,
                             key=lambda t: -(t.priority if t.priority is not None else t.profit))
        self._by_task = {t.task_id: [] for t in self._tasks}
        for c in self.problem.candidates():
            self._by_task[c.task_id].append(c)
        for candidates in self._by_task.values():
            candidates.sort(key=lambda c: c.window_start_s)
        self._state = self.problem.initial_state()
        self._profit = self.problem.profit(self._state)
        self._cursor = self._steps = 0
        self._done = False
        self._ready = True
        self._refresh()
        return self._observation(), {}

    def _refresh(self):
        self._choices = [None]
        if self._cursor < len(self._tasks):
            task = self._tasks[self._cursor]
            for candidate in self._by_task[task.task_id]:
                trial = self.problem.place(self._state, candidate.candidate_id)
                if trial.accepted:
                    self._choices.append(trial)
                    if len(self._choices) == self.action_space.n:
                        break

    def _observation(self):
        if self._cursor >= len(self._tasks):
            return np.zeros(5, np.float32)
        task = self._tasks[self._cursor]
        counts = Counter()
        selected = set(self._state.selected_candidate_ids)
        for c in self.problem.candidates():
            if c.candidate_id in selected:
                counts[c.satellite_id] += 1
        loads = [counts[s.satellite_id] for s in self.problem.snapshot.satellites]
        n = max(len(self._tasks), 1)
        return np.asarray([(task.priority if task.priority is not None else task.profit) / 10,
                           task.duration_s / max(self.problem.snapshot.horizon_s, 1),
                           1 - self._cursor / n, np.mean(loads) / n, np.std(loads) / n], np.float32)

    def action_masks(self):
        mask = np.zeros(self.action_space.n, bool)
        mask[:len(self._choices)] = True
        return mask

    def step(self, action):
        if not self._ready or self._done:
            raise gym.error.ResetNeeded("Reset before stepping")
        action = int(action)
        self._steps += 1
        reward = 0.0
        if 0 < action < len(self._choices):
            self._state = self._choices[action].state
            profit = self.problem.profit(self._state)
            reward = profit - self._profit
            self._profit = profit
            task = self._tasks[self._cursor]
            if self.problem.remaining_visits(self._state, task.task_id) <= 0:
                self._cursor += 1
        else:
            if action != 0:
                reward = self.invalid_action_penalty
            self._cursor += 1
        terminated = self._cursor >= len(self._tasks)
        truncated = not terminated and self._steps >= self.max_steps
        self._done = terminated or truncated
        self._refresh()
        return self._observation(), float(reward), terminated, truncated, {"total_profit": self._profit}

    def to_schedule(self, method="ppo"):
        return self.problem.to_schedule(self._state, method=method, seed=self._seed, backend="gymnasium")


def make_ppo_env(problem, **config):
    if config.get("decision_mode") == "eos_bench":
        return EOSBenchPlanningEnv(problem, **config)
    from .env import SatellitePlanningEnv
    return SatellitePlanningEnv(problem, **config)
