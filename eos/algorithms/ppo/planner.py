"""Adapt frozen PPO inference to the project's shared Planner contract."""

from dataclasses import replace
import math
import time

from eos.base.algorithms import planner_config
from eos.base.models import SolveOptions


class PPOPlanner:
    """Load a trained policy and produce a standard, independently scored Schedule."""

    name = "ppo"

    def solve(self, problem, options: SolveOptions):
        started = time.perf_counter()
        config = planner_config(self.name, options.config)
        model_path = config.get("model_path")
        if not isinstance(model_path, str) or not model_path.strip():
            raise ValueError("PPO evaluation requires model_path; train a model with eos train-ppo first")
        if not math.isfinite(options.time_limit_s) or (options.time_limit_s < 0 and options.time_limit_s != -1):
            raise ValueError("PPO time_limit_s must be nonnegative, or -1 for no deadline")
        deadline = float("inf") if options.time_limit_s == -1 else started + options.time_limit_s

        # Discovery and other planners remain usable without Gymnasium/PyTorch.
        from eos.adapters.gym.eos_bench import make_ppo_env
        from eos.algorithms.ppo.ppo import PPOAgent

        checkpoint = PPOAgent.read_checkpoint(model_path)
        metadata = checkpoint.get("metadata", {})
        environment_config = metadata.get("environment")
        required_environment_fields = {"max_candidates", "max_tasks", "max_steps", "invalid_action_penalty"}
        if (not isinstance(environment_config, dict)
                or not required_environment_fields <= environment_config.keys()
                or environment_config.keys() - required_environment_fields - {"decision_mode"}):
            raise ValueError("PPO checkpoint is missing its satellite environment configuration")
        # Legacy checkpoints omit decision_mode and retain the global default.
        # New checkpoints restore the training mode without a benchmark override.
        env = make_ppo_env(problem, **environment_config)
        if metadata.get("candidate_feature_names") != list(env.candidate_feature_names):
            raise ValueError("PPO checkpoint feature layout mismatch")
        try:
            agent = PPOAgent.from_checkpoint(checkpoint, env, seed=options.seed, device=config["device"])
            observation, _ = env.reset(seed=options.seed)
            status = "ok"
            while True:
                # This is a cooperative deadline between Gym decisions. A
                # single core feasibility check cannot be interrupted here.
                if time.perf_counter() >= deadline:
                    status = "time_limit"
                    break
                action = agent.predict(observation, env.action_masks(),
                                       deterministic=config["deterministic"])
                observation, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    if truncated:
                        status = "truncated"
                    break
            return replace(env.to_schedule(method=self.name), status=status, backend="pytorch")
        finally:
            env.close()
