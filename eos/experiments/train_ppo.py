"""Train PPO on frozen instances, selecting checkpoints on a separate split."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from eos.adapters.gym.eos_bench import make_ppo_env as SatellitePlanningEnv
from eos.algorithms.ppo import PPOAgent, PPOConfig
from eos.base.models import assert_disjoint_instance_splits, instance_config_hash, load_instance
from eos.base.tracking import write_run_result
from eos.environment.planning.problem import PlanningProblem
from eos.environment.planning.rules import validate_schedule
from eos.experiments.common import _write_json
from eos.experiments.configuration import apply_overrides, load_experiment, path_text, text_list


def _validate_policy(agent, problems, environment_config, seed):
    """Score greedily in a separate env without touching the training episode.

    The scheduling core scores each resulting schedule independently. Summing
    rewards alone would not be an independent check of feasibility or profit.
    """
    records = []
    env = SatellitePlanningEnv(problems[0], **environment_config)
    try:
        for problem in problems:
            deadline = time.perf_counter() + 60 if environment_config.get("decision_mode") == "eos_bench" else float("inf")
            observation, _ = env.reset(seed=seed, options={"problem": problem})
            while time.perf_counter() < deadline:
                action = agent.predict(observation, env.action_masks(), deterministic=True)
                observation, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    break
            report = validate_schedule(problem.snapshot, env.to_schedule(method="ppo"))
            if not report.valid:
                raise ValueError("PPO validation produced an invalid schedule: " + "; ".join(report.errors))
            records.append(dict(instance_id=problem.snapshot.instance_id,
                                total_profit=float(report.selected_profit)))
    finally:
        env.close()
    return records


def command_train_ppo(args):
    """Resolve a training experiment, save its provenance, and run PPO updates."""
    config = load_experiment(args.config, required={
        "training_instances", "validation_instances", "total_timesteps", "seed",
        "device", "environment", "ppo", "validation_interval_updates", "output_root",
    })
    config = apply_overrides(config, args, {"seed": "seed", "output_root": "output_root"})
    for split in ("training", "validation"):
        field = split + "_instances"
        config[field] = text_list(config[field], field, allow_empty=(split == "validation"))
    for field in ("total_timesteps", "validation_interval_updates"):
        if type(config[field]) is not int or config[field] <= 0:
            raise ValueError(f"{field} must be a positive integer")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(config["device"], str) or not config["device"].strip():
        raise ValueError("device must be a nonempty string")
    if not isinstance(config["ppo"], dict):
        raise ValueError("ppo must be a mapping of PPOConfig fields")
    learning_config = PPOConfig(**config["ppo"])

    splits = {split: [load_instance(path) for path in config[split + "_instances"]]
              for split in ("training", "validation")}
    # Reject both repeated IDs and duplicate content under different IDs.
    assert_disjoint_instance_splits(splits)
    problems = {split: [PlanningProblem(instance) for instance in instances]
                for split, instances in splits.items()}
    all_instances = splits["training"] + splits["validation"]
    environment_config = config["environment"]
    if not isinstance(environment_config, dict) or environment_config.keys() - {
        "max_candidates", "max_tasks", "max_steps", "invalid_action_penalty", "decision_mode",
    }:
        raise ValueError("environment contains unknown fields or is not a mapping")
    environment_config = dict(environment_config)
    # Infer the fixed tensor capacities once, before training. Test instances
    # are deliberately absent here. Set larger capacities explicitly if needed.
    for field, attribute in (("max_candidates", "candidates"), ("max_tasks", "tasks")):
        required = (255 if field == "max_candidates" else 1) if environment_config.get("decision_mode") == "eos_bench" else max(1, max(len(getattr(instance, attribute)) for instance in all_instances))
        if environment_config.get(field) is None:
            environment_config[field] = required
        elif (type(environment_config[field]) is not int
              or environment_config[field] < required):
            raise ValueError(f"{field} must cover all training and validation instances ({required})")
    env = SatellitePlanningEnv(problems["training"][0], **environment_config)
    environment_config = {name: getattr(env, name) for name in (
        "max_candidates", "max_tasks", "max_steps", "invalid_action_penalty", "decision_mode",
    )}
    agent = PPOAgent(env, learning_config, seed=config["seed"], device=config["device"])

    output_root = Path(path_text(config["output_root"], "output_root"))
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError("PPO output_root must be empty; choose a new directory for each run")
    output_root.mkdir(parents=True, exist_ok=True)
    config.update(environment=environment_config, ppo=asdict(learning_config))
    _write_json(str(output_root / "used_config.json"), config)
    metadata = dict(environment=environment_config,
                    candidate_feature_names=list(env.candidate_feature_names),
                    training_seed=config["seed"],
                    instance_splits={split: [dict(
                        path=str(Path(path).resolve()), instance_id=instance.instance_id,
                        sha256=instance_config_hash(instance),
                    ) for path, instance in zip(config[split + "_instances"], instances)]
                        for split, instances in splits.items()})
    _write_json(str(output_root / "metadata.json"), metadata)

    started = time.perf_counter()
    best_validation_profit = None
    validation_runs = 0

    def select_training_instance(rng):
        index = int(rng.integers(len(problems["training"])))
        return {"problem": problems["training"][index]}

    def record_update(current_agent, metrics):
        nonlocal best_validation_profit, validation_runs
        final_update = metrics["training_steps"] >= config["total_timesteps"]
        validate_now = (metrics["update"] % config["validation_interval_updates"] == 0
                        or final_update)
        if problems["validation"] and validate_now:
            records = _validate_policy(current_agent, problems["validation"],
                                       environment_config, config["seed"])
            validation_runs += len(records)
            mean_profit = float(np.mean([record["total_profit"] for record in records]))
            metrics.update(validation=records, validation_mean_profit=mean_profit)
            if best_validation_profit is None or mean_profit > best_validation_profit:
                best_validation_profit = mean_profit
                current_agent.save(output_root / "best.pt", metadata=metadata)
        metrics["elapsed_s"] = time.perf_counter() - started
        with (output_root / "training.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics, allow_nan=False) + "\n")
        print(json.dumps(metrics, allow_nan=False), flush=True)

    try:
        history = agent.learn(env, config["total_timesteps"],
                              reset_options_factory=select_training_instance,
                              on_update=record_update)
        agent.save(output_root / "last.pt", metadata=metadata)
        selected_model = "best.pt" if problems["validation"] else "last.pt"
        write_run_result(
            str(output_root), kind="training", protocol="ppo", algorithm="ppo",
            status="complete", seed=config["seed"],
            artifacts={"model": selected_model, "last_model": "last.pt",
                       "config": "used_config.json", "metadata": "metadata.json",
                       "training_log": "training.jsonl"},
            metrics={"training_steps": agent.training_steps, "updates": len(history),
                     "best_validation_profit": best_validation_profit,
                     "validation_instance_executions": validation_runs},
            # The shared cost schema uses design_time_s for offline algorithm
            # preparation. Benchmark solve_time_s measures frozen inference.
            cost={"design_time_s": time.perf_counter() - started, "llm_calls": 0},
        )
        print(json.dumps({"model_path": str(output_root / selected_model),
                          "training_steps": agent.training_steps}, indent=2))
    except (Exception, KeyboardInterrupt) as exc:
        write_run_result(
            str(output_root), kind="training", protocol="ppo", algorithm="ppo",
            status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            seed=config["seed"], error={"type": type(exc).__name__, "message": str(exc)},
            metrics={"training_steps": agent.training_steps},
            cost={"design_time_s": time.perf_counter() - started, "llm_calls": 0},
        )
        raise
    finally:
        env.close()
