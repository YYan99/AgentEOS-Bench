"""Evaluate a submitted solve function on the five historical training cases."""

import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

from eos.evaluation.evaluator import normalized_profit
from eos.base.models import load_instance
from eos.environment.planning.rules import validate_schedule
from eos.evaluation.execution import run_algorithm_source


def main():
    """Save the submitted source, schedules, and independently computed scores."""
    config = yaml.safe_load(Path(__file__).with_name("experiment.yaml").read_text())
    source = Path(sys.argv[1]).read_text(encoding="utf-8")
    destination = Path(config["output_dir"]) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination.mkdir(parents=True)
    (destination / "solution.py").write_text(source, encoding="utf-8")
    rows = []
    for index, path in enumerate(config["training_instances"]):
        if len(sys.argv) > 2 and not path.endswith(sys.argv[2]):
            continue
        instance = load_instance(path)
        seed = config["seeds"][index]
        run = run_algorithm_source(source, instance, seed=seed, timeout_s=config["time_limit_s"])
        profit = 0.0
        if run.valid:
            profit = validate_schedule(instance, run.schedule).selected_profit
        row = {
            "instance_id": instance.instance_id,
            "seed": seed,
            "valid": run.valid,
            "profit": profit,
            "normalized_profit": normalized_profit(instance, profit),
            "runtime_s": run.runtime_s,
            "timed_out": run.timed_out,
            "errors": list(run.errors),
            "schedule": asdict(run.schedule) if run.schedule else None,
        }
        rows.append(row)
        print(json.dumps({key: value for key, value in row.items() if key != "schedule"}), flush=True)
    result = {
        "time_limit_s": config["time_limit_s"],
        "mean_profit": sum(row["profit"] for row in rows) / len(rows),
        "mean_normalized_profit": sum(row["normalized_profit"] for row in rows) / len(rows),
        "legality_rate": sum(row["valid"] for row in rows) / len(rows),
        "instances": rows,
    }
    (destination / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({**{k: v for k, v in result.items() if k != "instances"}, "saved_to": str(destination)}), flush=True)


if __name__ == "__main__":
    main()


