"""Register PPO without importing its optional training dependencies."""

from importlib import import_module

from eos.base.algorithm_contract import AlgorithmSpec, ParamSpec


_EXPORTS = {"PPOAgent": "ppo", "PPOConfig": "ppo", "PPOPlanner": "planner"}
__all__ = list(_EXPORTS)


def __getattr__(name):
    """Load PyTorch only when a caller actually requests the learning agent."""
    if name not in _EXPORTS:
        raise AttributeError(f"Module {__name__} has no attribute {name}")
    value = getattr(import_module("." + _EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


ALGORITHM = AlgorithmSpec(
    algorithm_id="ppo",
    label="PPO",
    family="reinforcement_learning",
    execution="planner",
    planner="ppo",
    planner_class="PPOPlanner",
    description="Build a schedule through Gym using a trained, masked PPO policy.",
    # There is no default_order: default comparisons must also work before a
    # model has been trained. Select PPO explicitly and supply its checkpoint.
    planner_parameters={
        "model_path": ParamSpec("string", "Path to a trained PPO checkpoint",
                                applies_when="PPO evaluation"),
        "device": ParamSpec("string", "PyTorch device, such as cpu or cuda:0",
                            applies_when="PPO evaluation"),
        "deterministic": ParamSpec("bool", "Choose the highest-probability valid action",
                                   applies_when="PPO evaluation"),
    },
    optional_planner_fields=("device", "deterministic"),
)
