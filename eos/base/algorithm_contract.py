"""Lightweight declarations shared by algorithm plugins and their discovery."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Tuple


@dataclass(frozen=True)
class ParamSpec:
    """Describe one configuration field and its local validation rules."""

    kind: str
    description: str
    nullable: bool = False
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    item_type: Optional[type] = None
    choices: Optional[Tuple[str, ...]] = None
    applies_when: str = "Design workflow runtime"
    exclusive_min: bool = False
    allow_unlimited: bool = False

    def validate(self, name: str, value: Any) -> None:
        """Reject invalid types, non-finite numbers, and out-of-range values."""
        if value is None:
            if self.nullable:
                return
            raise ValueError(f"Configuration field {name} cannot be null")
        types = {"bool": bool, "int": int, "number": (int, float),
                 "string": str, "list": (str, list), "mapping": dict}
        if self.kind not in types:
            raise ValueError(f"Unsupported parameter kind: {self.kind}")
        if (not isinstance(value, types[self.kind])
                or (isinstance(value, bool) and self.kind != "bool")):
            raise ValueError(f"Invalid type for configuration field {name}")
        if self.kind in {"int", "number"}:
            if not math.isfinite(value):
                raise ValueError(f"Configuration field {name} must be finite")
            if self.allow_unlimited and value == -1:
                return
            if self.min_value is not None and (
                value < self.min_value or (self.exclusive_min and value == self.min_value)
            ):
                raise ValueError(f"Configuration field {name} is below its minimum")
            if self.max_value is not None and value > self.max_value:
                raise ValueError(f"Configuration field {name} is above its maximum")
        if self.kind == "list" and isinstance(value, list) and self.item_type is not None:
            if any(type(item) is not self.item_type for item in value):
                raise ValueError(f"Invalid list element type for configuration field {name}")
        if self.choices is not None and value not in self.choices:
            raise ValueError(f"Configuration field {name} must be one of {self.choices}")


@dataclass(frozen=True)
class AlgorithmSpec:
    """Declare an algorithm without importing its search implementation.

    Parameters use public configuration names. A frozen loader receives
    (workflow, artifacts, seed, time_limit_s) and returns a problem solver.
    """

    algorithm_id: str
    label: str
    family: str
    execution: str
    planner: Optional[str] = None
    workflow: Optional[str] = None
    description: str = ''
    algorithm_class: Optional[str] = None
    planner_class: Optional[str] = None
    artifact_kinds: Tuple[str, ...] = ()
    artifact_alternatives: Tuple[Tuple[str, ...], ...] = ()
    config_module: Optional[str] = None
    parameters: Mapping[str, ParamSpec] = field(default_factory=dict)
    planner_parameters: Mapping[str, ParamSpec] = field(default_factory=dict)
    optional_planner_fields: Tuple[str, ...] = ()
    aliases: Tuple[str, ...] = ()
    default_order: Optional[int] = None
    frozen_loader: Optional[str] = None
