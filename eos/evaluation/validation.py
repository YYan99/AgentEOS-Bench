"""Reuse parent-process validation without accepting evidence from candidate code."""

from copy import deepcopy
from dataclasses import dataclass

from eos.base.models import Schedule, ValidationResult


def _instance_key(instance):
    # Include all constraint/profit inputs, including mutable configuration values.
    return (tuple(instance.candidates), tuple(instance.tasks), tuple(instance.satellites),
            instance.preparation_s, deepcopy(instance.environment_config),
            deepcopy(instance.forbidden_windows))


def _schedule_key(schedule):
    # Keep types: replacing an integer ID with True must invalidate the receipt.
    return (type(schedule.selected_candidate_ids),
            tuple((type(item), item) for item in schedule.selected_candidate_ids),
            type(schedule.start_times_s),
            tuple((type(key), key, type(value), value)
                  for key, value in schedule.start_times_s.items()))


@dataclass(frozen=True)
class _Receipt:
    instance: object
    instance_key: tuple
    schedule_key: tuple
    report: ValidationResult


def retain_validation(instance, schedule: Schedule, report: ValidationResult):
    """Attach host evidence outside dataclass fields and serialized schedule payloads."""
    object.__setattr__(schedule, '_evaluation_validation', _Receipt(
        instance, _instance_key(instance), _schedule_key(schedule), deepcopy(report)))
    return schedule


def retained_validation(instance, schedule: Schedule):
    """Return a copy only while the validated instance and schedule are unchanged."""
    receipt = getattr(schedule, '_evaluation_validation', None)
    if not isinstance(receipt, _Receipt) or receipt.instance is not instance:
        return None
    try:
        if (receipt.instance_key == _instance_key(instance)
                and receipt.schedule_key == _schedule_key(schedule)):
            return deepcopy(receipt.report)
    except (TypeError, AttributeError, ValueError):
        pass
    return None
