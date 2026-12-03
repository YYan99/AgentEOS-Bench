"""Shared configuration checks for command-line experiments."""

import math

from eos.configuration import load_config_mapping


def load_experiment(path, required, optional=()):
    """Read a complete experiment file, rejecting missing and unknown fields."""
    config = load_config_mapping(path)
    missing = set(required) - config.keys()
    unknown = config.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError('Invalid experiment configuration; missing: %s; unknown: %s'
                         % (', '.join(sorted(missing)), ', '.join(sorted(unknown))))
    return config


def apply_overrides(config, args, fields):
    """Apply only explicitly supplied CLI values, including false and zero."""
    config = dict(config)
    for argument, field in fields.items():
        value = getattr(args, argument, None)
        if value is not None:
            config[field] = value
    return config


def text_list(value, field, allow_empty=False):
    """Accept a YAML list or comma-separated command-line text."""
    if isinstance(value, str):
        value = [item.strip() for item in value.split(',') if item.strip()]
    if (not isinstance(value, list) or (not value and not allow_empty)
            or any(not isinstance(item, str) or not item.strip() for item in value)):
        raise ValueError('%s must be a %slist of nonempty strings'
                         % (field, '' if allow_empty else 'nonempty '))
    return value


def seed_list(value):
    if isinstance(value, str):
        value = [int(item.strip()) for item in value.split(',') if item.strip()]
    if (not isinstance(value, list) or not value
            or any(type(item) is not int for item in value)
            or len(set(value)) != len(value)):
        raise ValueError('seeds must be a nonempty list of unique integers')
    return value


def positive_number(value, field):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError('%s must be a positive finite number' % field)
    return value


def path_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('%s must be a nonempty path' % field)
    return value
