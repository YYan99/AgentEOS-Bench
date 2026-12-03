"""Algorithm-owned configuration normalization and constraints."""

import warnings


def normalize_config(config):
    """Discard the retired elite-size setting with an explicit warning."""
    if 'elite_size' not in config:
        return config
    warnings.warn('elite_size does not participate in parent selection and was removed',
                  UserWarning, stacklevel=3)
    result = dict(config)
    result.pop('elite_size')
    return result


def validate_config(config):
    """Validate algorithm-specific relationships after field validation."""
    if config.get('eoh_parent_count', 2) > config.get('population_size', 8):
        raise ValueError('E1/E2 parent count cannot exceed population size')
    if config.get('eoh_offspring_per_generation', 4) % 4:
        raise ValueError('EOH offspring per generation must be a multiple of four')
