"""Generate explicit experiment configurations without running an experiment."""

import json
import sys
from pathlib import Path

import yaml

from eos.base.algorithms import (
    cli_overrides, load_design_config, public_config, validate_full_design_config,
)
from eos.evaluation.protocols import get_protocol
from eos.experiments.common import load_design_base_config


def _recorded_command():
    """Keep invocation arguments while redacting credentials in YAML overrides."""
    command = list(sys.argv)
    for index, value in enumerate(command):
        prefix = '--set=' if value.startswith('--set=') else ''
        if prefix or (index and command[index - 1] == '--set'):
            key, _, raw = value.removeprefix(prefix).partition('=')
            cleaned = public_config({key: yaml.safe_load(raw)})
            command[index] = prefix + key + '=' + json.dumps(cleaned.get(key, '<redacted>'))
    return command


def resolve_design_config(args):
    """Resolve declared layers into a complete, validated configuration."""
    protocol_name = getattr(args, 'protocol', None)
    protocol = get_protocol(protocol_name) if protocol_name else None
    if protocol and protocol.unsupported_reason:
        raise ValueError('Protocol %s currently does not support design-campaign'
                         % protocol.name)
    base = dict(
        top_p=None, presence_penalty=None, frequency_penalty=None,
        test_instances='', output_root='results/design', resume=False,
        design_seeds=[0, 1, 2], benchmark_seeds=[1, 2, 3],
        baselines='greedy,ga,alns,milp', time_limit=60.0,
    )
    base.update(load_design_base_config())
    defaults = dict(protocol.design_budget) if protocol else {}
    if protocol:
        defaults.update(
            protocol=protocol_name,
            design_seeds=list(protocol.default_design_seeds),
            benchmark_seeds=list(protocol.default_benchmark_seeds),
            time_limit=protocol.design_budget.get('online_time_limit_s', 60.0),
        )
    try:
        config = load_design_config(
            args.workflow or (protocol.workflow if protocol else None),
            args.config, cli_overrides(args), defaults, base,
        )
        config.update(config_schema=1, config_command=_recorded_command())
        return validate_full_design_config(public_config(config))
    except ValueError as exc:
        raise ValueError(
            'Cannot resolve base / algorithm / experiment / protocol / CLI layers: %s'
            % exc
        ) from exc


def command_resolve_config(args):
    """Write a new complete JSON configuration for strict execution."""
    config = resolve_design_config(args)
    path = Path(args.resolved_output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(config, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
    print(str(path.resolve()))
    return 0
