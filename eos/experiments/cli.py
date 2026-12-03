"""The single public command parser and dispatcher for EOS experiments."""

import argparse
import json

from eos.evaluation.protocols import PAPER_PROTOCOLS

from eos.base.algorithms import parse_override, WORKFLOW_FIELDS

from eos.experiments.generate import command_generate, command_scenarios
from eos.experiments.compare import command_algorithms, command_evaluate, command_benchmark
from eos.experiments.resolve_config import command_resolve_config
from eos.experiments.design import command_design, command_design_campaign
from eos.experiments.evaluate_design import command_benchmark_design


class ConfigOverride(argparse.Action):
    """保存显式配置覆盖，使 false、0 和 null 不被默认值吞掉。"""
    def __call__(self, parser, namespace, values, option_string=None):
        try:
            key, value = parse_override(values)
        except ValueError as exc:
            raise argparse.ArgumentError(self, str(exc)) from exc
        overrides = dict(getattr(namespace, 'config_overrides', {}) or {})
        overrides[key] = value
        namespace.config_overrides = overrides
        setattr(namespace, key, value)


def _add_design_arguments(parser):
    """常用参数直接传入，模型、预算及算法细节由配置统一维护。"""
    parser.add_argument('--workflow', choices=tuple(WORKFLOW_FIELDS), default=None)
    parser.add_argument('--config', default=None, help='Experiment configuration file; execution requires complete fields')
    for split in ('training', 'validation', 'test'):
        parser.add_argument('--' + split + '-instances', default=None, help='Comma-separated instance directories')
    parser.add_argument('--output-root', default=None)
    parser.add_argument('--response-dir', default=None, help='Offline response directory; use {seed} for batch runs')
    parser.add_argument('--resume', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--set', action=ConfigOverride, metavar='FIELD=VALUE', help='Override one YAML setting; may be repeated')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='eos', description='Observation satellite task planning and automatic algorithm design platform')
    subparsers = parser.add_subparsers(dest='command', required=True)
    generate_parser = subparsers.add_parser('generate', help='Generate and freeze a satellite scheduling instance')
    generate_parser.add_argument('--scenario', default=None, help='One of the eight built-in scenario names or S1-S8 shorthand; defaults to S1 regional survey')
    generate_parser.add_argument('--config', default=None, help='Complete generation experiment YAML or JSON')
    generate_parser.add_argument('--scenario-config', default=None, help='Detailed environment scenario YAML or JSON; mutually exclusive with --config and --scenario')
    generate_parser.add_argument('--seed', type=int, default=None)
    generate_parser.add_argument('--instance-id', default=None)
    generate_parser.add_argument('--family-id', default=None)
    generate_parser.add_argument('--task-count', type=int, default=None, help='Override scenario default task count')
    generate_parser.add_argument('--num-satellites', type=int, default=None, help='Override scenario default satellite count')
    generate_parser.add_argument('--num-planes', type=int, default=None, help='Override scenario default orbital plane count')
    generate_parser.add_argument('--output-root', default=None)
    generate_parser.set_defaults(function=command_generate)
    scenarios_parser = subparsers.add_parser('scenarios', aliases=['list-scenarios'], help='List the eight built-in scenarios and default scales')
    scenarios_parser.add_argument('--json', action='store_true', help='Output scenario catalog as JSON')
    scenarios_parser.set_defaults(function=command_scenarios)
    algorithms_parser = subparsers.add_parser('algorithms', aliases=['list-algorithms'], help='List project default algorithms and their execution entry points')
    algorithms_parser.add_argument('--json', action='store_true', help='Output algorithm catalog as JSON')
    algorithms_parser.add_argument('--all', action='store_true', help='Include optional planners and design workflows')
    algorithms_parser.add_argument('--parameters', action='store_true', help='List parameter types, meanings, and when they apply')
    algorithms_parser.set_defaults(function=command_algorithms)
    evaluate_parser = subparsers.add_parser('evaluate', help='Run default executable algorithms and write to CSV')
    evaluate_parser.add_argument('--instance', default=None)
    evaluate_parser.add_argument('--methods', default=None)
    evaluate_parser.add_argument('--seed', type=int, default=None)
    evaluate_parser.add_argument('--time-limit', type=float, default=None)
    evaluate_parser.add_argument('--output-root', default=None)
    evaluate_parser.add_argument('--config', default=None, help='Complete experiment YAML or JSON; explicit CLI options override it')
    evaluate_parser.set_defaults(function=command_evaluate)
    benchmark_parser = subparsers.add_parser('benchmark', help='Execute batch evaluation on multiple instances, algorithms, and random seeds')
    benchmark_parser.add_argument('--protocol', default=None)
    benchmark_parser.add_argument('--instances', default=None)
    benchmark_parser.add_argument('--methods', default=None)
    benchmark_seeds = benchmark_parser.add_mutually_exclusive_group()
    benchmark_seeds.add_argument('--seeds', default=None)
    benchmark_parser.add_argument('--time-limit', type=float, default=None)
    benchmark_parser.add_argument('--output-root', default=None)
    benchmark_parser.add_argument('--config', default=None, help='Complete experiment YAML or JSON; explicit CLI options override it')
    benchmark_seeds.add_argument('--seed', type=int, default=None, help='Override the configured seeds with one seed')
    benchmark_parser.set_defaults(function=command_benchmark)
    ppo_parser = subparsers.add_parser('train-ppo', help='Train a masked PPO policy on frozen instances')
    ppo_parser.add_argument('--config', required=True, help='PPO training experiment YAML or JSON')
    ppo_parser.add_argument('--seed', type=int, default=None)
    ppo_parser.add_argument('--output-root', default=None)
    ppo_parser.set_defaults(function=command_train_ppo)
    design_benchmark_parser = subparsers.add_parser('benchmark-design', help='Compare frozen algorithm artifacts with traditional baselines under the same holdout set and random seed')
    design_benchmark_parser.add_argument('--design-root', default=None)
    design_benchmark_parser.add_argument('--test-instances', default=None)
    design_benchmark_parser.add_argument('--baselines', default=None)
    design_benchmark_seeds = design_benchmark_parser.add_mutually_exclusive_group()
    design_benchmark_seeds.add_argument('--seeds', default=None)
    design_benchmark_parser.add_argument('--time-limit', type=float, default=None)
    design_benchmark_parser.add_argument('--evaluate-design-instances', action=argparse.BooleanOptionalAction, default=None)
    design_benchmark_parser.add_argument('--frozen-time-limit-s', type=float, default=None)
    design_benchmark_parser.add_argument('--output-root', default=None)
    design_benchmark_parser.add_argument('--config', default=None, help='Complete experiment YAML or JSON; explicit CLI options override it')
    design_benchmark_seeds.add_argument('--seed', type=int, default=None, help='Override the configured seeds with one seed')
    design_benchmark_parser.set_defaults(function=command_benchmark_design)
    for batch_parser in (evaluate_parser, benchmark_parser, design_benchmark_parser):
        batch_parser.add_argument('--workers', type=int, default=None,
                            help='Maximum concurrent instance/seed groups; default: 1')
        batch_parser.add_argument('--cpu-groups', type=json.loads, default=None,
                            help='Equivalent disjoint physical-core groups as a JSON array')
    resolve_parser = subparsers.add_parser('resolve-config', help='Generate a complete experiment configuration')
    _add_design_arguments(resolve_parser)
    resolve_parser.add_argument('--protocol', default=None)
    resolve_parser.add_argument('--seed', type=int, default=None)
    resolve_parser.add_argument('--resolved-output', required=True)
    resolve_parser.set_defaults(function=command_resolve_config)
    engine_parser = subparsers.add_parser('design', help='Run automatic algorithm design workflow with budgets, checkpoints, and typed artifacts')
    _add_design_arguments(engine_parser)
    engine_parser.add_argument('--print-config', action='store_true', help='Print the validated full configuration without running')
    engine_parser.add_argument('--seed', type=int, default=None)
    engine_parser.set_defaults(function=command_design)
    campaign_parser = subparsers.add_parser('design-campaign', help='Run workflow with multiple independent design seeds and summarize frozen algorithm performance')
    _add_design_arguments(campaign_parser)
    campaign_parser.add_argument('--protocol', choices=tuple(PAPER_PROTOCOLS), default=None, help='Select workflow defaults according to paper protocol, and verify scenario profile and environment capabilities')
    campaign_parser.add_argument('--design-seeds', default=None)
    campaign_parser.add_argument('--benchmark-seeds', default=None)
    campaign_parser.add_argument('--select-best-design', action='store_true', help='Only evaluate the independent design with the best training performance')
    campaign_parser.add_argument('--evaluate-design-instances', action='store_true', help='Explicitly evaluate on design instances, do not claim holdout generalization')
    campaign_parser.add_argument('--baselines', default=None, help='Direct baselines for frozen artifact comparison; defaults to greedy,ga,alns,milp if omitted')
    campaign_parser.add_argument('--time-limit', type=float, default=None)
    campaign_parser.set_defaults(function=command_design_campaign)
    check_parser = subparsers.add_parser('check-small-cases', help='Check scheduling without model requests')
    check_parser.set_defaults(function=command_check_small_cases)
    return parser


def command_check_small_cases(args):
    """Load offline checks only when requested."""
    from eos.experiments.check_small_cases import run_checks
    return run_checks()


def command_train_ppo(args):
    """Keep optional reinforcement learning dependencies out of other commands."""
    from eos.experiments.train_ppo import command_train_ppo as train
    return train(args)


def main(argv=None):
    """Parse and dispatch all public experiment commands."""
    args = build_parser().parse_args(argv)
    result = args.function(args)
    return result if isinstance(result, int) else 0


if __name__ == '__main__':
    raise SystemExit('Use python -m eos <command>; run python -m eos --help for commands')
