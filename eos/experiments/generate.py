"""生成卫星调度实例。"""

from __future__ import annotations
import argparse
import json
import os
from eos.environment.scenario.generator import DEFAULT_CONFIG, DEFAULT_SCENARIO, available_scenarios, config_for_scenario, generate_and_save, load_config, SCENARIO_LABELS, SCENARIO_DESCRIPTIONS
from eos.experiments.common import _write_json
from eos.experiments.configuration import load_experiment, apply_overrides, path_text


def command_generate(args: argparse.Namespace) -> None:
    experiment_path = getattr(args, 'config', None)
    config_path = getattr(args, 'scenario_config', None)
    experiment = {}
    if experiment_path:
        experiment = load_experiment(experiment_path, {
            'scenario', 'task_count', 'num_satellites', 'num_planes', 'seed', 'output_root',
        })
    experiment = apply_overrides(experiment, args, {
        name: name for name in ('scenario', 'task_count', 'num_satellites', 'num_planes',
                               'seed', 'output_root', 'instance_id', 'family_id')
    })
    if config_path and experiment_path:
        raise ValueError('--config and --scenario-config cannot be combined')
    for field in ('task_count', 'num_satellites', 'num_planes', 'seed'):
        if field in experiment:
            value = experiment[field]
            if type(value) is not int or value < (0 if field == 'seed' else 1):
                raise ValueError('%s must be a %s integer' %
                                 (field, 'nonnegative' if field == 'seed' else 'positive'))
    if 'scenario' in experiment and (not isinstance(experiment['scenario'], str) or not experiment['scenario'].strip()):
        raise ValueError('scenario must be a nonempty string')
    args = argparse.Namespace(**experiment, config=experiment_path, scenario_config=config_path)
    scenario_arg = getattr(args, 'scenario', None)
    output_root = path_text(experiment.get('output_root', 'data/instances'), 'output_root')
    if scenario_arg and config_path:
        raise ValueError('--scenario and --scenario-config cannot be combined')
    if scenario_arg:
        overrides = {}
        if getattr(args, 'seed', None) is not None:
            overrides['seed'] = int(args.seed)
        if getattr(args, 'instance_id', None):
            overrides['instance_id'] = str(args.instance_id)
        if getattr(args, 'family_id', None):
            overrides['family_id'] = str(args.family_id)
        for (argument, field_name) in (('task_count', 'task_count'), ('num_satellites', 'num_satellites'), ('num_planes', 'num_planes')):
            value = getattr(args, argument, None)
            if value is not None:
                overrides[field_name] = int(value)
        config = config_for_scenario(str(scenario_arg), **overrides)
    elif config_path:
        config = load_config(config_path)
        if getattr(args, 'seed', None) is not None:
            old_seed = int(config.get('seed', 7))
            old_instance_id = config.get('instance_id')
            config['seed'] = int(args.seed)
            auto_instance_ids = {None, DEFAULT_CONFIG.get('instance_id')}
            if config.get('scenario'):
                auto_instance_ids.add('%s_seed%d' % (config['scenario'], old_seed))
            if old_instance_id in auto_instance_ids:
                prefix = str(config.get('scenario') or 'mvp0')
                config['instance_id'] = '%s_seed%d' % (prefix, int(args.seed))
        if getattr(args, 'task_count', None) is not None:
            config['task_count'] = int(args.task_count)
        if getattr(args, 'num_satellites', None) is not None:
            config['num_satellites'] = int(args.num_satellites)
        if getattr(args, 'num_planes', None) is not None:
            config['num_planes'] = int(args.num_planes)
        elif getattr(args, 'num_satellites', None) is not None and config.get('scenario'):
            config['num_planes'] = min(int(config.get('num_planes') or 1), int(config['num_satellites']))
        if getattr(args, 'instance_id', None):
            config['instance_id'] = str(args.instance_id)
        if getattr(args, 'family_id', None):
            config['family_id'] = str(args.family_id)
    else:
        overrides = {}
        if getattr(args, 'seed', None) is not None:
            overrides['seed'] = int(args.seed)
        if getattr(args, 'instance_id', None):
            overrides['instance_id'] = str(args.instance_id)
        if getattr(args, 'family_id', None):
            overrides['family_id'] = str(args.family_id)
        for (argument, field_name) in (('task_count', 'task_count'), ('num_satellites', 'num_satellites'), ('num_planes', 'num_planes')):
            value = getattr(args, argument, None)
            if value is not None:
                overrides[field_name] = int(value)
        config = config_for_scenario(DEFAULT_SCENARIO, **overrides)
    (instance, paths) = generate_and_save(config, output_root)
    _write_json(os.path.join(output_root, instance.instance_id, 'used_config.json'),
                {'experiment': dict(experiment, output_root=output_root), 'scenario_parameters': config})
    scenario = instance.environment_config.get('scenario')
    scenario_payload = {'scenario': scenario, 'scenario_label': SCENARIO_LABELS.get(scenario) if scenario else None}
    print(json.dumps({'instance_id': instance.instance_id, **scenario_payload, 'satellites': len(instance.satellites), 'tasks': len(instance.tasks), 'candidates': len(instance.candidates), 'json': paths['json'], 'npz': paths['npz']}, ensure_ascii=False, indent=2))


def command_scenarios(args: argparse.Namespace) -> None:
    """List the eight built-in scenarios and their coverable default scales."""
    rows = []
    for name in available_scenarios():
        config = config_for_scenario(name)
        rows.append({'name': name, 'label': SCENARIO_LABELS[name], 'description': SCENARIO_DESCRIPTIONS[name], 'default': name == DEFAULT_SCENARIO, 'task_count': int(config['task_count']), 'num_satellites': int(config['num_satellites']), 'num_planes': int(config['num_planes']), 'task_distribution': config.get('task_distribution')})
    if getattr(args, 'json', False):
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    print('Built-in project scenarios (selectable via --scenario, with scales overridable via --task-count/--num-satellites/--num-planes):')
    for row in rows:
        marker = ' *' if row['default'] else ''
        print('{name} {label}{marker}: tasks={task_count}, satellites={num_satellites}, planes={num_planes}, distribution={task_distribution}'.format(marker=marker, **row))



if __name__ == '__main__':
    raise SystemExit('Use python -m eos generate --config eos/experiments/configs/generate.yaml')
