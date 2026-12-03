"""Scale-aware summaries and resource bounds for the historical EOS profile."""
import json
import sys
import subprocess
from decimal import Decimal
from pathlib import Path
import yaml

CONFIG = Path('/opt/experiment/experiment.yaml')
DP_UPDATES = 2_000_000


def resource_bound(items, capacity):
    """Solve an integer-profit resource relaxation, or its fractional relaxation."""
    total = sum(p for p, _ in items)
    if all(p == int(p) and p >= 0 for p, _ in items) and len(items) * total <= DP_UPDATES:
        dp = [Decimal('Infinity')] * (int(total) + 1)
        dp[0] = Decimal(0)
        reached = 0
        for profit, weight in items:
            profit = int(profit)
            for value in range(reached, -1, -1):
                dp[value + profit] = min(dp[value + profit], dp[value] + weight)
            reached += profit
        return max(v for v, w in enumerate(dp) if w <= capacity), 'integer_resource_dp'
    value = Decimal(0)
    positive = []
    for profit, weight in items:
        if profit <= 0:
            continue
        if weight == 0:
            value += profit
        else:
            positive.append((profit, weight))
    for profit, weight in sorted(positive, key=lambda item: item[0] / item[1], reverse=True):
        used = min(capacity, weight)
        value += profit * used / weight
        capacity -= used
        if capacity <= 0:
            break
    # Round upward: this is an upper bound, not an attainable integer target.
    return int(value.to_integral_value(rounding='ROUND_CEILING')), 'fractional_resource'


def describe(path):
    source = Path(path)
    if source.is_dir():
        source = source / 'instance.json'
    data = json.loads(source.read_text(encoding='utf-8'), parse_float=Decimal)
    cfg = data['environment_config']
    tasks, satellites, candidates = data['tasks'], data['satellites'], data['candidates']
    visible = {c['task_id'] for c in candidates}
    eligible = [t for t in tasks if t['task_id'] in visible]
    result = dict(instance_id=data['instance_id'], tasks=len(tasks), satellites=len(satellites),
                  candidates=len(candidates), upper_bound=None, bound_method='unavailable')
    result['constraint_settings'] = {key: float(value) if isinstance(value, Decimal) else value for key, value in cfg.items()
                                     if key.startswith(('enable_', 'enforce_')) or key in
                                     ('transition_model', 'energy_model', 'resource_reset_per_orbit',
                                      'preparation_time_s', 'transition_energy_wh',
                                      'maneuver_energy_wh_per_degree')}
    result['forbidden_window_count'] = sum(len(windows) for windows in data['forbidden_windows'].values())
    supported = (cfg.get('enforce_single_observation') and cfg.get('enable_llmeod_resource_constraints')
                 and not cfg.get('resource_reset_per_orbit', True)
                 and cfg.get('energy_model') == 'task_consumption_only'
                 and not cfg.get('enable_agentad_complex_constraints'))
    if not supported:
        result['guidance'] = 'Resource bound is not implemented for these constraint semantics. Use the kernel and report feasible profit without an optimality claim.'
        return result
    bounds = []
    capacities = {}
    for field, cap_field in [('data_mb', 'storage_capacity_mb'), ('energy_wh', 'energy_capacity_wh')]:
        caps = [Decimal(str(s[cap_field] if s.get(cap_field) is not None else cfg[cap_field])) for s in satellites]
        capacity = sum(caps) + Decimal('0.001') * len(caps)
        bound, method = resource_bound([(Decimal(str(t['profit'])), Decimal(str(t[field]))) for t in eligible], capacity)
        bounds.append((bound, method))
        capacities[cap_field] = dict(total=float(sum(caps)), minimum=float(min(caps)), maximum=float(max(caps)))
    result['upper_bound'], result['bound_method'] = min(bounds)
    result['capacities'] = capacities
    result['guidance'] = ('First construct a profit-indexed DP task set and a feasible schedule; evaluate before adding search.'
                          if result['bound_method'] == 'integer_resource_dp' else
                          'Use sparse candidate indexes, greedy construction and bounded destroy/repair neighborhoods; avoid full-instance profit DP.')
    return result


def main():
    config = yaml.safe_load(CONFIG.read_text())
    rows = [describe(path) for path in config['training_instances']]
    if sys.argv[1] == 'context':
        print(json.dumps(dict(task_document='/opt/experiment/task.md', skill='/opt/sat-planner/skills/sat-planning/SKILL.md',
                             environment_source='/opt/venv/lib/python3.11/site-packages/eos/environment/planning',
                             source_guide={'problem.py': 'solve API and deadline', 'rules.py': 'constraint semantics and validate_schedule'},
                             bound_usage='These are score bounds, not task sets. DP for constructing task sets is useful. Certify optimality with validated profit matching this bound, not an internal or perturbed target.',
                             development_budget=config.get('development_budget', 'Not specified; do not invent one.'),
                             solver_time_limit_s=config['time_limit_s'], instances=rows)))
        return
    completed = subprocess.run([sys.executable, '/opt/experiment/evaluate.py', sys.argv[2]],
                               check=True, capture_output=True, text=True)
    saved = json.loads(completed.stdout.splitlines()[-1])['saved_to']
    evaluation = json.loads((Path(saved) / 'evaluation.json').read_text())
    for row, context in zip(evaluation['instances'], rows):
        row.pop('schedule', None)
        upper = context['upper_bound']
        row['upper_bound'] = upper
        row['bound_method'] = context['bound_method']
        row['gap'] = None if upper is None else upper - row['profit']
    evaluation['bound_reached'] = all(r['valid'] and r['gap'] == 0 for r in evaluation['instances'])
    evaluation['saved_to'] = saved
    evaluation['source_snapshot'] = str(Path(saved) / 'solution.py')
    evaluation['conclusion'] = ('All valid schedules reach their resource bounds.' if evaluation['bound_reached']
                              else 'Report the measured gaps. These results do not prove the bounds unattainable.')
    (Path(saved) / 'plugin_summary.json').write_text(json.dumps(evaluation, indent=2))
    print(json.dumps(evaluation))


if __name__ == '__main__':
    main()
