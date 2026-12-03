"""Build a shared index of design runs and saved algorithm results."""

import json
from statistics import mean

from eos.dashboard.benchmark_data import discover_benchmark_batches, load_benchmark_batch


def result_identity(row):
    return row.get('selection_id', row['path'])


def benchmark_overview_rows(results_root):
    """Keep each batch and method separate, with profits grouped by saved split."""
    result = []
    for entry in discover_benchmark_batches(results_root):
        batch = load_benchmark_batch(entry['path'])
        for method in entry['methods']:
            rows = [row for row in batch['rows'] if row.get('method') == method]
            summaries = [row for row in batch['methods'] if row.get('method') == method]
            profits = {}
            for split in ('train', 'validation', 'test', 'evaluation'):
                summary_values = [row['mean_profit'] for row in summaries
                                  if row.get('split') == split and isinstance(row.get('mean_profit'), (int, float))]
                values = [row['total_profit'] for row in rows
                          if row.get('split') == split and isinstance(row.get('total_profit'), (int, float))]
                profits[split] = summary_values[0] if len(summary_values) == 1 else mean(values) if values else None
            count = len(rows) if rows else sum(row.get('run_count', row.get('runs', 0)) or 0 for row in summaries)
            result.append({
                'kind': 'benchmark', 'path': entry['path'],
                'selection_id': 'benchmark:' + json.dumps([entry['path'], method]),
                'run_id': entry['benchmark_id'] + ' · ' + method,
                'workflow': method, 'status': 'Recorded', 'model': '',
                'evaluations': count or None, 'profits': profits,
            })
    return result


def overview_table_rows(runs):
    """Show common metadata without labeling benchmark profit as design fitness."""
    has_benchmarks = any(row.get('kind') == 'benchmark' for row in runs)
    rows = []
    for run in runs:
        row = {'Run': run['run_id'],
               'Experiment Type': 'Saved Algorithm Results' if run.get('kind') == 'benchmark' else 'Algorithm Design',
               'Algorithm': run.get('workflow', 'Unknown'), 'Status': run.get('status', 'Unknown'),
               'Evaluation Count': run.get('evaluations'),
               'Training Score': run.get('training_fitness'), 'Validation Score': run.get('validation_fitness')}
        if has_benchmarks:
            profits = run.get('profits', {})
            row.update({'Training Profit': profits.get('train'), 'Validation Profit': profits.get('validation'),
                        'Test Profit': profits.get('test'), 'Evaluation Profit': profits.get('evaluation')})
        rows.append(row)
    return rows
