"""Normalize saved benchmark views without changing their source records."""

from pathlib import Path
from collections import Counter
import json

from eos.dashboard.data import discover_benchmarks, load_benchmark_summary, load_metrics_csv


def normalize_split(value):
    return 'train' if value == 'training' else str(value or 'evaluation')


def load_benchmark_batch(directory):
    directory = Path(directory)
    summary = load_benchmark_summary(directory / 'summary.json') if (directory / 'summary.json').is_file() else {
        'methods': [], 'paired': [], 'warnings': []}
    metrics = load_metrics_csv(directory / 'metrics.csv') if (directory / 'metrics.csv').is_file() else {
        'rows': [], 'warnings': []}
    aliases = {}
    for row in metrics['rows']:
        if row.get('algorithm') and row.get('method'):
            aliases.setdefault(str(row['method']), set()).add(str(row['algorithm']))
    aliases = {name: next(iter(values)) for name, values in aliases.items() if len(values) == 1}
    metric_splits = {normalize_split(row.get('split')) for row in metrics['rows']}
    default_split = next(iter(metric_splits)) if len(metric_splits) == 1 else 'evaluation'

    def normalize(row, summary_row=False):
        result = dict(row)
        for key in ('method', 'algorithm'):
            if key in row:
                result['source_' + key] = row[key]
        name = row.get('algorithm') or row.get('method')
        if name is not None:
            result['method'] = aliases.get(str(name), str(name))
        result['split'] = normalize_split(row.get('split') or (default_split if summary_row else None))
        if summary_row and 'valid_rate' not in result:
            valid, count = row.get('valid_count'), row.get('run_count')
            if isinstance(valid, (int, float)) and isinstance(count, (int, float)) and count > 0:
                result['valid_rate'] = valid / count
        return result

    return {'methods': [normalize(row, True) for row in summary['methods']],
            'rows': [normalize(row) for row in metrics['rows']],
            'paired': [dict(row, split=normalize_split(row.get('split') or default_split))
                       for row in summary['paired'] if isinstance(row, dict)],
            'warnings': summary['warnings'] + metrics['warnings']}


def discover_benchmark_batches(root):
    """Index readable batches, omitting split copies already represented by a parent."""
    entries = discover_benchmarks(root)
    batches = {entry['path']: load_benchmark_batch(entry['path']) for entry in entries}
    result = []
    for entry in entries:
        path = Path(entry['path'])
        batch = batches[entry['path']]
        names = sorted({row['method'] for key in ('methods', 'rows') for row in batch[key]
                        if row.get('method')})
        if not names:
            continue
        parent = batches.get(str(path.parent))
        if parent and path.name in ('training', 'train', 'validation', 'test'):
            parent_rows = [row for row in parent['rows'] if row['split'] == normalize_split(path.name)]
            if batch['rows'] and parent_rows:
                fields = (set(batch['rows'][0]) & set(parent_rows[0])) - {'split', 'run_seed', 'seed'}
                def saved_seed(row):
                    return row.get('run_seed', row.get('seed'))

                compare_seeds = (any(saved_seed(row) is not None for row in batch['rows'])
                                 and any(saved_seed(row) is not None for row in parent_rows))

                def identity(row):
                    value = {key: row.get(key) for key in fields}
                    if compare_seeds:
                        value['seed'] = saved_seed(row)
                    return json.dumps(value, sort_keys=True)

                if Counter(map(identity, batch['rows'])) == Counter(map(identity, parent_rows)):
                    continue
        result.append(dict(entry, methods=names))
    return result
