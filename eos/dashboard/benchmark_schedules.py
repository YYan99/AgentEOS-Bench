"""Read saved benchmark schedules without executing or rewriting experiments."""

import hashlib
import json
from pathlib import Path

from eos.dashboard.benchmark_data import load_benchmark_batch
from eos.dashboard.file_cache import read_json


def _split(value):
    return 'train' if value == 'training' else str(value or 'evaluation')


def _seed(value):
    if value is None or value == '' or isinstance(value, bool):
        return None
    number = float(value)
    if not number.is_integer():
        raise ValueError('Schedule seed must be an integer.')
    return int(number)


def _inside(root, value):
    """Resolve saved references only within the selected result batch."""
    if not isinstance(value, str) or not value:
        raise ValueError('Saved schedule reference has no path.')
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Saved schedule reference points outside the result batch.')
    return path


def _read(path):
    value, error = read_json(path)
    if error or not isinstance(value, dict):
        raise ValueError(error or 'Saved schedule must be a JSON object.')
    return value


def _identity_matches(item, row, aliases, seed):
    return (item.get('instance_id') == row.get('instance_id')
            and item.get('method', item.get('algorithm')) in aliases
            and _seed(item.get('run_seed', item.get('seed'))) == seed
            and _split(item.get('split')) == _split(row.get('split')))


def _legacy_paths(root, row, aliases, seed):
    """Use the historical writer's exact instance/method/seed filename."""
    if seed is None:
        return []
    instance_id = row['instance_id']
    if not isinstance(instance_id, str) or '/' in instance_id or '\\' in instance_id:
        raise ValueError('Invalid instance identifier in saved benchmark metrics.')
    names = set(aliases)
    # The old benchmark CLI named greedy_profit schedules with the CLI name.
    if 'greedy_profit' in names:
        names.add('greedy')
    split = _split(row.get('split'))
    split_dirs = ['training', 'train'] if split == 'train' else [split]
    directories = [root / 'schedules'] + [root / part / 'schedules' for part in split_dirs]
    paths = set()
    for directory in directories:
        for method in names:
            if not method or '/' in method or '\\' in method:
                continue
            path = _inside(root, str(directory / f'{instance_id}_{method}_seed{seed}.json'))
            if path.is_file():
                paths.add(path)
    return sorted(paths)


def _set_hash(record, field, values):
    hashes = {str(value) for value in values if value}
    if len(hashes) > 1:
        raise ValueError(f'Conflicting {field} values in saved benchmark sources.')
    if hashes:
        record[field] = hashes.pop()


def load_benchmark_schedules(batch_path):
    """Join metrics to exact saved schedules and preserve both hash conventions."""
    root = Path(batch_path).resolve()
    batch = load_benchmark_batch(root)
    warnings = list(batch['warnings'])
    common, _ = read_json(root / 'run_result.json')
    common = common if isinstance(common, dict) else {}
    files = common.get('files', {}) if common.get('schema_version') == 2 else {}
    files = files if isinstance(files, dict) else {}
    manifest, _ = read_json(root / 'manifest.json')
    manifest = manifest if isinstance(manifest, dict) else {}
    records = []
    identities = {}
    for row in batch['rows']:
        identity = hashlib.sha256(json.dumps([str(root), row.get('instance_id'), row.get('method'),
            _split(row.get('split')), row.get('run_seed', row.get('seed'))],
            ensure_ascii=False).encode()).hexdigest()[:20]
        occurrence = identities.get(identity, 0)
        identities[identity] = occurrence + 1
        record = {
            'record_id': identity if occurrence == 0 else f'{identity}-{occurrence}',
            'instance_id': row.get('instance_id'), 'method': row.get('method'),
            'split': _split(row.get('split')), 'seed': None,
            'valid': row.get('valid'), 'raw_reward': row.get('total_profit'),
            'runtime_s': row.get('runtime_s'), 'schedule': None,
            'source_path': None,
        }
        try:
            seed = _seed(row.get('run_seed', row.get('seed')))
            record['seed'] = seed
            aliases = {str(row[key]) for key in ('method', 'algorithm', 'source_method', 'source_algorithm')
                       if row.get(key)}
            references = files.get('schedules', [])
            references = references if isinstance(references, list) else []
            matched = [item for item in references if isinstance(item, dict)
                       and _identity_matches(item, row, aliases, seed)]
            if len(matched) > 1:
                raise ValueError('Multiple saved schedule references match this evaluation.')
            reference = matched[0] if matched else {}
            if references:
                if not reference:
                    raise ValueError('No saved schedule reference matches this instance, method, split, and seed.')
                paths = [_inside(root, reference.get('path'))]
            else:
                paths = _legacy_paths(root, row, aliases, seed)
            if not paths:
                raise ValueError('No saved schedule matches this instance, method, split, and seed.')
            if len(paths) != 1:
                raise ValueError('Multiple saved schedules match this evaluation.')
            path = paths[0]
            record['source_path'] = str(path)
            saved = _read(path)
            if saved.get('instance_id') != row.get('instance_id'):
                raise ValueError('Saved schedule instance does not match its metric record.')
            if saved.get('method', saved.get('algorithm')) not in aliases:
                raise ValueError('Saved schedule method does not match its metric record.')
            if ('seed' in saved or 'run_seed' in saved) and _seed(saved.get('run_seed', saved.get('seed'))) != seed:
                raise ValueError('Saved schedule seed does not match its metric record.')
            if 'split' in saved and _split(saved['split']) != record['split']:
                raise ValueError('Saved schedule split does not match its metric record.')
            schedule = saved.get('schedule', saved)
            if not isinstance(schedule, dict) or not any(key in schedule for key in ('observations', 'selected_candidate_ids')):
                raise ValueError('Saved result contains no observation schedule.')

            instance_refs = files.get('instances', [])
            instance_refs = instance_refs if isinstance(instance_refs, list) else []
            snapshots = [item for item in instance_refs if isinstance(item, dict)
                         and item.get('instance_id') == record['instance_id']
                         and (not reference.get('instance_hash') or item.get('instance_hash') == reference['instance_hash'])]
            if len(snapshots) > 1:
                raise ValueError('Multiple instance snapshots match this evaluation.')
            if instance_refs and not snapshots:
                raise ValueError('No saved instance snapshot matches this evaluation.')
            snapshot = snapshots[0] if snapshots else {}
            if snapshot:
                snapshot_path = _inside(root, snapshot.get('path'))
                if not snapshot_path.is_file():
                    raise ValueError('Saved instance snapshot is missing.')
                record['instance_path'] = str(snapshot_path)

            split_manifest = manifest.get('splits', {})
            split_manifest = split_manifest if isinstance(split_manifest, dict) else {}
            source_instances = []
            for split, detail in split_manifest.items():
                if _split(split) == record['split'] and isinstance(detail, dict):
                    source_instances.extend(detail.get('instances', []))
            source_instances = [item for item in source_instances if isinstance(item, dict)
                                and item.get('instance_id') == record['instance_id']]
            source_hashes = [item.get('sha256') for item in source_instances]
            # Legacy greedy metrics explicitly stored the file-byte digest.
            byte_hash = row.get('instance_sha256')
            _set_hash(record, 'instance_file_sha256', [byte_hash] + (source_hashes if byte_hash else []))
            _set_hash(record, 'instance_hash', [row.get('instance_hash'), saved.get('instance_hash'),
                      saved.get('config_hash'), reference.get('instance_hash'), snapshot.get('instance_hash')]
                      + ([] if byte_hash else source_hashes))
            validation = saved.get('validation', {})
            if isinstance(validation, dict):
                if record['valid'] is None:
                    record['valid'] = validation.get('valid')
                elif 'valid' in validation and validation['valid'] != record['valid']:
                    raise ValueError('Saved schedule validity does not match its metric record.')
                if record['raw_reward'] is None:
                    record['raw_reward'] = validation.get('selected_profit')
                elif 'selected_profit' in validation and validation['selected_profit'] != record['raw_reward']:
                    raise ValueError('Saved schedule profit does not match its metric record.')
            record['schedule'] = schedule
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            record['error'] = str(exc)
            warnings.append(f"{record['instance_id']} / {record['method']} / {record['seed']}: {exc}")
        records.append(record)
    return {'records': records, 'warnings': warnings}
