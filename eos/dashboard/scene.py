"""3D scene page and Streamlit bidirectional component integration."""
from pathlib import Path
from dataclasses import asdict
from functools import lru_cache
import json
import math
import hashlib
import streamlit as st

from eos.dashboard.data import artifact_schedules, schedule_record_notice
from eos.dashboard.i18n import t, value_label, display_frame, artifact_label, scene_messages, error_text, translated_selectbox, translated_radio
from eos.dashboard.cache import discover_design_runs, load_agenteos_suite, load_design_run
from eos.dashboard.scene_data import build_scene, build_overlay
from eos.dashboard.scene_instance import LegacySceneInstance, load_scene_instance, scene_instance_hash
from eos.dashboard.scene_clouds import scene_cloud_payload
from eos.dashboard.suite_data import candidate_instance_roots


@st.cache_data(show_spinner=False, max_entries=8)
def _scene(path, stamp, size, step):
    """Include orbital periods and extended samples for one-revolution tracks."""
    return build_scene(load_scene_instance(path), step)


@st.cache_data(show_spinner=False, max_entries=8)
def _instance(path, stamp, size):
    return load_scene_instance(path)


@st.cache_data(show_spinner=False, max_entries=8)
def _overlay(path, stamp, size, record):
    instance = _instance(path, stamp, size)
    return build_overlay(instance, _record_for_instance(path, instance, record))


def _record_for_instance(path, instance, record):
    """Verify file-byte provenance separately from the frozen content hash."""
    checked = dict(record)
    if record.get('instance_file_sha256'):
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if digest != record['instance_file_sha256']:
            raise ValueError('The instance file hash does not match the saved benchmark record.')
        checked.setdefault('instance_hash', scene_instance_hash(instance))
    digest = scene_instance_hash(instance)
    if any(checked.get(key) and checked[key] != digest
           for key in ('instance_hash', 'instance_sha256', 'config_hash')):
        raise ValueError('The instance content hash does not match the saved benchmark record.')
    return checked


@st.cache_data(show_spinner=False, ttl=30, max_entries=4)
def _instance_files(directory):
    """Cache the directory index instead of reading all candidates on each click."""
    records = []
    for path in sorted(Path(directory).rglob('instance.json')):
        try:
            stat = path.stat()
            records.append((str(path), _instance_identity(str(path), stat.st_mtime_ns, stat.st_size)))
        except (ValueError, OSError, TypeError):
            continue
    return records


@lru_cache(maxsize=4096)
def _instance_identity(path, stamp, size):
    return json.loads(Path(path).read_text(encoding='utf-8')).get('instance_id')


def _component():
    return st.components.v2.component('eos_scene_ceres_cached',
        html='<div class="eos-scene"></div>',
        js=Path(__file__).with_name('scene_clouds.js').read_text(encoding='utf-8')
        + '\n' + Path(__file__).with_name('scene.js').read_text(encoding='utf-8'))


def _ranked_artifacts(run):
    registrations = {}
    for event in run.get('events', []):
        if event.get('type') == 'candidate_registration':
            registrations.setdefault(event.get('artifact_id'), event)
    artifacts = []
    for artifact in run.get('artifacts', []):
        item = dict(artifact)
        registration = registrations.get(item.get('artifact_id'), {})
        if registration:
            item.update(llm_call=registration.get('call'), generation=registration.get('generation'))
        score = registration.get('score', item.get('metadata', {}).get('mean_reward'))
        try:
            score = float(score)
        except (TypeError, ValueError):
            score = -math.inf
        item['display_score'] = score if math.isfinite(score) else -math.inf
        artifacts.append(item)
    return sorted(artifacts, key=lambda item: item['display_score'], reverse=True)


def _scene_choice(widget, label, options, *, key, **kwargs):
    """Keep scene selections when navigation removes their widgets."""
    saved = st.session_state.setdefault('scene_selection_values', {})
    selected = st.session_state.get(key, saved.get(key))
    if selected in options:
        st.session_state[key] = selected
    elif options:
        st.session_state[key] = options[0]
    value = widget(label, options, key=key, **kwargs)
    saved[key] = value
    return value


def _benchmark_record(results_root, controls):
    """Select a saved benchmark record without executing its algorithm."""
    from eos.dashboard.benchmark_data import discover_benchmark_batches
    from eos.dashboard.benchmark_schedules import load_benchmark_schedules

    batches = discover_benchmark_batches(results_root)
    if not batches:
        st.info(t('No saved benchmark results were found.'))
        return None, None
    labels = {item['path']: item['benchmark_id'] for item in batches}
    with controls:
        batch_path = _scene_choice(translated_selectbox, t('Evaluation Batch'), list(labels),
                                  format_func=labels.__getitem__, key='scene_benchmark_batch')
    loaded = load_benchmark_schedules(batch_path)
    for warning in loaded['warnings']:
        st.warning(error_text(warning))
    records = loaded['records']
    if not records:
        st.info(t('No saved schedule records are available in this batch.'))
        return None, batch_path
    methods = sorted({row['method'] for row in records})
    with controls:
        method = _scene_choice(translated_selectbox, t('Method'), methods,
                               key='scene_benchmark_method')
    records = [row for row in records if row['method'] == method]
    splits = sorted({row['split'] for row in records}, key=lambda value: (value != 'test', value))
    split_labels = {value: value_label(value) for value in splits}
    with controls:
        split = _scene_choice(translated_selectbox, t('Split'), splits,
                              format_func=split_labels.__getitem__, key='scene_benchmark_split')
    records = [row for row in records if row['split'] == split]
    rows = {row['record_id']: row for row in records}
    labels = {key: t('{} · Seed {}', row['instance_id'],
                    row['seed'] if row.get('seed') is not None else t('Unknown'))
              for key, row in rows.items()}
    with controls:
        selected = _scene_choice(translated_selectbox, t('Evaluation Record'), list(rows),
                                 format_func=labels.__getitem__, key='scene_benchmark_record')
    return dict(rows[selected]), batch_path


def _discover_matching_instances(bases, instance_id=None):
    """Collect matching instance.json files across configured roots without duplicates."""
    seen_paths = set()
    seen_identities = set()
    matched = []
    for root in bases:
        if not root.is_dir():
            continue
        for raw_path, identity in _instance_files(str(root)):
            if instance_id is not None and identity != instance_id:
                continue
            path = Path(raw_path)
            resolved = str(path.resolve())
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            # Deduplicate identical instance IDs copied across benchmark and result folders.
            dedup_key = identity if instance_id is not None else resolved
            if instance_id is not None and dedup_key in seen_identities:
                continue
            seen_identities.add(dedup_key)
            matched.append(path)
    return matched


def _format_instance_path(path, bases, batch_path=None):
    for root in bases:
        if path.is_relative_to(root):
            return str(path.relative_to(root))
    if batch_path:
        resolved_batch = Path(batch_path).resolve()
        if path.is_relative_to(resolved_batch):
            return str(path.relative_to(resolved_batch))
    return path.parent.name + '/' + path.name


def _suite_record(results_root, controls, bases):
    """Select a saved AgentEOS-Bench schedule by scale, split, instance, and method."""
    suite = load_agenteos_suite(str(Path(results_root).expanduser()))
    records = suite.get('schedule_records', [])
    if not records:
        st.info(t('No saved AgentEOS-Bench schedule records were found.'))
        return None
    scale_order = [item['id'] for item in suite.get('scales', [])]
    scales = [s for s in scale_order if any(r['scale'] == s for r in records)]
    with controls:
        scale = _scene_choice(translated_selectbox, t('Scale'), scales, key='scene_suite_scale')
    records = [r for r in records if r['scale'] == scale]
    splits = sorted({r['split'] for r in records}, key=lambda v: (v != 'development', v))
    split_labels = {value: value_label(value) for value in splits}
    with controls:
        split = _scene_choice(translated_selectbox, t('Split'), splits,
                              format_func=split_labels.__getitem__, key='scene_suite_split')
    records = [r for r in records if r['split'] == split]
    instances = sorted({r['instance_id'] for r in records})
    with controls:
        instance_id = _scene_choice(translated_selectbox, t('Instance ID'), instances,
                                    key='scene_suite_instance')
    records = [r for r in records if r['instance_id'] == instance_id]
    method_order = {m['id']: idx for idx, m in enumerate(suite.get('methods', []))}
    records.sort(key=lambda r: method_order.get(r['method'], 99))
    by_method = {r['method']: r for r in records}
    method_labels = {
        m_id: (
            f"{row['method_label']} · {row['normalized_profit_pct']:.2f}%"
            if isinstance(row.get('normalized_profit_pct'), (int, float))
            else row['method_label']
        )
        for m_id, row in by_method.items()
    }
    with controls:
        method = _scene_choice(translated_selectbox, t('Method'), list(by_method),
                               format_func=method_labels.__getitem__, key='scene_suite_method')
    chosen = dict(by_method[method])
    if not chosen.get('instance_hash'):
        candidates = _discover_matching_instances(bases, chosen.get('instance_id'))
        if candidates:
            try:
                chosen['instance_hash'] = scene_instance_hash(load_scene_instance(candidates[0]))
            except (ValueError, OSError, TypeError, KeyError):
                pass
    return chosen


def _benchmark_instance_files(record, batch_path, base, extra_bases=()):
    """Prefer a batch snapshot, otherwise match project instances by provenance."""
    if record.get('instance_path'):
        path = Path(record['instance_path']).resolve()
        try:
            path.relative_to(Path(batch_path).resolve())
        except ValueError as exc:
            raise ValueError('The saved instance path is outside the benchmark directory.') from exc
        if not path.is_file():
            raise ValueError('The saved benchmark instance file is missing.')
        return [path]
    files = []
    seen = set()
    for root in (base, *extra_bases):
        if not root.is_dir():
            continue
        for path_str, identity in _instance_files(str(root)):
            if identity == record.get('instance_id') and path_str not in seen:
                seen.add(path_str)
                files.append(Path(path_str))
    if not any(record.get(key) for key in
               ('instance_hash', 'instance_sha256', 'config_hash', 'instance_file_sha256')):
        return files
    matches = []
    for path in files:
        try:
            _record_for_instance(path, load_scene_instance(path), record)
        except (ValueError, OSError, TypeError, KeyError):
            continue
        matches.append(path)
    if files and not matches:
        raise ValueError('No project instance matches the saved benchmark hashes.')
    return matches


def render_scene_page(project_root, results_root, controls=None):
    controls = controls if controls is not None else st.sidebar
    st.subheader(t('3D Scene and Schedule Playback'))
    source_labels = {
        'suite': t('AgentEOS-Bench Schedules'),
        'schedules': t('Algorithm Schedules'),
        'benchmarks': t('Benchmark Schedules'),
        'instances': t('Browse Instances'),
    }
    previous = (st.session_state.get('viewed_benchmark_path'),
                st.session_state.get('viewed_benchmark_method'))
    if st.session_state.get('scene_followed_benchmark') != previous:
        st.session_state['scene_followed_benchmark'] = previous
        if previous[0]:
            st.session_state['scene_source'] = 'benchmarks'
            st.session_state['scene_benchmark_batch'] = previous[0]
            if previous[1]:
                st.session_state['scene_benchmark_method'] = previous[1]
    with controls:
        source = _scene_choice(translated_radio, t('Data Source'), list(source_labels),
                               format_func=source_labels.__getitem__, key='scene_source')
    base = project_root / 'data' / 'instances'
    extra_bases = [p for p in candidate_instance_roots(project_root, results_root) if p != base.resolve()]
    all_bases = [base, *extra_bases]
    record = None
    batch_path = None
    row_index = None
    if source == 'suite':
        record = _suite_record(results_root, controls, all_bases)
        if record is None:
            return
        row_index = record['record_id']
    elif source == 'schedules':
        runs = discover_design_runs(results_root)
        if not runs:
            st.info(t('No readable design experiments in the current results directory.'))
            return
        paths = [r['path'] for r in runs]
        previous = st.session_state.get('viewed_design_run_path', st.session_state.get('selected_design_run_path'))
        saved_run = st.session_state.get('scene_run',
                        st.session_state.get('scene_selection_values', {}).get('scene_run'))
        if st.session_state.get('scene_followed_run') != previous or saved_run not in paths:
            st.session_state['scene_run'] = previous if previous in paths else paths[0]
            st.session_state['scene_followed_run'] = previous
        labels = {r['path']: r['run_id'] for r in runs}
        with controls:
            run_path = _scene_choice(translated_selectbox, t('Experiment'), paths,
                                    format_func=labels.__getitem__, key='scene_run')
        run = load_design_run(run_path)
        artifacts = _ranked_artifacts(run)
        if not artifacts:
            st.info(t('No algorithm artifacts in this experiment yet.'))
            return
        artifact_labels = {i:
            artifact_label(artifacts[i]) + (t(' · Score {:.6f}', artifacts[i]['display_score']) if math.isfinite(artifacts[i]['display_score']) else '')
            for i in range(len(artifacts))}
        with controls:
            index = _scene_choice(translated_selectbox, t('Algorithm Artifact'), list(artifact_labels),
                                  format_func=artifact_labels.__getitem__, key='scene_artifact_' + run_path)
        rows = artifact_schedules(run, artifacts[index])
        if not rows:
            st.info(t('No scene execution records for the selected algorithm.'))
            return
        record_labels = {i:
            t('{} · {} · Evaluation {}', rows[i].get('instance_id'), value_label(rows[i].get('split')), rows[i].get('evaluation', '—'))
            + (t(' · Replay {}', rows[i].get('replay_id')) if rows[i].get('record_origin') == 'replay' else '') for i in range(len(rows))}
        with controls:
            row_index = _scene_choice(translated_selectbox, t('Evaluation Record'), list(record_labels),
                                      format_func=record_labels.__getitem__, key='scene_record')
        record = dict(rows[row_index])
        if record.get('record_origin') == 'replay':
            st.info(t('Replay result: a new execution, not the original evaluation.'))
        request_path = Path(run_path) / 'design_request.json'
        try:
            manifest = json.loads(request_path.read_text(encoding='utf-8')).get('instance_hashes', {})
            matches = [item for item in manifest.get(record.get('split', 'train'), [])
                       if item.get('instance_id') == record.get('instance_id')]
            hashes = {item['sha256'] for item in matches if item.get('sha256')}
            if len(hashes) == 1 and not record.get('instance_hash'):
                record['instance_hash'] = hashes.pop()
        except (OSError, ValueError, TypeError):
            pass
    elif source == 'benchmarks':
        try:
            record, batch_path = _benchmark_record(results_root, controls)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            st.error(t('Unable to load scene: {}', error_text(exc)))
            return
        if record is None:
            return
        row_index = record['record_id']
    if record is not None:
        if record.get('error'):
            st.warning(error_text(record['error']))
        if record.get('schedule') is None:
            if not record.get('error'):
                st.info(t(schedule_record_notice(record)))
            return
        st.caption(t('Record valid: {} · Profit: {}', value_label(record.get('valid', 'Unknown')), record.get('raw_reward', '—')))
    try:
        if batch_path:
            files = _benchmark_instance_files(record, batch_path, base, extra_bases=extra_bases)
        else:
            files = _discover_matching_instances(all_bases, None if record is None else record.get('instance_id'))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        st.error(t('Unable to load scene: {}', error_text(exc)))
        return
    if not files:
        st.info(t('No matching instance.json found in the project instance directory.'))
        return
    with controls:
        path = _scene_choice(translated_selectbox, t('Scene Instance'), files,
                             format_func=lambda p: _format_instance_path(p, all_bases, batch_path),
                             key='scene_instance')
    step, height = 30, 1100
    try:
        stat = path.stat()
        instance = _instance(str(path), stat.st_mtime_ns, stat.st_size)
        scene = _scene(str(path), stat.st_mtime_ns, stat.st_size, step)
        overlay = _overlay(str(path), stat.st_mtime_ns, stat.st_size, record) if record else {'events': []}
    except (ValueError, OSError, KeyError, TypeError) as exc:
        st.error(t('Unable to load scene: {}', error_text(exc)))
        return
    if isinstance(instance, LegacySceneInstance):
        st.caption(t('Legacy v2 playback. Original instance data, hashes, and evaluation results are preserved.'))
    if record and not overlay['verified']:
        st.warning(t('This legacy record has no instance content hash. Instance ID and candidate mappings match, but provenance is not fully verified.'))
        if not st.checkbox(t('Allow preview of this legacy schedule with incomplete provenance'), key='scene_allow_legacy_' + str(path) + str(row_index)):
            return
    limits = scene['geometry_limits']
    st.caption(t('Geometric visibility: elevation ≥ {:g}°, off-nadir angle ≤ {:g}°.', limits['min_elevation_deg'], limits['max_off_nadir_deg']))
    violations = [event for event in overlay['events'] if not event['geometry']['within_limits']]
    if violations:
        st.warning(t('{} observations exceed limits in geometry check samples; their cones turn red during playback. Legacy validity flags use frozen candidate windows and may differ from continuous orbit geometry.', len(violations)))
        with st.expander(t('Geometry violations, including start, end, and intermediate samples')):
            st.dataframe(display_frame([{'Candidate ID': e['candidate_id'], 'Satellite': e['satellite_id'], 'Target': e['task_id'],
                'Start (seconds)': e['start_s'], 'Minimum Elevation (degrees)': e['geometry']['min_elevation_deg'],
                'Maximum Off-Nadir Angle (degrees)': e['geometry']['max_off_nadir_deg']} for e in violations]), hide_index=True)
    cloud_config, cloud_frames = scene_cloud_payload(project_root, scene)
    display_scene = {**scene, 'clouds': cloud_config}
    result = _component()(data={'scene': display_scene, 'overlay': overlay,
                               'cloud_frames': cloud_frames, 'height': height, 'i18n': scene_messages()},
                            key='scene_viewer', on_selection_change=lambda: None, height=height)
    selection = result.get('selection')
    if selection:
        st.caption(t('Selected: {} · Simulation time {:.1f} seconds', t(selection.get('id', '—')), selection.get('time_s', 0)))
        task_id = selection.get('task_id')
        if task_id in instance.task_by_id():
            task = instance.task_by_id()[task_id]
            st.write(t('Target {} · Profit {:g} · Time window {:g}–{:g} seconds', task.task_id, task.profit, task.release_s, task.deadline_s))
            st.dataframe(display_frame([asdict(c) for c in instance.candidates if c.task_id == task_id]), hide_index=True)
    if overlay['events']:
        with st.expander(t('Actual Observation Schedule')):
            st.dataframe(display_frame(overlay['events']), hide_index=True)
