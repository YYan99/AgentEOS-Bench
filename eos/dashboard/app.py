"""Read-only AgentEOS-Bench dashboard for experiment results."""
from pathlib import Path
from datetime import datetime
import sys
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from eos.dashboard.i18n import LANGUAGES, LANGUAGE_KEY, t, value_label, display_frame, error_text, translated_selectbox, translated_radio

st.set_page_config(page_title=t('AgentEOS-Bench Dashboard'), layout='wide')
# Place the native language select beside Deploy; keep its keyboard behavior.
st.html('''
<style>
.st-key-dashboard_language {
    position: fixed;
    top: 0.875rem;
    right: 6.8125rem;
    width: 2rem !important;
    z-index: 999991;
}
[data-testid="stAppDeployButton"] {
    margin-left: 2.5rem;
    anchor-name: --dashboard-deploy;
}
@supports (position-anchor: --dashboard-deploy) {
    .st-key-dashboard_language {
        position-anchor: --dashboard-deploy;
        right: anchor(left, 6.8125rem);
        top: calc(anchor(center, 1.875rem) - 1rem);
    }
}
body:not(:has([data-testid="stAppDeployButton"])) .st-key-dashboard_language {
    right: 3rem;
    top: 0.875rem;
}
.st-key-dashboard_language [role="group"]:hover {
    background: rgb(128 128 128 / 0.1);
}
.st-key-dashboard_language [role="group"]:focus-within {
    outline: 2px solid currentColor;
    outline-offset: 2px;
}
.st-key-dashboard_language [role="group"] {
    position: relative;
    height: 2rem;
    min-height: 2rem;
    padding: 0;
    border: 0;
    background: transparent;
}
.st-key-dashboard_language [role="group"]::before {
    content: "";
    position: absolute;
    inset: 0.375rem;
    pointer-events: none;
    background: currentColor;
    mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath d='m12.87 15.07-2.54-2.51.03-.03c1.74-1.94 2.98-4.17 3.71-6.53H17V4h-7V2H8v2H1v1.99h11.17C11.5 7.92 10.44 9.75 9 11.35 8.07 10.32 7.3 9.19 6.69 8H4.69c.73 1.63 1.73 3.17 2.98 4.56L2.58 17.58 4 19l5-5 3.11 3.11.76-2.04zM18.5 10h-2L12 22h2l1.12-3h4.75L21 22h2l-4.5-12zm-2.62 7 1.62-4.33L19.12 17h-3.24z'/%3E%3C/svg%3E") center / contain no-repeat;
}
.st-key-dashboard_language input {
    width: 2rem;
    padding: 0;
    color: transparent;
    caret-color: transparent;
    cursor: pointer;
}
.st-key-dashboard_language [role="group"] button {
    display: none;
}
[data-testid="stSelectboxVirtualDropdown"]:has(> [aria-label="Language / 语言"]) {
    min-width: 10rem;
}
/* Keep stale content readable during refresh without changing disabled controls. */
[data-testid="stElementContainer"][data-stale="true"],
[data-testid="stExpander"] > details > summary,
[data-testid="stExpander"] > div {
    opacity: 1 !important;
    transition: none !important;
}
</style>
''')
st.selectbox('Language / 语言', tuple(LANGUAGES), label_visibility='collapsed',
             format_func=LANGUAGES.__getitem__, key=LANGUAGE_KEY, width=32)
from eos.dashboard.data import call_view, evolution_table_events, schedule_record_notice
from eos.dashboard.cache import discover_design_runs, discover_algorithm_results, load_design_run, clear_dashboard_cache
from eos.dashboard.selection import filter_design_runs, select_design_run
from eos.dashboard.overview import overview_table_rows, result_identity
from eos.dashboard.suite_data import default_results_root

def _run_filter(widget, label, key, *, options=None, default=None, **kwargs):
    """Retain sidebar filters while their page is not mounted."""
    saved = st.session_state.setdefault('run_filter_values', {})
    value = st.session_state.get(key, saved.get(key, default))
    if options is not None:
        value = [item for item in value if item in options]
    st.session_state[key] = value

    def remember():
        saved[key] = st.session_state[key]

    if options is None:
        value = widget(label, key=key, on_change=remember, **kwargs)
    else:
        value = widget(label, options, key=key, on_change=remember, **kwargs)
    saved[key] = value
    return value


st.title(t('AgentEOS-Bench Dashboard'))
if 'dashboard_page' not in st.session_state and 'viewed_design_run_path' in st.session_state:
    st.session_state['dashboard_page'] = 'runs'
with st.sidebar:
    st.header(t('Results'))
    page_labels = {
        'suite': t('AgentEOS-Bench'),
        'runs': t('Experiment Results'),
        'benchmarks': t('Benchmark Comparison'),
        'scene': t('3D Playback'),
    }
    page = translated_radio(t('View'), list(page_labels), format_func=page_labels.__getitem__,
                            key='dashboard_page', label_visibility='collapsed')
    st.divider()
    sidebar_controls = st.container()
    st.divider()
    sidebar_status = st.empty()
    if st.button(t('Refresh Results'), width='stretch', key='refresh_results'):
        clear_dashboard_cache()
        st.rerun()
    with st.expander(t('Data Settings'), expanded=False):
        results_root = st.text_input(t('Results root directory'), value=str(default_results_root(PROJECT_ROOT)), key='results_root')
        auto_refresh = st.checkbox(t('Auto-refresh Design Run'), value=True, key='auto_refresh')
        interval_labels = {value: t('{} seconds', value) for value in (2, 5, 10, 30)}
        refresh_interval = translated_selectbox(t('Refresh Interval'), list(interval_labels), index=1,
                                               format_func=interval_labels.__getitem__, key='refresh_interval')
root = Path(results_root).expanduser()
if not root.is_dir():
    st.warning(t('Result directory does not exist or is not a directory: {}. Select an existing results directory in Data Settings.', root))
indexed_at = datetime.now().astimezone().strftime('%H:%M:%S %z')

if page == 'suite':
    from eos.dashboard.suite_view import render_suite_page
    loaded_cells = render_suite_page(root, sidebar_controls)
    sidebar_status.caption(t('{} suite cells · Indexed at {}', loaded_cells, indexed_at))
elif page == 'runs':
    indexed_runs = discover_design_runs(root) + discover_algorithm_results(root)
    with sidebar_controls:
        st.subheader(t('Filter Experiments'))
        search = _run_filter(st.text_input, t('Search experiment names'), 'run_search', default='')
        filter_values = {}
        for field, label, key in (('workflow', 'Algorithm', 'run_workflows'), ('status', 'Status', 'run_statuses')):
            options = sorted({str(run.get(field) or 'Unknown') for run in indexed_runs})
            filter_values[field] = _run_filter(st.multiselect, t(label), key, options=options, default=[],
                                               format_func=value_label, placeholder=t('All'))
        with st.expander(t('More Filters'), expanded=False):
            options = sorted({str(run.get('model') or 'Unknown') for run in indexed_runs})
            filter_values['model'] = _run_filter(st.multiselect, t('Model'), 'run_models', options=options,
                                                default=[], placeholder=t('All'))
            hide_noise = _run_filter(st.checkbox, t('Hide backups and unindexed snapshots'), 'hide_run_noise', default=True)
    sidebar_status.caption(t('{} experiments · Indexed at {}', len(indexed_runs), indexed_at))

    selected_result = st.session_state.get('viewed_design_run_path', '')
    benchmark_selected = selected_result.startswith('benchmark:')
    refresh_results = (lambda function: function) if benchmark_selected else (
        st.fragment(run_every=refresh_interval if auto_refresh else None))

    @refresh_results
    def _render_design_runs():
        live_runs = discover_design_runs(root) + discover_algorithm_results(root)
        if not live_runs:
            st.info(t('No saved design runs or algorithm results were found in this directory.'))
            return
        live_runs = filter_design_runs(
            live_runs, search, filter_values['workflow'], filter_values['status'],
            filter_values['model'], hide_noise=bool(hide_noise),
        )
        if not live_runs:
            st.info(t('No experiments match the current filters.'))
            return
        st.subheader(t('Experiment Results'))
        table_rows = overview_table_rows(live_runs)
        overview = pd.DataFrame(table_rows)
        if 'Validation Score' in overview.columns:
            norm_sort = pd.to_numeric(overview['Validation Score'], errors='coerce').map(
                lambda v: (v if v <= 1.5 else v * 1e-6) if pd.notna(v) else float('nan')
            )
            overview = overview.assign(_sort_score=norm_sort).sort_values(
                '_sort_score', ascending=False, na_position='last'
            ).drop(columns=['_sort_score'])
        ordered_runs = [live_runs[index] for index in overview.index]
        selected_path = select_design_run(st, ordered_runs, display_frame(overview))
        if selected_path is None:
            return
        selected = next(item for item in live_runs if result_identity(item) == selected_path)
        if selected.get('kind') == 'benchmark' and not benchmark_selected:
            # Sidebar widgets must be created by a full page run, not a timed fragment.
            st.rerun(scope='app')
        st.subheader(t('Selected Experiment'))
        st.caption(selected['run_id'])
        if selected.get('kind') == 'benchmark':
            st.session_state['viewed_benchmark_path'] = selected['path']
            st.session_state['viewed_benchmark_method'] = selected['workflow']
            st.caption(t('Saved results only. Training, validation, and test records are displayed separately.'))

            def open_playback():
                st.session_state['dashboard_page'] = 'scene'
                st.session_state['scene_source'] = 'benchmarks'

            st.button(t('Open 3D Playback'), key='open_benchmark_playback', on_click=open_playback)
            from eos.dashboard.benchmark import render_benchmark_page
            render_benchmark_page(root, sidebar_controls, batch_path=selected['path'], method=selected['workflow'])
            return
        st.session_state.pop('viewed_benchmark_path', None)
        st.session_state.pop('viewed_benchmark_method', None)
        run = load_design_run(selected_path)
        result = run.get('result', {})
        metadata = result.get('metadata', {}) if isinstance(result.get('metadata'), dict) else {}
        metric_cols = st.columns(6)
        metric_cols[0].metric(t('Workflow'), value_label(run.get('workflow', 'Unknown')))
        metric_cols[1].metric(t('Status'), value_label(run.get('status', 'Unknown')))
        metric_cols[2].metric(t('LLM Calls'), run.get('calls', 0))
        metric_cols[3].metric(t('Generations Started'), run.get('generations', 0))
        metric_cols[4].metric(t('Candidate Evaluations'), run.get('evaluations', 0))
        elapsed = run.get('elapsed_s')
        metric_cols[5].metric(t('Duration'), t('{:.2f} seconds', elapsed) if isinstance(elapsed, (int, float)) else '—')
        st.caption(t('Task: {} · Provider: {} · Model: {} · Seed: {}').format(run.get('task', ''), run.get('provider', ''), run.get('model', ''), run.get('seed', '—')))
        fitness_cols = st.columns(2)
        fitness_cols[0].metric(t('Training Fitness'), run.get('training_fitness', '—'))
        fitness_cols[1].metric(t('Validation Fitness'), run.get('validation_fitness', '—'))
        for warning in run.get('warnings', []):
            st.warning(error_text(warning))
        history = run.get('score_history', [])
        evolution_events = [event for event in run.get('events', []) if event.get('type') in
                            ('evolution_operator', 'candidate_registration', 'population_update', 'duplicate_candidate')]
        with st.expander(t('EoH evolution: parents, duplicates, and population updates'), expanded=False):
            if evolution_events:
                updates = [event for event in evolution_events if event['type'] == 'population_update']
                st.caption(t('Recorded population updates: {}. Initialization counts as one update. Older runs may not record this event.').format(len(updates)))
                st.caption(t('Candidate operations and scores are merged by generation, proposal, and call number. Unregistered candidates have no score.'))
                st.dataframe(display_frame(pd.DataFrame([{
                    'Event': event['type'], 'Generation': event.get('generation'), 'Call': event.get('call'),
                    'Proposal': event.get('proposal_id'),
                    'Operator': event.get('operator'), 'Parents': ', '.join(event.get('parent_ids', [])),
                    'Parent Pool Size': event.get('parent_pool_size'), 'Code': event.get('artifact_id'),
                    'Score': event.get('score'), 'Decision': {
                        'accepted': 'Pending selection', 'invalid': 'Invalid code',
                        'duplicate_source': 'Duplicate source', 'duplicate_score': 'Duplicate score'
                    }.get(event.get('reason'), event.get('reason')),
                    'Population Size': event.get('retained_count')
                } for event in evolution_table_events(evolution_events)])), hide_index=True, width='stretch')
                st.json(evolution_events)
            else:
                st.info(t('No evolution events recorded. For older runs, inspect the original trace.'))
        if history:
            history_frame = pd.DataFrame(history)
            history_frame['evaluation'] = pd.to_numeric(history_frame['evaluation'], errors='coerce')
            fig = make_subplots(specs=[[{'secondary_y': True}]])
            for split, group in history_frame.groupby('split', sort=False):
                for column, label, dash in [('score', 'Candidate score', 'solid'), ('best_so_far', 'Best score so far', 'dash')]:
                    fig.add_trace(go.Scatter(x=group['evaluation'], y=group[column], mode='lines+markers',
                        name=f'{value_label(split)} · {t(label)}', line={'dash': dash},
                        hovertemplate=t('Evaluation %{x}<br>Score %{y:.4f}<extra>%{fullData.name}</extra>')), secondary_y=False)
                fig.add_trace(go.Scatter(x=group['evaluation'], y=group['runtime_s'], mode='lines+markers',
                    name=f"{value_label(split)} · {t('Runtime')}", line={'dash': 'dot'}, connectgaps=False,
                    hovertemplate=t('Evaluation %{x}<br>Runtime %{y:.3f} s<extra>%{fullData.name}</extra>')), secondary_y=True)
            fig.update_layout(title=t('Candidate score, best score so far, and runtime'), hovermode='x unified')
            fig.update_xaxes(title_text=t('Evaluation number'))
            fig.update_yaxes(title_text=t('Score / normalized profit'), secondary_y=False, range=[0, None], autorange='max')
            fig.update_yaxes(title_text=t('Runtime (seconds)'), secondary_y=True, range=[0, None], autorange='max')
            st.plotly_chart(fig, width='stretch')
            st.caption(t('Runtime is the recorded mean per-instance evaluation time. Missing times are left blank; LLM generation time is excluded.'))
            generation_frame = history_frame.copy()
            generation_frame['generation'] = pd.to_numeric(generation_frame['generation'], errors='coerce')
            generation_frame = generation_frame.dropna(subset=['generation'])
            if not generation_frame.empty:
                best_indices = generation_frame.groupby(['split', 'generation'])['best_so_far'].idxmax()
                generation_history = generation_frame.loc[best_indices].sort_values(['split', 'generation']).copy()
                generation_history['best_call_label'] = generation_history['best_call'].map(
                    lambda value: t('First achieved at call {}', int(value)) if pd.notna(value) else t('The call that achieved this score was not recorded'))
                generation_history['split'] = generation_history['split'].map(value_label)
                generation_fig = px.line(
                    generation_history, x='generation', y='best_so_far', color='split', markers=True,
                    title=t('Best score by generation'), custom_data=['best_call_label'],
                    labels={'generation': t('Generation'), 'best_so_far': t('Best score so far'), 'split': t('Split')})
                generation_fig.update_traces(hovertemplate=t('Generation %{x}<br>Best score %{y:.4f}<br>%{customdata[0]}<extra>%{fullData.name}</extra>'))
                generation_fig.update_xaxes(tickmode='linear', tick0=0, dtick=1)
                generation_fig.update_layout(hovermode='x unified')
                st.plotly_chart(generation_fig, width='stretch')
            else:
                st.info(t('This run has no generation records; the score-by-generation chart is unavailable.'))
            st.dataframe(display_frame(history_frame), width='stretch', hide_index=True)
        else:
            st.info(t('No plottable candidate evaluation scores in the trace; you can still view call records and final results.'))
        calls = run.get('llm_calls', [])
        with st.expander(t('LLM call details: prompts, generated code, and schedules'), expanded=False):
            request_numbers = sorted({int(p.stem) for p in (Path(run['path']) / 'requests').glob('*.json') if p.stem.isdigit()})
            if request_numbers:
                generations = {}
                current_generation = None
                for event in run.get('events', []):
                    if event.get('type') == 'generation':
                        current_generation = event.get('generation')
                    if event.get('type') in ('llm_call', 'llm_error'):
                        generations[event.get('call')] = current_generation
                call_labels = {value: t('LLM call {} · Generation {}', value,
                    generations.get(value) if generations.get(value) is not None else t('Unknown')) for value in request_numbers}
                call_number = translated_selectbox(t('Select LLM Call'), request_numbers,
                    format_func=call_labels.__getitem__,
                    key='detail_call_' + run['path'])
                details = call_view(run, call_number)
                prompt_tab, code_tab, schedule_tab = st.tabs([t('Input Prompts'), t('Model Response and Code'), t('Schedule Results')])
                with prompt_tab:
                    for message_index, message in enumerate(details.get('messages', []), 1):
                        st.caption(t('Message {} · {}').format(message_index, value_label(message.get('role', 'unknown'))))
                        content = message.get('content', '')
                        if isinstance(content, str):
                            st.code(content, language=None)
                        else:
                            st.json(content)
                    if not details.get('messages'):
                        st.info(t('No readable prompts were saved for this call.'))
                with code_tab:
                    if details['explanation']:
                        st.caption(t('Explanation in the model response'))
                        st.text(details['explanation'])
                    for code in details['code_blocks']:
                        st.code(code.strip(), language='python')
                    if not details['code_blocks']:
                        st.info(t('No standalone Python code was extracted from this response.'))
                with schedule_tab:
                    evaluations = details['evaluations']
                    if not evaluations:
                        st.info(t('No evaluations recorded for this call yet.'))
                    for event in evaluations:
                        st.caption(t('Evaluation {} · {} · Score: {} · Valid: {}').format(
                            event.get('evaluation', '—'), value_label(event.get('split', 'train')),
                            event.get('mean_reward', event.get('fitness', '—')), value_label(event.get('valid', '—'))))
                        if event.get('error'):
                            st.error(event['error'])
                    for row in details['schedules']:
                        if row.get('record_origin') == 'replay':
                            st.info(t('Replay result (new execution): {}', row.get('replay_id', '')))
                        st.markdown(t('**{} · {} · Evaluation {}**').format(row.get('instance_id', ''), value_label(row.get('split', '')), row.get('evaluation', '—')))
                        runtime = pd.to_numeric(row.get('runtime_s'), errors='coerce')
                        runtime_text = t('{:.3f} seconds', runtime) if pd.notna(runtime) else t('Not recorded')
                        st.caption(t('Valid: {} · Profit: {} · Observations: {} · Runtime: {}').format(value_label(row.get('valid')), row.get('raw_reward'), row.get('selected_count'), runtime_text))
                        if row.get('error'):
                            st.error(row['error'])
                        schedule = row.get('schedule')
                        if schedule is None:
                            st.info(t(schedule_record_notice(row)))
                        elif schedule.get('observations'):
                            st.dataframe(display_frame(pd.DataFrame(schedule['observations']).rename(columns={
                                'candidate_id': 'Candidate ID', 'task_id': 'Task', 'satellite_id': 'Satellite',
                                'start_s': 'Start (seconds)', 'end_s': 'End (seconds)'})), width='stretch', hide_index=True)
                        elif schedule.get('selected_candidate_ids'):
                            st.json(schedule)
                        else:
                            st.info(t('The code returned an empty schedule.'))
            else:
                st.info(t('No saved LLM requests yet.'))
        with st.expander(t('LLM Calls and Usage'), expanded=False):
            if calls:
                st.caption(t('Usage uses provider-reported values when available. Otherwise, text is estimated at one token per four ASCII characters or one non-ASCII character, excluding chat template overhead. Estimates are not actual tokenization or billing counts.'))
                call_frame = pd.DataFrame(calls)
                if 'stage' in call_frame:
                    call_frame['stage'] = call_frame['stage'].map(value_label)
                st.dataframe(display_frame(call_frame), width='stretch', hide_index=True)
                if 'runtime_s' in call_frame and call_frame['runtime_s'].notna().any():
                    fig = px.bar(call_frame, x='call', y='runtime_s', color='stage', title=t('Runtime per call'), labels={'call': t('Call number'), 'runtime_s': t('Duration (seconds)'), 'stage': t('Stage')})
                    st.plotly_chart(fig, width='stretch')
            else:
                st.info(t('No call usage records yet.'))
    _render_design_runs()
elif page == 'benchmarks':
    from eos.dashboard.benchmark import render_benchmark_page
    count = render_benchmark_page(root, sidebar_controls)
    sidebar_status.caption(t('{} evaluation batches · Indexed at {}', count, indexed_at))
else:
    from eos.dashboard.scene import render_scene_page
    render_scene_page(PROJECT_ROOT, root, controls=sidebar_controls)
    sidebar_status.caption(t('Indexed at {}', indexed_at))
