"""Filter experiment results and preserve table selection across refreshes."""

from hashlib import sha1

from eos.dashboard.i18n import t
from eos.dashboard.overview import result_identity


def is_noisy_run(run) -> bool:
    """Identify intermediate backup snapshots and unindexed trace folders."""
    run_id = str(run.get('run_id', '')).replace('\\', '/')
    parts = [part.lower() for part in run_id.split('/') if part]
    if any(part.startswith(('before_resume', 'before_parallel'))
           or part in ('negative_control_archive', 'source_before')
           for part in parts):
        return True
    workflow = str(run.get('workflow') or 'Unknown')
    status = str(run.get('status') or 'Unknown')
    return workflow == 'Unknown' and status in ('Running/Incomplete', 'Has trace', 'Unknown')


def filter_design_runs(runs, search='', workflows=(), statuses=(), models=(), *, hide_noise=False):
    """Combine name search and optional metadata filters without changing records."""
    query = search.strip().casefold()
    filters = (('workflow', workflows), ('status', statuses), ('model', models))
    return [run for run in runs
            if (not hide_noise or not is_noisy_run(run))
            and query in str(run.get('run_id', '')).casefold()
            and all(not selected or str(run.get(field) or 'Unknown') in selected
                    for field, selected in filters)]


def select_design_run(st, runs, frame):
    """Resolve a table click against its displayed order, retaining the selected path."""
    paths = [result_identity(run) for run in runs]
    saved_key = 'viewed_design_run_path'
    selected = st.session_state.get(saved_key, st.session_state.get('selected_design_run_path'))
    # Reset row indices when filtering or ranking changes the displayed order.
    digest = sha1('\0'.join(paths).encode('utf-8')).hexdigest()[:12]
    widget_key = 'design_run_table_' + digest

    def remember():
        rows = st.session_state[widget_key]['selection']['rows']
        if rows and 0 <= rows[0] < len(paths):
            st.session_state[saved_key] = paths[rows[0]]
        elif not rows:
            st.session_state.pop(saved_key, None)
            st.session_state.pop('selected_design_run_path', None)

    st.dataframe(frame, width='stretch', hide_index=True, key=widget_key,
                 on_select=remember, selection_mode='single-row')
    if selected not in paths:
        st.info(t('Select an experiment row to view its results.'))
        return None
    st.session_state[saved_key] = selected
    return selected
