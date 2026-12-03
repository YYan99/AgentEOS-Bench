"""Read-only benchmark comparisons with shared sidebar filters."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from eos.dashboard.benchmark_data import discover_benchmark_batches, load_benchmark_batch
from eos.dashboard.i18n import column_label, display_frame, error_text, t, translated_selectbox, value_label


METRICS = {
    'normalized_profit': ('Normalized Profit', 'mean_normalized_profit', 'normalized_profit'),
    'profit': ('Profit', 'mean_profit', 'total_profit'),
    'valid': ('Valid Rate', 'valid_rate', 'valid'),
    'runtime': ('Runtime (seconds)', 'mean_runtime_s', 'runtime_s'),
    'revisit_completion': ('Revisit Completion Rate', 'mean_revisit_completion_rate', 'revisit_completion_rate'),
}


def _method_frame(rows):
    """Use one method column for both supported result formats."""
    frame = pd.DataFrame(rows)
    frame = frame.drop(columns=['source_method', 'source_algorithm'], errors='ignore')
    if 'algorithm' in frame:
        if 'method' in frame:
            frame['method'] = frame['method'].fillna(frame['algorithm'])
        else:
            frame = frame.rename(columns={'algorithm': 'method'})
    if 'method' in frame:
        frame['method'] = frame['method'].fillna('').astype(str)
        frame = frame.loc[frame['method'] != ''].copy()
    else:
        frame = frame.iloc[0:0].copy()
    return frame


def _has_values(frame, column):
    return column in frame and pd.to_numeric(frame[column], errors='coerce').notna().any()


def render_benchmark_page(results_root, controls, *, batch_path=None, method=None):
    """Render the selected batch and return the number of discovered batches."""
    benchmarks = discover_benchmark_batches(results_root)
    st.subheader(t('Benchmark Evaluation'))
    if not benchmarks:
        st.info(t('metrics.csv or summary.json not yet found in the directory.'))
        return 0

    entries = {item['benchmark_id']: item for item in benchmarks}
    root_key = str(Path(results_root).resolve())
    saved_batches = st.session_state.setdefault('benchmark_selected_batches', {})
    selected = saved_batches.get(root_key)
    st.session_state['selected_benchmark'] = selected if selected in entries else next(iter(entries))

    def remember_batch():
        saved_batches[root_key] = st.session_state['selected_benchmark']

    if batch_path is None:
        with controls:
            batch = st.selectbox(t('Evaluation Batch'), list(entries), key='selected_benchmark',
                                 on_change=remember_batch)
        saved_batches[root_key] = batch
        directory = Path(entries[batch]['path'])
    else:
        directory = Path(batch_path)
    data = load_benchmark_batch(directory)
    for warning in data['warnings']:
        st.warning(error_text(warning))
    summary_frame = _method_frame(data['methods'])
    instance_frame = _method_frame(data['rows'])
    methods = sorted({method for frame in (summary_frame, instance_frame)
                      if 'method' in frame for method in frame['method'] if method})
    if not methods:
        st.info(t('No method results are available in this batch.'))
        return len(benchmarks)

    saved_views = st.session_state.setdefault('benchmark_view_settings', {})
    view_key = str(directory) + ('|' + method if method else '')
    view = saved_views.setdefault(view_key, {'methods': [method] if method in methods else methods, 'metric': None})
    splits = sorted({str(row['split']) for key in ('methods', 'rows') for row in data[key]})
    default_split = 'test' if 'test' in splits else splits[0]
    st.session_state['benchmark_split'] = view.get('split') if view.get('split') in splits else default_split

    def remember_split():
        view['split'] = st.session_state['benchmark_split']

    split_labels = {value: value_label(value) for value in splits}
    with controls:
        split = translated_selectbox(t('Split'), splits, key='benchmark_split',
                                     format_func=split_labels.__getitem__, on_change=remember_split)
    view['split'] = split
    for frame in (summary_frame, instance_frame):
        if 'split' in frame:
            frame.drop(frame.index[frame['split'] != split], inplace=True)
    st.session_state['benchmark_methods'] = [method for method in view['methods'] if method in methods]

    def remember_methods():
        view['methods'] = list(st.session_state['benchmark_methods'])

    with controls:
        selected_methods = st.multiselect(t('Methods to Compare'), methods, key='benchmark_methods',
                                          on_change=remember_methods)
    view['methods'] = list(selected_methods)
    if not selected_methods:
        st.info(t('Select at least one method in the sidebar.'))
        return len(benchmarks)

    for frame in (summary_frame, instance_frame):
        if 'method' in frame:
            frame.drop(frame.index[~frame['method'].isin(selected_methods)], inplace=True)
    available = [key for key, (_, summary_column, instance_column) in METRICS.items()
                 if _has_values(summary_frame, summary_column) or _has_values(instance_frame, instance_column)]
    metric = None
    if available:
        st.session_state['benchmark_metric'] = view['metric'] if view['metric'] in available else available[0]

        def remember_metric():
            view['metric'] = st.session_state['benchmark_metric']

        metric_labels = {key: t(METRICS[key][0]) for key in available}
        with controls:
            metric = translated_selectbox(t('Comparison Metric'), available, key='benchmark_metric',
                                          format_func=metric_labels.__getitem__, on_change=remember_metric)
        view['metric'] = metric

    if not summary_frame.empty:
        st.subheader(t('Method Summary'))
        st.dataframe(display_frame(summary_frame), width='stretch', hide_index=True)
    if metric:
        _, summary_column, instance_column = METRICS[metric]
        if _has_values(summary_frame, summary_column):
            plotted = summary_frame.copy()
            plotted[summary_column] = pd.to_numeric(plotted[summary_column], errors='coerce')
            fig = px.bar(plotted, x='method', y=summary_column,
                         title=t('Comparison by Method: {}', column_label(summary_column)),
                         labels={'method': t('Method'), summary_column: column_label(summary_column)})
            st.plotly_chart(fig, width='stretch')
        else:
            st.info(t('The selected metric has no summary values in this batch.'))

    paired = [row for row in data['paired'] if isinstance(row, dict)
              and row.get('split') == split
              and row.get('design_algorithm') in selected_methods and row.get('baseline') in selected_methods]
    if paired:
        with st.expander(t('Paired Comparison')):
            st.caption(t('Paired comparisons use normalized profit.'))
            st.dataframe(display_frame(pd.DataFrame(paired)), width='stretch', hide_index=True)

    if not instance_frame.empty:
        st.subheader(t('Per-Instance Metrics'))
        st.dataframe(display_frame(instance_frame), width='stretch', hide_index=True)
    if metric:
        if _has_values(instance_frame, instance_column):
            plotted = instance_frame.copy()
            plotted[instance_column] = pd.to_numeric(plotted[instance_column], errors='coerce').astype(float)
            fig = px.box(plotted, x='method', y=instance_column, color='method', points='all',
                         title=t('Comparison by Instance: {}', column_label(instance_column)),
                         labels={'method': t('Method'), instance_column: column_label(instance_column)})
            st.plotly_chart(fig, width='stretch')
        else:
            st.info(t('The selected metric has no per-instance values in this batch.'))
    return len(benchmarks)
