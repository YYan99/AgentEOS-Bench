"""面板共享缓存：目录短期复用，实验详情按文件变更失效。"""
from pathlib import Path

import streamlit as st

from eos.dashboard import data


@st.cache_data(show_spinner=False, ttl=5, max_entries=8)
def discover_design_runs(root):
    return data.discover_design_runs(root)


@st.cache_data(show_spinner=False, ttl=5, max_entries=8)
def discover_algorithm_results(root):
    from .overview import benchmark_overview_rows
    return benchmark_overview_rows(root)


def _run_signature(directory):
    root = Path(directory)
    paths = list(root.glob('*.json')) + list(root.glob('*.jsonl'))
    for child in ('requests', 'artifacts'):
        paths.extend((root / child).rglob('*.json'))
    signature = []
    for path in sorted(paths):
        try:
            stat = path.stat()
            signature.append((str(path.relative_to(root)), stat.st_ino,
                              stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size))
        except FileNotFoundError:
            continue
    return tuple(signature)


@st.cache_data(show_spinner=False, max_entries=4)
def _load_design_run(path, signature):
    return data.load_design_run(path)


def load_design_run(path):
    resolved = str(Path(path).resolve())
    return _load_design_run(resolved, _run_signature(resolved))


@st.cache_data(show_spinner=False, ttl=10, max_entries=4)
def load_agenteos_suite(root):
    from .suite_data import load_agenteos_suite as _load
    return _load(root)


def clear_dashboard_cache():
    discover_design_runs.clear()
    discover_algorithm_results.clear()
    _load_design_run.clear()
    load_agenteos_suite.clear()
    from .file_cache import clear_file_cache
    with data._projection_lock:
        clear_file_cache()
        data._projection_state.cache_clear()
        data._cached_run_identity.cache_clear()
