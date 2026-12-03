"""Interactive AgentEOS-Bench views for paper figures, tables, and solver inspection."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from eos.dashboard.cache import load_agenteos_suite
from eos.dashboard.i18n import display_frame, t, translated_radio, translated_selectbox, value_label
from eos.dashboard.suite_data import load_solver_source


STUDIES = (
    "main",
    "unseen",
    "transfer",
    "ablations",
    "solvers",
)


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8-sig")


def _open_suite_playback(scale: str, method: str, split: str = "development", instance_id: str | None = None):
    st.session_state["dashboard_page"] = "scene"
    st.session_state["scene_source"] = "suite"
    st.session_state["scene_suite_scale"] = scale
    st.session_state["scene_suite_split"] = split
    st.session_state["scene_suite_method"] = method
    if instance_id:
        st.session_state["scene_suite_instance"] = instance_id


def _open_design_trace(design_path: str):
    st.session_state["viewed_design_run_path"] = design_path
    st.session_state["dashboard_page"] = "runs"


def _matrix_frame(cells, scales, methods, metric_key):
    scale_ids = [s["id"] for s in scales]
    lookup = {(c["scale"], c["method"]): c for c in cells}
    rows = []
    for m in methods:
        m_id = m["id"]
        row = {"Method": m["label"], "Family": t(m["family"])}
        values = []
        for sid in scale_ids:
            cell = lookup.get((sid, m_id), {})
            val = cell.get(metric_key)
            if metric_key == "combined":
                j = cell.get("mean_normalized_profit_pct")
                rt = cell.get("mean_runtime_s")
                row[sid] = f"{j:.2f}% ({rt:.2f}s)" if (j is not None and rt is not None) else "—"
            else:
                row[sid] = round(val, 2) if isinstance(val, (int, float)) else None
                if isinstance(val, (int, float)):
                    values.append(val)
        if metric_key != "combined":
            row[t("6-Scale Mean")] = round(sum(values) / len(values), 2) if values else None
        rows.append(row)
    return pd.DataFrame(rows)


def _render_main_study(suite, controls):
    scales = suite["scales"]
    scale_ids = [s["id"] for s in scales]
    methods = suite["methods"]
    color_map = {m["label"]: m["color"] for m in methods}
    cells = suite["main_cells"]
    instances = suite["main_instances"]

    matrix_metrics = {
        "mean_normalized_profit_pct": t("Normalized Reward (%)"),
        "mean_runtime_s": t("Mean Runtime (seconds)"),
        "combined": t("Reward (%) and Runtime (s)"),
        "reward_gap_to_best_pp": t("Mean Reward Gap to Best (pp)"),
        "worst_instance_gap_pp": t("Worst-Instance Gap (pp)"),
        "mean_profit": t("Mean Profit"),
    }
    with controls:
        metric_choice = translated_selectbox(
            t("Matrix Metric"),
            list(matrix_metrics),
            format_func=matrix_metrics.__getitem__,
            key="suite_main_metric",
        )
        focus_scale = translated_selectbox(
            t("Inspect Scale"),
            scale_ids,
            key="suite_main_scale",
        )

    # Top summary metrics
    llm_means = {}
    for m in methods:
        m_cells = [c for c in cells if c["method"] == m["id"] and c["mean_normalized_profit_pct"] is not None]
        if m_cells:
            llm_means[m["label"]] = (
                sum(c["mean_normalized_profit_pct"] for c in m_cells) / len(m_cells),
                sum(c["mean_runtime_s"] for c in m_cells if c["mean_runtime_s"] is not None) / len(m_cells),
            )
    kpi_cols = st.columns(4)
    kpi_cols[0].metric(t("Benchmark Scales"), f"{len(scales)} ({sum(s['dev_instances'] for s in scales)} {t('Instances')})")
    kpi_cols[1].metric(t("Compared Methods"), str(len(methods)))
    if "DeepSeek + DSH" in llm_means:
        kpi_cols[2].metric(
            t("Best 6-Scale Mean Reward"),
            f"{llm_means['DeepSeek + DSH'][0]:.2f}%",
            "DeepSeek + DSH",
        )
    if "Qwen3.8-27B + DSH" in llm_means:
        kpi_cols[3].metric(
            t("Qwen + DSH 6-Scale Mean"),
            f"{llm_means['Qwen3.8-27B + DSH'][0]:.2f}% · {llm_means['Qwen3.8-27B + DSH'][1]:.2f}s",
        )

    st.markdown(f"#### {t('Main Scheduling Results Across Six Scales')}")
    matrix = _matrix_frame(cells, scales, methods, metric_choice)
    st.dataframe(matrix.rename(columns={"Method": t("Method"), "Family": t("Method Family")}), width="stretch", hide_index=True)

    dl_col1, dl_col2, _ = st.columns([1, 1, 2])
    dl_col1.download_button(
        t("Export Summary CSV"),
        data=_csv_bytes(pd.DataFrame(cells)),
        file_name="agenteos_main_6scale_summary.csv",
        mime="text/csv",
        key="dl_main_summary",
    )
    inst_export = pd.DataFrame([{k: v for k, v in r.items() if k != "schedule"} for r in instances])
    dl_col2.download_button(
        t("Export Per-Instance CSV"),
        data=_csv_bytes(inst_export),
        file_name="agenteos_main_per_instance.csv",
        mime="text/csv",
        key="dl_main_instances",
    )

    # Interactive Figure 3: Solver performance scatter + 3-panel development cost
    st.markdown(f"#### {t('Performance and Development Cost Overview')}")
    avg_rows = []
    for m in methods:
        sub = [c for c in cells if c["method"] == m["id"] and c["mean_normalized_profit_pct"] is not None]
        if not sub:
            continue
        dev_h = [c["dev_hours"] for c in sub if c["dev_hours"] is not None]
        evals = [c["formal_evaluations"] for c in sub if c["formal_evaluations"] is not None]
        toks = [c["tokens_m"] for c in sub if c["tokens_m"] is not None]
        avg_rows.append({
            "method": m["id"],
            "method_label": m["label"],
            "family": t(m["family"]),
            "is_llm": m["is_llm"],
            "color": m["color"],
            "reward_pct": sum(c["mean_normalized_profit_pct"] for c in sub) / len(sub),
            "runtime_s": sum(c["mean_runtime_s"] for c in sub if c["mean_runtime_s"] is not None) / len(sub),
            "dev_hours": sum(dev_h) / len(dev_h) if dev_h else None,
            "formal_evaluations": sum(evals) / len(evals) if evals else None,
            "tokens_m": sum(toks) / len(toks) if toks else None,
        })
    avg_df = pd.DataFrame(avg_rows)
    if not avg_df.empty:
        col_perf, col_cost = st.columns([1.05, 1.25])
        with col_perf:
            fig_scatter = px.scatter(
                avg_df,
                x="runtime_s",
                y="reward_pct",
                color="method_label",
                symbol="family",
                text="method_label",
                log_x=True,
                color_discrete_map=color_map,
                title=t("6-Scale Mean Reward vs. Mean Runtime (Log Scale)"),
                labels={
                    "runtime_s": t("Mean Runtime per Instance (s, log)"),
                    "reward_pct": t("Mean Normalized Reward (%)"),
                    "method_label": t("Method"),
                    "family": t("Method Family"),
                },
            )
            fig_scatter.update_traces(textposition="top center", marker={"size": 11})
            fig_scatter.update_layout(showlegend=False, height=430)
            st.plotly_chart(fig_scatter, width="stretch")

        with col_cost:
            llm_df = avg_df[avg_df["is_llm"]].sort_values("reward_pct", ascending=True).copy()
            if not llm_df.empty:
                fig_cost = make_subplots(
                    rows=1,
                    cols=3,
                    shared_yaxes=True,
                    subplot_titles=(
                        t("Dev Time (hours)"),
                        t("Formal Evals K (log)"),
                        t("Tokens (millions)"),
                    ),
                    horizontal_spacing=0.08,
                )
                bar_colors = [color_map.get(lbl, "#487CB2") for lbl in llm_df["method_label"]]
                fig_cost.add_trace(
                    go.Bar(
                        y=llm_df["method_label"],
                        x=llm_df["dev_hours"],
                        orientation="h",
                        marker_color=bar_colors,
                        text=[f"{v:.2f}" for v in llm_df["dev_hours"]],
                        textposition="auto",
                        name=t("Dev Time (hours)"),
                    ),
                    row=1,
                    col=1,
                )
                fig_cost.add_trace(
                    go.Bar(
                        y=llm_df["method_label"],
                        x=llm_df["formal_evaluations"],
                        orientation="h",
                        marker_color=bar_colors,
                        text=[f"{v:.1f}" for v in llm_df["formal_evaluations"]],
                        textposition="auto",
                        name=t("Formal Evals K (log)"),
                    ),
                    row=1,
                    col=2,
                )
                fig_cost.add_trace(
                    go.Bar(
                        y=llm_df["method_label"],
                        x=llm_df["tokens_m"],
                        orientation="h",
                        marker_color=bar_colors,
                        text=[f"{v:.2f}" for v in llm_df["tokens_m"]],
                        textposition="auto",
                        name=t("Tokens (millions)"),
                    ),
                    row=1,
                    col=3,
                )
                fig_cost.update_xaxes(type="log", row=1, col=2)
                fig_cost.update_layout(
                    title=t("6-Scale Mean Development Cost (LLM Methods)"),
                    showlegend=False,
                    height=430,
                )
                st.plotly_chart(fig_cost, width="stretch")

    # Interactive Figure 4: LLM per-scale metric heatmap + Per-scale instance drilldown
    st.markdown(f"#### {t('Scale Trends and Per-Instance Breakdown')}")
    tab_heat, tab_scale, tab_eff, tab_cpsat = st.tabs([
        t("LLM Metric Heatmaps by Scale"),
        t("Single-Scale Instance Breakdown ({})", focus_scale),
        t("Development Cost Table by Scale"),
        t("60 s CP-SAT Exact Comparison"),
    ])

    with tab_heat:
        llm_order = ["DeepSeek + DSH", "Qwen3.8-27B + DSH", "FunSearch", "EoH", "ReEvo", "AgentAD"]
        llm_cells = {(c["scale"], c["method_label"]): c for c in cells if c["is_llm"]}
        heat_specs = [
            ("reward_gap_to_best_pp", t("Mean Reward Gap to Best (pp)"), ".2f"),
            ("mean_runtime_s", t("Mean Runtime (seconds)"), ".2f"),
            ("dev_hours", t("Dev Time (hours)"), ".2f"),
            ("tokens_m", t("Tokens (millions)"), ".2f"),
            ("worst_instance_gap_pp", t("Worst-Instance Gap (pp)"), ".2f"),
            ("formal_evaluations", t("Formal Evaluations K"), ".0f"),
        ]
        fig_heat = make_subplots(
            rows=2,
            cols=3,
            shared_yaxes=True,
            subplot_titles=[label for _, label, _ in heat_specs],
            horizontal_spacing=0.06,
            vertical_spacing=0.14,
        )
        for idx, (field, label, fmt) in enumerate(heat_specs):
            r_idx = idx // 3 + 1
            c_idx = idx % 3 + 1
            z_vals = []
            text_vals = []
            for m_lbl in llm_order:
                row_z = []
                row_t = []
                for sid in scale_ids:
                    v = llm_cells.get((sid, m_lbl), {}).get(field)
                    row_z.append(v)
                    row_t.append(format(v, fmt) if isinstance(v, (int, float)) else "—")
                z_vals.append(row_z)
                text_vals.append(row_t)
            fig_heat.add_trace(
                go.Heatmap(
                    z=z_vals,
                    x=scale_ids,
                    y=llm_order,
                    text=text_vals,
                    texttemplate="%{text}",
                    colorscale="YlOrRd",
                    showscale=False,
                    name=label,
                ),
                row=r_idx,
                col=c_idx,
            )
            fig_heat.update_yaxes(autorange="reversed", row=r_idx, col=c_idx)
        fig_heat.update_layout(height=540)
        st.plotly_chart(fig_heat, width="stretch")

    with tab_scale:
        scale_inst = [r for r in instances if r["scale"] == focus_scale and r["normalized_profit_pct"] is not None]
        if scale_inst:
            inst_df = pd.DataFrame(scale_inst)
            c1, c2 = st.columns(2)
            with c1:
                fig_box = px.box(
                    inst_df,
                    x="method_label",
                    y="normalized_profit_pct",
                    color="method_label",
                    points="all",
                    color_discrete_map=color_map,
                    hover_data=["instance_id", "profit", "runtime_s"],
                    title=t("Per-Instance Normalized Reward on {}", focus_scale),
                    labels={"method_label": t("Method"), "normalized_profit_pct": t("Normalized Reward (%)")},
                )
                fig_box.update_layout(showlegend=False, height=390)
                st.plotly_chart(fig_box, width="stretch")
            with c2:
                fig_rt = px.bar(
                    inst_df,
                    x="method_label",
                    y="runtime_s",
                    color="instance_id",
                    barmode="group",
                    title=t("Per-Instance Runtime on {}", focus_scale),
                    labels={"method_label": t("Method"), "runtime_s": t("Runtime (seconds)"), "instance_id": t("Instance ID")},
                )
                fig_rt.update_layout(height=390)
                st.plotly_chart(fig_rt, width="stretch")

            playable = [r for r in scale_inst if r["has_schedule"]]
            if playable:
                p_col1, p_col2, p_col3 = st.columns([1.2, 1.5, 1])
                p_methods = sorted({r["method"]: r["method_label"] for r in playable}.items(), key=lambda kv: kv[1])
                pm_labels = dict(p_methods)
                chosen_m = p_col1.selectbox(
                    t("Method for 3D Playback"),
                    list(pm_labels),
                    format_func=pm_labels.__getitem__,
                    key="suite_play_method_" + focus_scale,
                )
                p_insts = [r["instance_id"] for r in playable if r["method"] == chosen_m]
                chosen_i = p_col2.selectbox(
                    t("Instance for 3D Playback"),
                    p_insts,
                    key="suite_play_inst_" + focus_scale,
                )
                p_col3.write("")
                p_col3.button(
                    t("Open 3D Playback"),
                    key="btn_suite_play_" + focus_scale,
                    width="stretch",
                    on_click=_open_suite_playback,
                    args=(focus_scale, chosen_m, "development", chosen_i),
                )

            clean_cols = ["instance_id", "method_label", "valid", "profit", "normalized_profit_pct", "runtime_s", "has_schedule"]
            st.dataframe(
                display_frame(inst_df[clean_cols].rename(columns={
                    "method_label": "Method",
                    "normalized_profit_pct": "Normalized Reward (%)",
                    "has_schedule": "Saved Schedule",
                })),
                width="stretch",
                hide_index=True,
            )

    with tab_eff:
        eff_rows = [
            {
                "Scale": c["scale"],
                "Method": c["method_label"],
                "Formal Evaluations K": c["formal_evaluations"],
                "Dev Time": c["dev_time"],
                "Dev Time (hours)": round(c["dev_hours"], 2) if c["dev_hours"] is not None else None,
                "Tokens (millions)": c["tokens_m"],
                "Normalized Reward (%)": round(c["mean_normalized_profit_pct"], 2) if c["mean_normalized_profit_pct"] is not None else None,
                "Mean Runtime (seconds)": round(c["mean_runtime_s"], 2) if c["mean_runtime_s"] is not None else None,
            }
            for c in cells if c["is_llm"]
        ]
        eff_df = pd.DataFrame(eff_rows)
        st.dataframe(display_frame(eff_df), width="stretch", hide_index=True)

    with tab_cpsat:
        cpsat_sum = suite["cpsat_summary"]
        if cpsat_sum:
            cp_df = pd.DataFrame([
                {
                    "Scale": r["scale"],
                    "CP-SAT Mean Profit": round(r["cpsat_mean_profit"], 1),
                    "CP-SAT Runtime (s)": round(r["cpsat_mean_runtime_s"], 2),
                    "CP-SAT 60s Hits": r["cpsat_60s_hits"],
                    "DeepSeek + DSH Profit": round(r["deepseek_mean_profit"], 1) if r["deepseek_mean_profit"] is not None else None,
                    "DeepSeek + DSH Runtime (s)": round(r["deepseek_mean_runtime_s"], 2) if r["deepseek_mean_runtime_s"] is not None else None,
                    "Discrete Grid Bound": round(r["discrete_upper_bound"], 1),
                    "Continuous Bound": round(r["continuous_upper_bound"], 1),
                }
                for r in cpsat_sum
            ])
            st.dataframe(display_frame(cp_df), width="stretch", hide_index=True)
            st.download_button(
                t("Export CP-SAT CSV"),
                data=_csv_bytes(pd.DataFrame(suite["cpsat_rows"])),
                file_name="agenteos_cpsat_comparison.csv",
                mime="text/csv",
                key="dl_cpsat",
            )
            with st.expander(t("Per-Instance CP-SAT Bounds")):
                st.dataframe(display_frame(pd.DataFrame(suite["cpsat_rows"])), width="stretch", hide_index=True)
        else:
            st.info(t("No CP-SAT comparison records found in the current results directory."))


def _render_unseen_study(suite, controls):
    scales = suite["scales"]
    scale_ids = [s["id"] for s in scales]
    methods = suite["methods"]
    color_map = {m["label"]: m["color"] for m in methods}
    cells = suite["unseen_cells"]
    instances = suite["unseen_instances"]

    matrix_metrics = {
        "mean_normalized_profit_pct": t("Normalized Reward (%)"),
        "mean_runtime_s": t("Mean Runtime (seconds)"),
        "combined": t("Reward (%) and Runtime (s)"),
        "generalization_delta_pp": t("Unseen Minus Dev Shift (pp)"),
    }
    with controls:
        metric_choice = translated_selectbox(
            t("Matrix Metric"),
            list(matrix_metrics),
            format_func=matrix_metrics.__getitem__,
            key="suite_unseen_metric",
        )
        focus_scale = translated_selectbox(
            t("Inspect Scale"),
            scale_ids,
            key="suite_unseen_scale",
        )

    st.markdown(f"#### {t('Same-Scale Generalization on 90 Unseen Instances (15 per Scale)')}")
    if not cells:
        st.info(t("No unseen-instance evaluation records found in the current results directory."))
        return

    matrix = _matrix_frame(cells, scales, methods, metric_choice)
    st.dataframe(matrix.rename(columns={"Method": t("Method"), "Family": t("Method Family")}), width="stretch", hide_index=True)

    u_col1, u_col2, _ = st.columns([1, 1, 2])
    u_col1.download_button(
        t("Export Unseen Summary CSV"),
        data=_csv_bytes(pd.DataFrame(cells)),
        file_name="agenteos_unseen_summary.csv",
        mime="text/csv",
        key="dl_unseen_sum",
    )
    u_col2.download_button(
        t("Export 900-Run Unseen CSV"),
        data=_csv_bytes(pd.DataFrame([{k: v for k, v in r.items() if k != "schedule"} for r in instances])),
        file_name="agenteos_unseen_per_instance.csv",
        mime="text/csv",
        key="dl_unseen_inst",
    )

    c1, c2 = st.columns(2)
    with c1:
        cell_df = pd.DataFrame(cells)
        fig_shift = px.bar(
            cell_df[cell_df["is_llm"]],
            x="scale",
            y="generalization_delta_pp",
            color="method_label",
            barmode="group",
            color_discrete_map=color_map,
            title=t("Unseen Minus Development Reward Shift (pp, LLM Methods)"),
            labels={
                "scale": t("Scale"),
                "generalization_delta_pp": t("Unseen Minus Dev Shift (pp)"),
                "method_label": t("Method"),
            },
        )
        fig_shift.add_hline(y=0, line_dash="dash", line_color="#666666")
        fig_shift.update_layout(height=420)
        st.plotly_chart(fig_shift, width="stretch")

    with c2:
        sub_inst = [r for r in instances if r["scale"] == focus_scale and r["normalized_profit_pct"] is not None]
        if sub_inst:
            sub_df = pd.DataFrame(sub_inst)
            fig_dist = px.box(
                sub_df,
                x="method_label",
                y="normalized_profit_pct",
                color="method_label",
                points="all",
                color_discrete_map=color_map,
                hover_data=["instance_id", "runtime_s", "valid"],
                title=t("15-Instance Unseen Distribution on {}", focus_scale),
                labels={"method_label": t("Method"), "normalized_profit_pct": t("Normalized Reward (%)")},
            )
            fig_dist.update_layout(showlegend=False, height=420)
            st.plotly_chart(fig_dist, width="stretch")

    with st.expander(t("Per-Instance Unseen Records on {}", focus_scale)):
        sub_rows = [
            {
                "instance_id": r["instance_id"],
                "method_label": r["method_label"],
                "valid": r["valid"],
                "profit": r.get("profit"),
                "normalized_profit_pct": round(r["normalized_profit_pct"], 2) if r.get("normalized_profit_pct") is not None else None,
                "runtime_s": round(r["runtime_s"], 3) if r.get("runtime_s") is not None else None,
            }
            for r in instances if r["scale"] == focus_scale
        ]
        st.dataframe(display_frame(pd.DataFrame(sub_rows)), width="stretch", hide_index=True)


def _render_transfer_study(suite, controls):
    summary = suite["transfer_summary"]
    pairs = suite["transfer_pairs"]
    methods = suite["methods"]
    color_map = {m["label"]: m["color"] for m in methods}

    st.markdown(f"#### {t('Direct Cross-Scale Transfer from 500-4 to Larger Scales')}")
    if not summary:
        st.info(t("No cross-scale transfer records found in the current results directory."))
        return

    target_scales = sorted({r["target_scale"] for r in summary}, key=lambda s: int(s.split("-")[0]))
    target_options = ["All", *target_scales]
    target_labels = {v: t("All") if v == "All" else v for v in target_options}
    with controls:
        focus_target = translated_selectbox(
            t("Target Scale"),
            target_options,
            format_func=target_labels.__getitem__,
            key="suite_transfer_target",
        )

    filtered = [r for r in summary if focus_target == "All" or r["target_scale"] == focus_target]
    sum_df = pd.DataFrame([
        {
            "Target Scale": r["target_scale"],
            "Method": r["method_label"],
            "Native Reward (%)": round(r["native_pct"], 2) if r["native_pct"] is not None else None,
            "Strict 60s Reward (%)": round(r["strict_pct"], 2) if r["strict_pct"] is not None else None,
            "Timeouts (/15)": r["timeouts"],
            "Diagnostic Reward (%)": round(r["diagnostic_pct"], 2) if r["diagnostic_pct"] is not None else None,
            "Transfer Minus Native (pp)": round(r["delta_diag_minus_native_pp"], 2) if r["delta_diag_minus_native_pp"] is not None else None,
            "Native Runtime (s)": round(r["native_runtime_s"], 2) if r["native_runtime_s"] is not None else None,
            "Transfer Runtime (s)": round(r["diagnostic_runtime_s"], 2) if r["diagnostic_runtime_s"] is not None else None,
        }
        for r in filtered
    ])
    st.dataframe(display_frame(sum_df), width="stretch", hide_index=True)

    t_col1, t_col2, _ = st.columns([1, 1, 2])
    t_col1.download_button(
        t("Export Transfer Summary CSV"),
        data=_csv_bytes(pd.DataFrame(summary)),
        file_name="agenteos_transfer_500_4_summary.csv",
        mime="text/csv",
        key="dl_transfer_sum",
    )
    t_col2.download_button(
        t("Export 270 Paired Runs CSV"),
        data=_csv_bytes(pd.DataFrame(pairs)),
        file_name="agenteos_transfer_500_4_pairs.csv",
        mime="text/csv",
        key="dl_transfer_pairs",
    )

    plot_df = pd.DataFrame(filtered)
    plot_df["row_label"] = plot_df["target_scale"] + " · " + plot_df["method_label"]
    c1, c2 = st.columns(2)
    with c1:
        fig_delta = px.bar(
            plot_df,
            y="row_label",
            x="delta_diag_minus_native_pp",
            color="method_label",
            orientation="h",
            color_discrete_map=color_map,
            title=t("Diagnostic Transfer Minus Native Reward (pp)"),
            labels={
                "row_label": t("Target Scale and Method"),
                "delta_diag_minus_native_pp": t("Transfer Minus Native (pp)"),
                "method_label": t("Method"),
            },
        )
        fig_delta.add_vline(x=0, line_dash="solid", line_color="#444444")
        fig_delta.update_yaxes(autorange="reversed")
        fig_delta.update_layout(showlegend=False, height=480)
        st.plotly_chart(fig_delta, width="stretch")

    with c2:
        fig_rt = go.Figure()
        for _, row in plot_df.iterrows():
            if pd.notna(row["native_runtime_s"]) and pd.notna(row["diagnostic_runtime_s"]):
                faster = row["diagnostic_runtime_s"] <= row["native_runtime_s"]
                fig_rt.add_trace(go.Scatter(
                    x=[row["native_runtime_s"], row["diagnostic_runtime_s"]],
                    y=[row["row_label"], row["row_label"]],
                    mode="lines",
                    line={"color": "#247a79" if faster else "#d49a90", "width": 3},
                    showlegend=False,
                    hoverinfo="skip",
                ))
        fig_rt.add_trace(go.Scatter(
            x=plot_df["native_runtime_s"],
            y=plot_df["row_label"],
            mode="markers",
            marker={"size": 9, "color": "white", "line": {"color": "#233b49", "width": 2}, "symbol": "circle"},
            name=t("Native Solver"),
        ))
        fig_rt.add_trace(go.Scatter(
            x=plot_df["diagnostic_runtime_s"],
            y=plot_df["row_label"],
            mode="markers",
            marker={"size": 9, "color": "#197f83", "symbol": "diamond"},
            name=t("Transferred 500-4 Solver"),
        ))
        fig_rt.add_vline(x=60, line_dash="dash", line_color="#b5262d")
        fig_rt.update_yaxes(autorange="reversed")
        fig_rt.update_layout(
            title=t("Native vs. Transferred Solver Runtime (60 s Dashed Limit)"),
            xaxis_title=t("Mean Runtime (seconds)"),
            yaxis_title="",
            height=480,
            legend={"orientation": "h", "y": -0.15},
        )
        st.plotly_chart(fig_rt, width="stretch")

    # Strict vs Diagnostic comparison highlighting timeout sensitivity vs algorithmic degradation
    melt_rows = []
    for r in filtered:
        melt_rows.append({
            "Target": f"{r['target_scale']} · {r['method_label']}",
            "Regime": t("Strict 60 s Cutoff (Timeouts = 0)"),
            "Reward (%)": r["strict_pct"],
        })
        melt_rows.append({
            "Target": f"{r['target_scale']} · {r['method_label']}",
            "Regime": t("Diagnostic Relaxed Cutoff"),
            "Reward (%)": r["diagnostic_pct"],
        })
    fig_strict = px.bar(
        pd.DataFrame(melt_rows),
        x="Target",
        y="Reward (%)",
        color="Regime",
        barmode="group",
        title=t("Strict 60 s Score vs. Diagnostic Retry Score"),
    )
    fig_strict.update_layout(height=380)
    st.plotly_chart(fig_strict, width="stretch")


def _render_ablations_study(suite, _controls):
    ab_sum = suite["ablation_summary"]
    ab_runs = suite["ablation_runs"]
    rob_sum = suite["robustness_summary"]
    rob_pairs = suite["robustness_pairs"]

    st.markdown(f"#### {t('Controlled Mechanism Ablations on 300-3 (DeepSeek + DSH, 3 Replications)')}")
    if ab_sum:
        ab_table = pd.DataFrame([
            {
                "Variant": t(r["variant"]),
                "Dev Reward (% mean ± SD)": f"{r['dev_pct_mean']:.2f} ± {r['dev_pct_sd']:.2f}",
                "Unseen Reward (% mean ± SD)": f"{r['unseen_pct_mean']:.2f} ± {r['unseen_pct_sd']:.2f}",
                "Formal Evaluations K": round(r["formal_evaluations_mean"], 2),
                "Dev Time (min)": round(r["dev_minutes_mean"], 2),
                "Tokens (millions)": round(r["tokens_m_mean"], 2),
            }
            for r in ab_sum
        ])
        st.dataframe(display_frame(ab_table), width="stretch", hide_index=True)

        a_col1, a_col2, _ = st.columns([1, 1, 2])
        a_col1.download_button(
            t("Export Ablation Summary CSV"),
            data=_csv_bytes(pd.DataFrame(ab_sum)),
            file_name="agenteos_300_3_ablation_summary.csv",
            mime="text/csv",
            key="dl_ablation_sum",
        )
        a_col2.download_button(
            t("Export 9 Replication Runs CSV"),
            data=_csv_bytes(pd.DataFrame(ab_runs)),
            file_name="agenteos_300_3_ablation_runs.csv",
            mime="text/csv",
            key="dl_ablation_runs",
        )

        ab_df = pd.DataFrame(ab_sum)
        ab_df["variant_display"] = ab_df["variant"].map(t)
        fig_ab = make_subplots(
            rows=1,
            cols=3,
            subplot_titles=(
                t("Unseen Reward (%)"),
                t("Formal Evaluations K"),
                t("Dev Time (min) & Tokens (M)"),
            ),
        )
        fig_ab.add_trace(
            go.Bar(
                x=ab_df["variant_display"],
                y=ab_df["unseen_pct_mean"],
                error_y={"type": "data", "array": ab_df["unseen_pct_sd"]},
                marker_color=["#C44937", "#B16917", "#487CB2"],
                text=[f"{v:.2f}%" for v in ab_df["unseen_pct_mean"]],
                textposition="auto",
                name=t("Unseen Reward (%)"),
            ),
            row=1,
            col=1,
        )
        fig_ab.update_yaxes(range=[74.0, 75.3], row=1, col=1)
        fig_ab.add_trace(
            go.Bar(
                x=ab_df["variant_display"],
                y=ab_df["formal_evaluations_mean"],
                marker_color=["#C44937", "#B16917", "#487CB2"],
                text=[f"{v:.2f}" for v in ab_df["formal_evaluations_mean"]],
                textposition="auto",
                name=t("Formal Evaluations K"),
            ),
            row=1,
            col=2,
        )
        fig_ab.add_trace(
            go.Bar(
                x=ab_df["variant_display"],
                y=ab_df["dev_minutes_mean"],
                marker_color="#25677a",
                name=t("Dev Time (min)"),
            ),
            row=1,
            col=3,
        )
        fig_ab.add_trace(
            go.Bar(
                x=ab_df["variant_display"],
                y=ab_df["tokens_m_mean"],
                marker_color="#cc8731",
                name=t("Tokens (millions)"),
            ),
            row=1,
            col=3,
        )
        fig_ab.update_layout(height=390, showlegend=False)
        st.plotly_chart(fig_ab, width="stretch")

        with st.expander(t("Individual Ablation Replications (9 Runs)")):
            runs_df = pd.DataFrame([
                {
                    "Variant": t(r["variant"]),
                    "Replication": r["replication"],
                    "Dev Reward (%)": round(r["dev_pct"], 2),
                    "Unseen Reward (%)": round(r["unseen_pct"], 2),
                    "Formal Evaluations K": r["formal_evaluations"],
                    "Dev Time (min)": round(r["dev_minutes"], 2) if r["dev_minutes"] is not None else None,
                    "Tokens (millions)": round(r["tokens_m"], 2) if r["tokens_m"] is not None else None,
                }
                for r in ab_runs
            ])
            st.dataframe(display_frame(runs_df), width="stretch", hide_index=True)
    else:
        st.info(t("No mechanism ablation records found in the current results directory."))

    st.divider()
    st.markdown(f"#### {t('Robustness to Decoupled Energy and Storage Constraints on 300-3')}")
    if rob_sum:
        rob_table = pd.DataFrame([
            {
                "Split": value_label(r["split"]),
                "Instances": r["instances"],
                "Method": r["method_label"],
                "Original Reward (%)": round(r["original_pct"], 2),
                "Decoupled Reward (%)": round(r["decoupled_pct"], 2),
                "Change (pp)": round(r["delta_pp"], 2),
                "Feasible Runs": f"{r['decoupled_feasible']}/{r['instances']}",
            }
            for r in rob_sum
        ])
        st.dataframe(display_frame(rob_table), width="stretch", hide_index=True)

        r_col1, r_col2, _ = st.columns([1, 1, 2])
        r_col1.download_button(
            t("Export Robustness Summary CSV"),
            data=_csv_bytes(pd.DataFrame(rob_sum)),
            file_name="agenteos_300_3_decoupled_summary.csv",
            mime="text/csv",
            key="dl_rob_sum",
        )
        r_col2.download_button(
            t("Export 120 Robustness Runs CSV"),
            data=_csv_bytes(pd.DataFrame(rob_pairs)),
            file_name="agenteos_300_3_decoupled_pairs.csv",
            mime="text/csv",
            key="dl_rob_pairs",
        )

        rob_plot_rows = []
        for r in rob_sum:
            split_lbl = value_label(r["split"])
            rob_plot_rows.append({
                "Group": f"{split_lbl} · {r['method_label']}",
                "Rule": t("Original Coupled Resource Limits"),
                "Reward (%)": r["original_pct"],
            })
            rob_plot_rows.append({
                "Group": f"{split_lbl} · {r['method_label']}",
                "Rule": t("Decoupled Heterogeneous Demands (1.5x / 0.5x)"),
                "Reward (%)": r["decoupled_pct"],
            })
        fig_rob = px.bar(
            pd.DataFrame(rob_plot_rows),
            x="Group",
            y="Reward (%)",
            color="Rule",
            barmode="group",
            title=t("Frozen 300-3 Solver Reward Before and After Resource Decoupling"),
        )
        fig_rob.update_yaxes(range=[62, 78])
        fig_rob.update_layout(height=380)
        st.plotly_chart(fig_rob, width="stretch")


def _render_solvers_study(suite, controls):
    results_root = Path(suite["results_root"])
    scales = [s["id"] for s in suite["scales"]]
    llm_methods = [m for m in suite["methods"] if m["is_llm"]]
    method_labels = {m["id"]: m["label"] for m in llm_methods}
    cells_lookup = {(c["scale"], c["method"]): c for c in suite["main_cells"]}

    with controls:
        scale = translated_selectbox(t("Inspect Scale"), scales, key="suite_solver_scale")
        primary = translated_selectbox(
            t("Primary Solver"),
            list(method_labels),
            index=len(method_labels) - 1,
            format_func=method_labels.__getitem__,
            key="suite_solver_primary",
        )
        compare_options = ["none", *[m_id for m_id in method_labels if m_id != primary]]
        compare_labels = {
            v: t("Single Solver View") if v == "none" else method_labels[v]
            for v in compare_options
        }
        compare = translated_selectbox(
            t("Side-by-Side Comparison"),
            compare_options,
            format_func=compare_labels.__getitem__,
            key="suite_solver_compare",
        )

    # Module matrix (Figure 5) & Local activity
    mod_spec = suite.get("deepseek_solver_modules", {})
    if mod_spec:
        st.markdown(f"#### {t('DeepSeek + DSH Scale-Adaptive Solver Architecture Matrix')}")
        mod_rows = []
        for m_name, row_cells in zip(mod_spec["modules"], mod_spec["cells"]):
            entry = {t("Algorithmic Module"): t(m_name)}
            for sc, val in zip(mod_spec["scales"], row_cells):
                entry[sc] = t(val) if val else "—"
            mod_rows.append(entry)
        st.dataframe(pd.DataFrame(mod_rows), width="stretch", hide_index=True)

    if suite["local_activity"]:
        with st.expander(t("AgentEOS Workspace Shell and Local Self-Test Activity")):
            act_df = pd.DataFrame([
                {
                    "Scale": r["scale"],
                    "Method": r["method_label"],
                    "Total Shell Calls": r["shell_calls"],
                    "Local Python Executions": r["local_execution_calls"],
                    "Identified Solver Tests": r["identified_solver_tests"],
                    "Distinct Archived Solvers": r["archived_solver_versions"],
                }
                for r in suite["local_activity"]
            ])
            st.dataframe(display_frame(act_df), width="stretch", hide_index=True)

    st.divider()
    st.markdown(f"#### {t('Frozen Solver Code Inspection')} · `{scale}`")

    def _render_code_pane(m_id: str, pane_key: str):
        cell = cells_lookup.get((scale, m_id), {})
        st.markdown(f"**{method_labels[m_id]}**")
        j = cell.get("mean_normalized_profit_pct")
        rt = cell.get("mean_runtime_s")
        k = cell.get("formal_evaluations")
        summary_bits = []
        if j is not None:
            summary_bits.append(f"{t('Normalized Reward (%)')}: {j:.2f}%")
        if rt is not None:
            summary_bits.append(f"{t('Runtime')}: {rt:.2f}s")
        if k is not None:
            summary_bits.append(f"K = {k}")
        if summary_bits:
            st.caption(" · ".join(summary_bits))

        btn_cols = st.columns(2)
        if cell.get("schedule_count", 0) > 0:
            btn_cols[0].button(
                t("Open 3D Playback"),
                key=f"solver_play_{pane_key}_{scale}_{m_id}",
                on_click=_open_suite_playback,
                args=(scale, m_id, "development", None),
            )
        if cell.get("design_run_path"):
            btn_cols[1].button(
                t("Open Design Trace"),
                key=f"solver_trace_{pane_key}_{scale}_{m_id}",
                on_click=_open_design_trace,
                args=(cell["design_run_path"],),
            )

        code = load_solver_source(results_root, cell.get("source_rel_path"))
        if code:
            lines = len(code.splitlines())
            st.caption(t("Source file: {} ({} lines)", cell.get("source_rel_path"), lines))
            st.code(code, language="python", line_numbers=True)
        else:
            st.info(t("Frozen solver source file is not available in this directory."))

    if compare == "none":
        _render_code_pane(primary, "left")
    else:
        left_col, right_col = st.columns(2)
        with left_col:
            _render_code_pane(primary, "left")
        with right_col:
            _render_code_pane(compare, "right")


def render_suite_page(results_root: str | Path, controls) -> int:
    """Render the finalized AgentEOS-Bench paper suite and return loaded cell count."""
    suite = load_agenteos_suite(str(Path(results_root).expanduser()))
    study_labels = {
        "main": t("Main 6-Scale & Cost"),
        "unseen": t("Unseen Generalization"),
        "transfer": t("Cross-Scale Transfer"),
        "ablations": t("Ablations & Robustness"),
        "solvers": t("Solver Code & Modules"),
    }
    with controls:
        st.subheader(t("AgentEOS-Bench Suite"))
        study = translated_radio(
            t("Paper Study"),
            list(study_labels),
            format_func=study_labels.__getitem__,
            key="suite_study",
        )
        st.divider()

    st.subheader(t("AgentEOS-Bench: Paper Results and Figure Data"))
    if not suite["has_data"]:
        st.warning(t(
            "AgentEOS-Bench result files were not found under {}. Set Results root directory in Data Settings to the repository results folder.",
            results_root,
        ))
        ds_df = pd.DataFrame([
            {
                "Scale": s["id"],
                "Tasks": s["tasks"],
                "Satellites": s["satellites"],
                "Mean Windows": s["mean_windows"],
                "Dev Instances": s["dev_instances"],
                "Unseen Instances": s["unseen_instances"],
                "Time Limit (s)": s["time_limit_s"],
            }
            for s in suite["scales"]
        ])
        st.dataframe(display_frame(ds_df), width="stretch", hide_index=True)
        return 0

    if study == "main":
        _render_main_study(suite, controls)
    elif study == "unseen":
        _render_unseen_study(suite, controls)
    elif study == "transfer":
        _render_transfer_study(suite, controls)
    elif study == "ablations":
        _render_ablations_study(suite, controls)
    else:
        _render_solvers_study(suite, controls)

    return sum(1 for c in suite["main_cells"] if c["mean_normalized_profit_pct"] is not None)
