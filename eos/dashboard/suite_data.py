"""Read-only adapters for finalized AgentEOS-Bench paper experiments.

Depends only on the Python standard library and never mutates saved experiment files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional

from .file_cache import copy_json, read_json


SUITE_MANIFEST_PATH = Path(__file__).resolve().parent / "suites" / "agenteos_bench.json"


def default_results_root(project_root: str | Path) -> Path:
    """Return the release checkout's results directory."""
    return Path(project_root).resolve() / "results"


def candidate_instance_roots(project_root: str | Path, results_root: Optional[str | Path] = None) -> List[Path]:
    """Return the bundled and locally generated instance directories."""
    base = Path(project_root).resolve()
    roots: List[Path] = []
    candidates = [base / "benchmark" / "instances", base / "data" / "instances"]
    seen = set()
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved not in seen and resolved.is_dir():
            seen.add(resolved)
            roots.append(resolved)
    return roots


def _num(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def _bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no"):
            return False
    return None


def _read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    except (OSError, UnicodeError, csv.Error):
        return []


def _within(base: Path, rel_or_abs: str | Path) -> Optional[Path]:
    if not rel_or_abs:
        return None
    raw = Path(rel_or_abs)
    target = raw if raw.is_absolute() else (base / raw)
    try:
        resolved = target.resolve()
        if resolved.is_relative_to(base.resolve()):
            return resolved
    except (OSError, ValueError):
        return None
    return None


def load_suite_manifest() -> Dict[str, Any]:
    payload, error = read_json(SUITE_MANIFEST_PATH)
    if error or not isinstance(payload, dict):
        raise ValueError(error or f"Invalid suite manifest: {SUITE_MANIFEST_PATH}")
    return payload


def _normalize_instance_row(
    raw: Dict[str, Any],
    *,
    scale: str,
    method: str,
    method_label: str,
    split: str,
    denominators: Dict[str, float],
    source_path: Optional[Path] = None,
) -> Dict[str, Any]:
    instance_id = str(raw.get("instance_id") or raw.get("instance") or "")
    valid = _bool(raw.get("valid"))
    if valid is None:
        valid = raw.get("status") == "complete"
    profit = _num(raw.get("profit"))
    if profit is None:
        profit = _num(raw.get("raw_reward"))
    if profit is None:
        profit = _num(raw.get("total_profit"))
    norm = _num(raw.get("normalized_profit"))
    if norm is None:
        norm = _num(raw.get("normalized_reward"))
    if norm is None and profit is not None:
        denom = denominators.get(instance_id)
        if denom and denom > 0:
            norm = profit / denom
    if profit is None and norm is not None and instance_id in denominators:
        profit = norm * denominators[instance_id]
    runtime_s = _num(raw.get("runtime_s"))
    seed_val = _num(raw.get("seed", raw.get("run_seed", 0)))
    seed = int(seed_val) if seed_val is not None and seed_val.is_integer() else 0
    schedule = raw.get("schedule") if isinstance(raw.get("schedule"), dict) else None
    has_schedule = bool(schedule and any(k in schedule for k in ("observations", "selected_candidate_ids")))
    rec_id = hashlib.sha256(
        json.dumps([scale, method, split, instance_id, seed], ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:20]
    return {
        "record_id": rec_id,
        "scale": scale,
        "method": method,
        "method_label": method_label,
        "split": split,
        "instance_id": instance_id,
        "seed": seed,
        "valid": bool(valid),
        "profit": profit,
        "raw_reward": profit,
        "normalized_profit": norm,
        "normalized_profit_pct": norm * 100.0 if norm is not None else None,
        "runtime_s": runtime_s,
        "timed_out": bool(_bool(raw.get("timed_out")) or _bool(raw.get("timeout"))),
        "has_schedule": has_schedule,
        "schedule": copy_json(schedule) if has_schedule else None,
        "source_path": str(source_path) if source_path else None,
    }


def _load_cell_instances(
    root: Path,
    spec: Dict[str, Any],
    *,
    scale: str,
    method: str,
    method_label: str,
    denominators: Dict[str, float],
) -> tuple[List[Dict[str, Any]], Optional[float], Optional[str]]:
    kind = spec.get("kind")
    runtime_override: Optional[float] = None
    design_run = spec.get("design_run")
    raw_rows: List[tuple[Dict[str, Any], Optional[Path]]] = []

    if kind == "runs_glob":
        folder = _within(root, spec["dir"])
        if folder and folder.is_dir():
            for path in sorted(folder.glob(spec["pattern"])):
                payload, _ = read_json(path, owned=False)
                if isinstance(payload, dict):
                    raw_rows.append((payload, path))
    elif kind == "results_list":
        path = _within(root, spec["path"])
        payload, _ = read_json(path, owned=False) if path else (None, None)
        if isinstance(payload, list):
            raw_rows.extend((item, path) for item in payload if isinstance(item, dict))
    elif kind == "dsh_eval":
        path = _within(root, spec["path"])
        payload, _ = read_json(path, owned=False) if path else (None, None)
        if isinstance(payload, dict) and isinstance(payload.get("instances"), list):
            raw_rows.extend((item, path) for item in payload["instances"] if isinstance(item, dict))
        if spec.get("summary_runtime_path"):
            rt_path = _within(root, spec["summary_runtime_path"])
            rt_payload, _ = read_json(rt_path, owned=False) if rt_path else (None, None)
            if isinstance(rt_payload, dict):
                runtime_override = _num(rt_payload.get("mean_runtime_s"))
    elif kind == "agentad_fix":
        path = _within(root, spec["path"])
        payload, _ = read_json(path, owned=False) if path else (None, None)
        if isinstance(payload, dict):
            metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else payload
            items = metrics.get("instances") or metrics.get("per_instance") or []
            if isinstance(items, list):
                raw_rows.extend((item, path) for item in items if isinstance(item, dict))
    elif kind == "design_best":
        path = _within(root, spec["path"])
        payload, _ = read_json(path, owned=False) if path else (None, None)
        if isinstance(payload, dict):
            metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
            best = metadata.get("best") if isinstance(metadata.get("best"), dict) else {}
            training = metadata.get("training") if isinstance(metadata.get("training"), dict) else {}
            items = best.get("per_instance") or training.get("instances") or training.get("per_instance") or []
            if isinstance(items, list):
                raw_rows.extend((item, path) for item in items if isinstance(item, dict))
        if spec.get("summary_override_path"):
            ov_path = _within(root, spec["summary_override_path"])
            ov_payload, _ = read_json(ov_path, owned=False) if ov_path else (None, None)
            if isinstance(ov_payload, dict):
                runtime_override = _num(ov_payload.get("mean_runtime_s"))
    elif kind == "fixed_instances":
        runtime_override = _num(spec.get("mean_runtime_s"))
        for item in spec.get("instances", []):
            if isinstance(item, dict):
                raw_rows.append((item, None))

    rows = [
        _normalize_instance_row(
            item,
            scale=scale,
            method=method,
            method_label=method_label,
            split="development",
            denominators=denominators,
            source_path=src,
        )
        for item, src in raw_rows
    ]
    rows.sort(key=lambda r: r["instance_id"])
    resolved_design = None
    if design_run:
        design_path = _within(root, design_run)
        if design_path and design_path.is_dir():
            resolved_design = str(design_path)
    return rows, runtime_override, resolved_design


def load_solver_source(results_root: str | Path, rel_path: Optional[str]) -> Optional[str]:
    """Read frozen Python solver source text within results_root without importing or executing it."""
    if not rel_path:
        return None
    root = Path(results_root).expanduser().resolve()
    path = _within(root, rel_path)
    if path is None or not path.is_file():
        return None
    try:
        if path.stat().st_size > 2_000_000:
            return None
        if path.suffix == ".json":
            payload, _ = read_json(path, owned=False)
            if isinstance(payload, dict) and isinstance(payload.get("source"), str):
                return payload["source"]
            return None
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        return None


def load_agenteos_suite(results_root: str | Path) -> Dict[str, Any]:
    """Load and normalize all finalized AgentEOS-Bench studies from results_root."""
    manifest = load_suite_manifest()
    root = Path(results_root).expanduser().resolve()
    scales = manifest["scales"]
    scale_ids = [item["id"] for item in scales]
    methods = manifest["methods"]
    method_by_id = {item["id"]: item for item in methods}
    efficiency_spec = manifest.get("development_efficiency", {})
    source_spec = manifest.get("solver_sources", {})

    # 1. Main 6-scale development results & efficiency
    main_cells: List[Dict[str, Any]] = []
    main_instances: List[Dict[str, Any]] = []
    schedule_records: List[Dict[str, Any]] = []
    denominators_by_scale: Dict[str, Dict[str, float]] = {}

    for scale in scale_ids:
        scale_spec = manifest["main_development"].get(scale, {})
        denominators: Dict[str, float] = {}
        greedy_spec = scale_spec.get("greedy")
        if greedy_spec:
            g_rows, _, _ = _load_cell_instances(
                root, greedy_spec, scale=scale, method="greedy",
                method_label="Greedy", denominators=denominators,
            )
            for row in g_rows:
                if row["profit"] and row["normalized_profit"]:
                    denominators[row["instance_id"]] = row["profit"] / row["normalized_profit"]
        denominators_by_scale[scale] = denominators

        scale_cells: List[Dict[str, Any]] = []
        per_method_inst: Dict[str, Dict[str, float]] = {}
        for m_info in methods:
            m_id = m_info["id"]
            m_label = m_info["label"]
            spec = scale_spec.get(m_id, {})
            rows, rt_override, design_dir = _load_cell_instances(
                root, spec, scale=scale, method=m_id,
                method_label=m_label, denominators=denominators,
            )
            main_instances.extend(rows)
            for row in rows:
                if row["has_schedule"]:
                    schedule_records.append(row)
                if row["normalized_profit_pct"] is not None:
                    per_method_inst.setdefault(m_id, {})[row["instance_id"]] = row["normalized_profit_pct"]

            rewards = [r["normalized_profit_pct"] for r in rows if r["normalized_profit_pct"] is not None]
            profits = [r["profit"] for r in rows if r["profit"] is not None]
            runtimes = [r["runtime_s"] for r in rows if r["runtime_s"] is not None]
            valids = [1.0 if r["valid"] else 0.0 for r in rows]
            eff = efficiency_spec.get(scale, {}).get(m_id, {})
            src_rel = source_spec.get(scale, {}).get(m_id)
            has_source = bool(src_rel and _within(root, src_rel) and _within(root, src_rel).is_file())

            cell = {
                "scale": scale,
                "method": m_id,
                "method_label": m_label,
                "family": m_info["family"],
                "is_llm": m_info["is_llm"],
                "color": m_info["color"],
                "instances": len(rows),
                "valid_rate": mean(valids) if valids else None,
                "mean_normalized_profit_pct": mean(rewards) if rewards else None,
                "mean_profit": mean(profits) if profits else None,
                "mean_runtime_s": rt_override if rt_override is not None else (mean(runtimes) if runtimes else None),
                "formal_evaluations": eff.get("formal_evaluations"),
                "dev_seconds": eff.get("dev_seconds"),
                "dev_hours": (eff["dev_seconds"] / 3600.0) if eff.get("dev_seconds") is not None else None,
                "dev_time": eff.get("dev_time"),
                "tokens_m": eff.get("tokens_m"),
                "worst_instance_gap_pp": None,
                "reward_gap_to_best_pp": None,
                "source_rel_path": src_rel if has_source else None,
                "design_run_path": design_dir,
                "schedule_count": sum(1 for r in rows if r["has_schedule"]),
            }
            scale_cells.append(cell)

        # Compute per-scale mean reward gap and per-instance worst gap across all 10 methods
        valid_means = [c["mean_normalized_profit_pct"] for c in scale_cells if c["mean_normalized_profit_pct"] is not None]
        best_scale_mean = max(valid_means) if valid_means else None
        all_inst_ids = sorted({iid for m_map in per_method_inst.values() for iid in m_map})
        best_by_inst = {
            iid: max(m_map[iid] for m_map in per_method_inst.values() if iid in m_map)
            for iid in all_inst_ids
        }
        for cell in scale_cells:
            if best_scale_mean is not None and cell["mean_normalized_profit_pct"] is not None:
                cell["reward_gap_to_best_pp"] = max(0.0, best_scale_mean - cell["mean_normalized_profit_pct"])
            m_map = per_method_inst.get(cell["method"], {})
            if m_map and len(m_map) == len(best_by_inst):
                cell["worst_instance_gap_pp"] = max(max(0.0, best_by_inst[iid] - m_map[iid]) for iid in best_by_inst)
        main_cells.extend(scale_cells)

    # 2. 60s CP-SAT exact comparison & upper bounds
    cpsat_rows: List[Dict[str, Any]] = []
    cpsat_summary: List[Dict[str, Any]] = []
    cp_csv = _within(root, manifest["cpsat_bounds"]["csv_path"])
    if cp_csv:
        for row in _read_csv_rows(cp_csv):
            wall = _num(row.get("wall_s"))
            cpsat_rows.append({
                "scale": row.get("scale", ""),
                "instance_id": row.get("instance", ""),
                "status": row.get("status", ""),
                "valid": _bool(row.get("validated")),
                "cpsat_profit": _num(row.get("profit")),
                "discrete_bound": _num(row.get("restricted_model_bound")),
                "continuous_bound": _num(row.get("continuous_problem_upper")),
                "cpsat_runtime_s": wall,
                "hit_60s": bool(wall is not None and (wall >= 59.95 or row.get("status") != "OPTIMAL")),
            })
        ds_by_scale = {
            c["scale"]: c for c in main_cells if c["method"] == "deepseek_dsh"
        }
        for scale in manifest["cpsat_bounds"]["scales"]:
            sub = [r for r in cpsat_rows if r["scale"] == scale]
            if not sub:
                continue
            ds = ds_by_scale.get(scale, {})
            hits = sum(1 for r in sub if r["hit_60s"])
            cpsat_summary.append({
                "scale": scale,
                "cpsat_mean_profit": mean(r["cpsat_profit"] for r in sub if r["cpsat_profit"] is not None),
                "cpsat_mean_runtime_s": mean(r["cpsat_runtime_s"] for r in sub if r["cpsat_runtime_s"] is not None),
                "cpsat_60s_hits": f"{hits}/{len(sub)}",
                "deepseek_mean_profit": ds.get("mean_profit"),
                "deepseek_mean_runtime_s": ds.get("mean_runtime_s"),
                "discrete_upper_bound": mean(r["discrete_bound"] for r in sub if r["discrete_bound"] is not None),
                "continuous_upper_bound": mean(r["continuous_bound"] for r in sub if r["continuous_bound"] is not None),
            })

    # 3. Same-scale generalization on 90 unseen instances (15 per scale)
    unseen_instances: List[Dict[str, Any]] = []
    unseen_cells: List[Dict[str, Any]] = []
    unseen_spec = manifest["unseen_generalization"]
    unseen_csv = _within(root, unseen_spec["per_instance_csv"])
    override_keys = set()
    for ov in unseen_spec.get("overrides", []):
        ov_path = _within(root, ov["results_path"])
        ov_payload, _ = read_json(ov_path, owned=False) if ov_path else (None, None)
        if isinstance(ov_payload, list):
            override_keys.add((ov["scale"], ov["method"]))
            m_info = method_by_id[ov["method"]]
            for item in ov_payload:
                if isinstance(item, dict) and item.get("tier") == ov.get("filter_tier", ov["scale"]):
                    norm_row = _normalize_instance_row(
                        item, scale=ov["scale"], method=ov["method"],
                        method_label=m_info["label"], split="unseen",
                        denominators={}, source_path=ov_path,
                    )
                    unseen_instances.append(norm_row)
                    if norm_row["has_schedule"]:
                        schedule_records.append(norm_row)

    if unseen_csv:
        for row in _read_csv_rows(unseen_csv):
            if row.get("experiment") != "same_scale":
                continue
            scale = row.get("tier", "")
            m_id = row.get("method", "")
            if (scale, m_id) in override_keys or m_id not in method_by_id:
                continue
            norm = _num(row.get("normalized_profit"))
            unseen_instances.append({
                "scale": scale,
                "method": m_id,
                "method_label": method_by_id[m_id]["label"],
                "split": "unseen",
                "instance_id": row.get("instance_id", ""),
                "seed": int(_num(row.get("seed")) or 0),
                "valid": bool(_bool(row.get("valid"))),
                "profit": _num(row.get("profit")),
                "normalized_profit": norm,
                "normalized_profit_pct": norm * 100.0 if norm is not None else None,
                "runtime_s": _num(row.get("runtime_s")),
            })

    dev_lookup = {(c["scale"], c["method"]): c for c in main_cells}
    for scale in scale_ids:
        for m_info in methods:
            m_id = m_info["id"]
            sub = [r for r in unseen_instances if r["scale"] == scale and r["method"] == m_id]
            if not sub:
                continue
            rewards = [r["normalized_profit_pct"] for r in sub if r["normalized_profit_pct"] is not None]
            runtimes = [r["runtime_s"] for r in sub if r["runtime_s"] is not None]
            valids = [1.0 if r["valid"] else 0.0 for r in sub]
            dev_cell = dev_lookup.get((scale, m_id), {})
            unseen_mean = mean(rewards) if rewards else None
            dev_mean = dev_cell.get("mean_normalized_profit_pct")
            unseen_cells.append({
                "scale": scale,
                "method": m_id,
                "method_label": m_info["label"],
                "family": m_info["family"],
                "is_llm": m_info["is_llm"],
                "color": m_info["color"],
                "instances": len(sub),
                "valid_rate": mean(valids) if valids else None,
                "mean_normalized_profit_pct": unseen_mean,
                "mean_runtime_s": mean(runtimes) if runtimes else None,
                "dev_normalized_profit_pct": dev_mean,
                "generalization_delta_pp": (unseen_mean - dev_mean) if (unseen_mean is not None and dev_mean is not None) else None,
            })

    # 4. Cross-scale transfer from 500-4
    transfer_spec = manifest["cross_scale_transfer"]
    transfer_pairs: List[Dict[str, Any]] = []
    transfer_summary: List[Dict[str, Any]] = []
    pairs_csv = _within(root, transfer_spec["pairs_csv"])
    diag_csv = _within(root, transfer_spec["diagnostic_csv"])
    diag_rt_index: Dict[tuple[str, str, str], float] = {}
    if diag_csv:
        for row in _read_csv_rows(diag_csv):
            if row.get("experiment") == "transfer" and row.get("source_tier") == transfer_spec["source_scale"]:
                rt = _num(row.get("runtime_s"))
                if rt is not None:
                    diag_rt_index[(row.get("tier", ""), row.get("method", ""), row.get("instance_id", ""))] = rt

    unseen_lookup = {(c["scale"], c["method"]): c for c in unseen_cells}
    if pairs_csv:
        for row in _read_csv_rows(pairs_csv):
            scale = row.get("scale", "")
            m_id = row.get("method", "")
            if m_id not in method_by_id:
                continue
            iid = row.get("instance", "")
            transfer_pairs.append({
                "target_scale": scale,
                "method": m_id,
                "method_label": method_by_id[m_id]["label"],
                "instance_id": iid,
                "timeout": int(_num(row.get("timeout")) or 0),
                "strict_valid": bool(_bool(row.get("strict_valid"))),
                "strict_pct": _num(row.get("strict_pct")),
                "diagnostic_pct": _num(row.get("diagnostic_pct")),
                "diagnostic_cutoff_s": _num(row.get("diagnostic_cutoff")),
                "diagnostic_runtime_s": diag_rt_index.get((scale, m_id, iid)),
            })

        for scale in transfer_spec["target_scales"]:
            for m_id in transfer_spec["methods"]:
                sub = [r for r in transfer_pairs if r["target_scale"] == scale and r["method"] == m_id]
                if not sub:
                    continue
                m_info = method_by_id[m_id]
                native = unseen_lookup.get((scale, m_id), {})
                native_j = native.get("mean_normalized_profit_pct")
                native_rt = native.get("mean_runtime_s")
                strict_j = mean(r["strict_pct"] for r in sub if r["strict_pct"] is not None)
                diag_j = mean(r["diagnostic_pct"] for r in sub if r["diagnostic_pct"] is not None)
                diag_rts = [r["diagnostic_runtime_s"] for r in sub if r["diagnostic_runtime_s"] is not None]
                diag_rt = mean(diag_rts) if diag_rts else None
                timeouts = sum(r["timeout"] for r in sub)
                transfer_summary.append({
                    "target_scale": scale,
                    "method": m_id,
                    "method_label": m_info["label"],
                    "color": m_info["color"],
                    "instances": len(sub),
                    "native_pct": native_j,
                    "strict_pct": strict_j,
                    "timeouts": timeouts,
                    "diagnostic_pct": diag_j,
                    "delta_diag_minus_native_pp": (diag_j - native_j) if (diag_j is not None and native_j is not None) else None,
                    "native_runtime_s": native_rt,
                    "diagnostic_runtime_s": diag_rt,
                })

    # 5. Controlled 300-3 mechanism ablations
    ablation_spec = manifest["mechanism_ablations"]
    variant_labels = {v["id"]: v["label"] for v in ablation_spec["variants"]}
    variant_order = {v["id"]: idx for idx, v in enumerate(ablation_spec["variants"])}
    ablation_summary: List[Dict[str, Any]] = []
    ablation_runs: List[Dict[str, Any]] = []
    ablation_unseen: List[Dict[str, Any]] = []

    ab_sum_csv = _within(root, ablation_spec["summary_csv"])
    if ab_sum_csv:
        for row in _read_csv_rows(ab_sum_csv):
            gid = row.get("group", "")
            dev_s_mean = _num(row.get("dev_seconds_mean"))
            dev_s_sd = _num(row.get("dev_seconds_sd"))
            tok_mean = _num(row.get("tokens_mean"))
            tok_sd = _num(row.get("tokens_sd"))
            ablation_summary.append({
                "variant_id": gid,
                "variant": variant_labels.get(gid, gid),
                "replications": int(_num(row.get("n")) or 3),
                "dev_pct_mean": _num(row.get("development_pct_mean")),
                "dev_pct_sd": _num(row.get("development_pct_sd")),
                "unseen_pct_mean": _num(row.get("unseen_pct_mean")),
                "unseen_pct_sd": _num(row.get("unseen_pct_sd")),
                "formal_evaluations_mean": _num(row.get("formal_evaluations_mean")),
                "formal_evaluations_sd": _num(row.get("formal_evaluations_sd")),
                "dev_minutes_mean": (dev_s_mean / 60.0) if dev_s_mean is not None else None,
                "dev_minutes_sd": (dev_s_sd / 60.0) if dev_s_sd is not None else None,
                "tokens_m_mean": (tok_mean / 1_000_000.0) if tok_mean is not None else None,
                "tokens_m_sd": (tok_sd / 1_000_000.0) if tok_sd is not None else None,
            })
        ablation_summary.sort(key=lambda r: variant_order.get(r["variant_id"], 99))

    ab_runs_csv = _within(root, ablation_spec["runs_csv"])
    if ab_runs_csv:
        for row in _read_csv_rows(ab_runs_csv):
            gid = row.get("group", "")
            dev_s = _num(row.get("dev_seconds"))
            tok = _num(row.get("tokens"))
            report_raw = row.get("report", "")
            report_path = _within(root, report_raw) if report_raw else None
            sol_rel = None
            if report_path and (report_path.parent / "solution.py").is_file():
                sol_rel = str((report_path.parent / "solution.py").relative_to(root))
            ablation_runs.append({
                "variant_id": gid,
                "variant": variant_labels.get(gid, gid),
                "replication": int(_num(row.get("rep")) or 1),
                "dev_pct": _num(row.get("development_pct")),
                "unseen_pct": _num(row.get("unseen_pct")),
                "formal_evaluations": int(_num(row.get("formal_evaluations")) or 0),
                "dev_minutes": (dev_s / 60.0) if dev_s is not None else None,
                "tokens_m": (tok / 1_000_000.0) if tok is not None else None,
                "source_rel_path": sol_rel,
            })
        ablation_runs.sort(key=lambda r: (variant_order.get(r["variant_id"], 99), r["replication"]))

    for csv_key, allow_groups in (("unseen_full_csv", {"full"}), ("unseen_new_csv", {"function", "isolated"})):
        u_csv = _within(root, ablation_spec[csv_key])
        if not u_csv:
            continue
        for row in _read_csv_rows(u_csv):
            gid = row.get("group", "")
            if gid not in allow_groups:
                continue
            ablation_unseen.append({
                "variant_id": gid,
                "variant": variant_labels.get(gid, gid),
                "replication": int(_num(row.get("rep")) or 1),
                "instance_id": row.get("instance", ""),
                "valid": bool(_bool(row.get("valid"))),
                "timeout": bool(_bool(row.get("timeout"))),
                "reward_pct": _num(row.get("reward_pct")),
                "runtime_s": _num(row.get("runtime_s")),
            })

    # 6. Decoupled energy & storage robustness on 300-3
    rob_spec = manifest["decoupled_robustness"]
    aliases = rob_spec.get("method_aliases", {})
    robustness_summary: List[Dict[str, Any]] = []
    robustness_pairs: List[Dict[str, Any]] = []
    rob_sum_csv = _within(root, rob_spec["summary_csv"])
    if rob_sum_csv:
        for row in _read_csv_rows(rob_sum_csv):
            raw_m = row.get("method", "")
            m_id = aliases.get(raw_m, raw_m)
            m_label = method_by_id.get(m_id, {}).get("label", raw_m)
            robustness_summary.append({
                "split": row.get("split", ""),
                "method": m_id,
                "method_label": m_label,
                "instances": int(_num(row.get("n")) or 0),
                "original_pct": _num(row.get("original_pct")),
                "decoupled_pct": _num(row.get("changed_pct")),
                "delta_pp": _num(row.get("delta_pp")),
                "original_feasible": int(_num(row.get("original_feasible")) or 0),
                "decoupled_feasible": int(_num(row.get("changed_feasible")) or 0),
            })

    rob_pairs_csv = _within(root, rob_spec["pairs_csv"])
    if rob_pairs_csv:
        for row in _read_csv_rows(rob_pairs_csv):
            raw_m = row.get("method", "")
            m_id = aliases.get(raw_m, raw_m)
            m_label = method_by_id.get(m_id, {}).get("label", raw_m)
            robustness_pairs.append({
                "split": row.get("split", ""),
                "instance_id": row.get("instance", ""),
                "rule": row.get("rule", ""),
                "method": m_id,
                "method_label": m_label,
                "valid": bool(_bool(row.get("valid"))),
                "timeout": bool(_bool(row.get("timeout"))),
                "reward_pct": _num(row.get("reward_pct")),
                "runtime_s": _num(row.get("runtime_s")),
            })

    # 7. Local testing activity & solver module matrix
    local_activity: List[Dict[str, Any]] = []
    act_csv = _within(root, manifest.get("local_activity_csv", ""))
    if act_csv:
        for row in _read_csv_rows(act_csv):
            m_id = row.get("method", "")
            local_activity.append({
                "scale": row.get("scale", ""),
                "method": m_id,
                "method_label": method_by_id.get(m_id, {}).get("label", m_id),
                "shell_calls": int(_num(row.get("shell_calls")) or 0),
                "local_execution_calls": int(_num(row.get("local_execution_calls_screened")) or 0),
                "identified_solver_tests": int(_num(row.get("identified_local_test_calls")) or 0),
                "archived_solver_versions": int(_num(row.get("archived_solver_versions")) or 0),
            })

    has_data = any(c["mean_normalized_profit_pct"] is not None for c in main_cells)
    return copy_json({
        "manifest": manifest,
        "results_root": str(root),
        "has_data": has_data,
        "scales": scales,
        "methods": methods,
        "main_cells": main_cells,
        "main_instances": main_instances,
        "cpsat_summary": cpsat_summary,
        "cpsat_rows": cpsat_rows,
        "unseen_cells": unseen_cells,
        "unseen_instances": unseen_instances,
        "transfer_summary": transfer_summary,
        "transfer_pairs": transfer_pairs,
        "ablation_summary": ablation_summary,
        "ablation_runs": ablation_runs,
        "ablation_unseen": ablation_unseen,
        "robustness_summary": robustness_summary,
        "robustness_pairs": robustness_pairs,
        "local_activity": local_activity,
        "deepseek_solver_modules": manifest.get("deepseek_solver_modules", {}),
        "schedule_records": schedule_records,
    })
