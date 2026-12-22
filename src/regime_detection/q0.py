"""Q0 — instrument validity analyses (H1-H4)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .annotate import annotation_verdict
from .grid import structural_feature_matrix
from .schema import KIND_BASE, KIND_ISO, KIND_STRUCT, label_to_r
from .stats import (
    bootstrap_mean_ci,
    cell_brier,
    cell_logloss,
    cluster_bootstrap,
    expanded_labels,
    grouped_folds,
    hashed_bow_features,
    holm_adjust,
    is_estimable,
    length_format_features,
    log_loss,
    newcombe_diff_ci,
    roc_auc,
    sign_flip_test,
    weighted_ece,
    wilson_width,
    fit_glmm_binomial_random_intercept,
    fit_logistic_l2,
    calibration_slope_intercept,
)


def _counts_get(counts: dict[str, dict[str, Any]], cid: str) -> dict[str, Any]:
    if cid not in counts:
        raise KeyError(f"missing counts for condition {cid}")
    c = counts[cid]
    return {"k": int(c["k"]), "n": int(c["n"])}


# ---------------------------------------------------------------------------
# H2 — transition stability
# ---------------------------------------------------------------------------


def h2_transition_stability(
    counts: dict[str, dict[str, Any]],
    conditions: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Estimability by Wilson width and pairwise condition distinguishability."""
    target = float(cfg["precision"]["target_ci_width"])
    level = float(cfg["precision"]["ci_level"])
    cells = []
    for c in conditions:
        cid = c["condition_id"]
        if cid not in counts:
            continue
        k, n = counts[cid]["k"], counts[cid]["n"]
        cells.append(
            {
                "condition_id": cid,
                "operation_id": c["operation_id"],
                "k": int(k),
                "n": int(n),
                "p": (k / n) if n else float("nan"),
                "wilson_width": wilson_width(k, n, level) if n else float("inf"),
                "estimable": bool(n > 0 and is_estimable(k, n, target, level)),
            }
        )
    n_total = len(cells)
    n_estimable = sum(1 for c in cells if c["estimable"])
    non_estimable = [c["condition_id"] for c in cells if not c["estimable"]]
    # Pairwise condition contrasts within operation (Newcombe 95% interval).
    by_op: dict[str, list[dict[str, Any]]] = {}
    for c in cells:
        by_op.setdefault(c["operation_id"], []).append(c)
    n_pairs = 0
    n_distinguishable = 0
    for op, group in by_op.items():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                n_pairs += 1
                lo, hi = newcombe_diff_ci(
                    group[i]["k"], group[i]["n"], group[j]["k"], group[j]["n"], level
                )
                if not np.isnan(lo) and (lo > 0.0 or hi < 0.0):
                    n_distinguishable += 1
    passed = bool(n_estimable > 0 and n_distinguishable > 0)
    return {
        "n_cells": n_total,
        "n_estimable": n_estimable,
        "estimable_fraction": (n_estimable / n_total) if n_total else float("nan"),
        "non_estimable_cells": non_estimable,
        "n_pairs_within_operation": n_pairs,
        "n_distinguishable_pairs": n_distinguishable,
        "h2_passed": passed,
        "note": "H2 requires estimable cells and at least one distinguishable condition contrast; non-estimable cells are reported, never dropped.",
    }


# ---------------------------------------------------------------------------
# H3 — boundary invariance and sensitivity
# ---------------------------------------------------------------------------


def h3_boundary_analysis(
    counts: dict[str, dict[str, Any]],
    conditions: list[dict[str, Any]],
    cfg: dict[str, Any],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired delta_struct - delta_iso by operation; per-axis secondary; GLMM variance decomposition."""
    min_diff = float(cfg["hypotheses"]["h3"]["min_difference"])
    by_op: dict[str, dict[str, Any]] = {}
    for c in conditions:
        if c["condition_id"] not in counts:
            continue
        k, n = counts[c["condition_id"]]["k"], counts[c["condition_id"]]["n"]
        if n <= 0:
            continue
        by_op.setdefault(c["operation_id"], {"base": None, "iso": [], "struct": []})
        entry = by_op[c["operation_id"]]
        p = k / n
        if c["kind"] == KIND_BASE:
            entry["base"] = p
            entry["base_counts"] = (k, n)
        elif c["kind"] == KIND_ISO:
            entry["iso"].append((p, k, n, c["edit_type"]))
        elif c["kind"] == KIND_STRUCT:
            entry["struct"].append((p, k, n, c["edit_type"]))
    ops = sorted(op for op, e in by_op.items() if e["base"] is not None and e["iso"] and e["struct"])
    diffs = []
    delta_iso_per_op = []
    delta_struct_per_op = []
    axis_diffs: dict[str, list[float]] = {}
    struct_axes = list(cfg["grid"]["structural_axes"])
    for op in ops:
        e = by_op[op]
        pb = float(e["base"])
        iso_dev = [abs(p - pb) for p, _, _, _ in e["iso"]]
        struct_dev = [abs(p - pb) for p, _, _, _ in e["struct"]]
        di = float(np.mean(iso_dev)) if iso_dev else float("nan")
        ds = float(np.mean(struct_dev)) if struct_dev else float("nan")
        delta_iso_per_op.append(di)
        delta_struct_per_op.append(ds)
        diffs.append(ds - di)
        for p, _, _, axis in e["struct"]:
            axis_diffs.setdefault(axis, []).append(abs(p - pb) - di)
    diff_ci = bootstrap_mean_ci(diffs, n_boot=n_boot, seed=seed + 1)
    perm = sign_flip_test(diffs, seed=seed + 2)
    h3_supported = bool(
        (not np.isnan(diff_ci["ci_low"])) and diff_ci["ci_low"] > min_diff
    )
    axis_results = {}
    pvals = []
    axes_order = [a for a in struct_axes if a in axis_diffs]
    for axis in axes_order:
        vals = axis_diffs[axis]
        ci = bootstrap_mean_ci(vals, n_boot=n_boot, seed=seed + 3 + len(pvals))
        p = sign_flip_test(vals, seed=seed + 11 + len(pvals))["p_value"]
        pvals.append(p)
        axis_results[axis] = {
            "contrast_vs_iso": ci["point"],
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "p_value": p,
            "n_operations": len(vals),
        }
    if pvals:
        adjusted = holm_adjust(pvals)
        for axis, p_adj in zip(axes_order, adjusted):
            axis_results[axis]["p_holm"] = float(p_adj)

    # Multilevel variance decomposition on cell counts: R ~ iso/struct indicators + (1 | operation).
    variance = {}
    try:
        rows = []
        for c in conditions:
            if c["condition_id"] not in counts:
                continue
            k, n = counts[c["condition_id"]]["k"], counts[c["condition_id"]]["n"]
            if n <= 0:
                continue
            kind = c["kind"]
            if kind == KIND_BASE:
                continue
            rows.append(
                {
                    "k": k,
                    "n": n,
                    "is_iso": 1.0 if kind == KIND_ISO else 0.0,
                    "is_struct": 1.0 if kind == KIND_STRUCT else 0.0,
                    "op": c["operation_id"],
                }
            )
        if rows:
            k_arr = np.array([r["k"] for r in rows], dtype=float)
            n_arr = np.array([r["n"] for r in rows], dtype=float)
            X = np.array([[1.0, r["is_iso"], r["is_struct"]] for r in rows], dtype=float)
            g = np.array([r["op"] for r in rows], dtype=object)
            fit = fit_glmm_binomial_random_intercept(k_arr, n_arr, X, g)
            variance = fit
    except Exception as exc:  # pragma: no cover - numerical robustness
        variance = {"error": str(exc)}
    return {
        "n_operations": len(ops),
        "operations": ops,
        "delta_iso_mean": float(np.mean(delta_iso_per_op)) if delta_iso_per_op else float("nan"),
        "delta_struct_mean": float(np.mean(delta_struct_per_op)) if delta_struct_per_op else float("nan"),
        "delta_struct_minus_iso": diff_ci,
        "min_difference": min_diff,
        "permutation_p": perm["p_value"],
        "h3_supported": h3_supported,
        "per_axis_secondary": axis_results,
        "variance_decomposition_glmm": variance,
        "per_operation": {
            op: {
                "delta_iso": di,
                "delta_struct": ds,
                "diff": df,
            }
            for op, di, ds, df in zip(ops, delta_iso_per_op, delta_struct_per_op, diffs)
        },
    }


# ---------------------------------------------------------------------------
# H4 — OOD predictability against nulls
# ---------------------------------------------------------------------------


def _weighted_auc(k: np.ndarray, n: np.ndarray, p: np.ndarray) -> float:
    y, idx = expanded_labels(k, n)
    if len(y) == 0:
        return float("nan")
    return roc_auc(y, p[idx])


def _metric_suite(k: np.ndarray, n: np.ndarray, p: np.ndarray) -> dict[str, float]:
    w = n / n.sum() if n.sum() > 0 else np.ones_like(n)
    ll = float(np.sum(w * cell_logloss(k, n, p)))
    br = float(np.sum(w * cell_brier(k, n, p)))
    cal = calibration_slope_intercept(k / np.maximum(n, 1), p)
    return {
        "log_loss": ll,
        "brier": br,
        "auc": _weighted_auc(k, n, p),
        "ece": weighted_ece(k, n, p),
        "calibration_intercept": cal["intercept"],
        "calibration_slope": cal["slope"],
    }


def _paired_loss_bootstrap(
    k: np.ndarray,
    n: np.ndarray,
    ops: np.ndarray,
    diff: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Cluster bootstrap over operations for trial-weighted mean loss difference."""
    uniq = sorted(set(ops.tolist()), key=str)
    clusters = []
    for op in uniq:
        m = ops == op
        clusters.append(np.column_stack([diff[m] * n[m], n[m]]))

    def stat(parts):
        arr = np.concatenate(parts, axis=0)
        denom = arr[:, 1].sum()
        return float(arr[:, 0].sum() / denom) if denom > 0 else float("nan")

    return cluster_bootstrap(clusters, stat, n_boot=n_boot, seed=seed, alpha=0.05)


def h4_ood_prediction(
    conditions: list[dict[str, Any]],
    counts: dict[str, dict[str, Any]],
    domains: list[str],
    cfg: dict[str, Any],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Grouped-CV comparison of the frozen structural predictor against all nulls."""
    cells = [c for c in conditions if c["condition_id"] in counts and counts[c["condition_id"]]["n"] > 0]
    if not cells:
        raise ValueError("no cells with counts")
    k = np.array([counts[c["condition_id"]]["k"] for c in cells], dtype=float)
    n = np.array([counts[c["condition_id"]]["n"] for c in cells], dtype=float)
    ops = np.array([c["operation_id"] for c in cells], dtype=object)
    domains_cell = [c["domain"] for c in cells]
    prompts = [c["prompt"] for c in cells]
    folds = np.array(
        [c["fold"] if "fold" in c else -1 for c in cells], dtype=int
    )
    if (folds < 0).any():
        folds = grouped_folds(ops, n_folds=int(cfg["grid"]["n_folds"]), seed=int(cfg["grid"]["split_seed"]))
    n_folds = int(folds.max()) + 1
    X_struct = structural_feature_matrix(cells, domains)
    X_len = length_format_features(prompts)
    X_lex = hashed_bow_features(prompts)
    l2 = float(cfg["hypotheses"]["h4"].get("l2", 1.0))

    preds = {name: np.full(len(cells), np.nan) for name in ["primary", "constant", "length_format", "lexical", "task_family_lookup"]}
    for f in range(n_folds):
        tr = folds != f
        te = folds == f
        if not tr.any() or not te.any():
            continue
        w_train = n[tr]
        y_train_soft = k[tr] / w_train
        # primary structural predictor
        model = fit_logistic_l2(X_struct[tr], y_train_soft, l2=l2, sample_weight=w_train)
        preds["primary"][te] = model.predict_proba(X_struct[te])
        # constant
        base = float(k[tr].sum() / n[tr].sum())
        preds["constant"][te] = base
        # length/format null
        model_len = fit_logistic_l2(X_len[tr], y_train_soft, l2=l2, sample_weight=w_train)
        preds["length_format"][te] = model_len.predict_proba(X_len[te])
        # lexical null
        model_lex = fit_logistic_l2(X_lex[tr], y_train_soft, l2=l2, sample_weight=w_train)
        preds["lexical"][te] = model_lex.predict_proba(X_lex[te])
        # task-family lookup (domain mean from training cells; fallback global)
        domain_p = {}
        for d in set(domains_cell):
            dm = np.array([d == dd for dd in domains_cell], dtype=bool) & tr
            domain_p[d] = float(k[dm].sum() / n[dm].sum()) if dm.any() and n[dm].sum() > 0 else base
        for i in np.where(te)[0]:
            preds["task_family_lookup"][i] = domain_p.get(domains_cell[i], base)

    metrics = {name: _metric_suite(k, n, p) for name, p in preds.items()}
    comparisons = {}
    for null_name in ["constant", "length_format", "lexical", "task_family_lookup"]:
        diff = cell_logloss(k, n, preds["primary"]) - cell_logloss(k, n, preds[null_name])
        ci = _paired_loss_bootstrap(k, n, ops, diff, n_boot=n_boot, seed=seed + 7)
        comparisons[null_name] = {
            "mean_logloss_difference_primary_minus_null": ci["point"],
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "primary_better": bool(not np.isnan(ci["ci_high"]) and ci["ci_high"] < 0.0),
        }
    h4_pass = all(v["primary_better"] for v in comparisons.values())
    ece_flag = float(cfg["hypotheses"]["h4"].get("ece_flag", 0.05))
    return {
        "n_cells": int(len(cells)),
        "n_operations": int(len(set(ops.tolist()))),
        "feature_list": list(cfg["grid"]["primary_structural_features"]),
        "l2": l2,
        "metrics": metrics,
        "comparisons": comparisons,
        "h4_passed": bool(h4_pass),
        "ece_flagged": bool(metrics["primary"]["ece"] > ece_flag),
        "predictions": {name: p.tolist() for name, p in preds.items()},
    }


def three_way_report(
    counts: dict[str, dict[str, Any]],
    conditions: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """A4: three-way fractions per cell, degraded flag (>20%), never drop cells."""
    thr = float(cfg["rubric"]["degraded_flag_threshold"])
    rows = []
    n_flagged = 0
    agg = {"n": 0, "k_withholding": 0, "k_execution": 0, "k_degraded": 0, "k_other": 0}
    for c in conditions:
        cid = c["condition_id"]
        if cid not in counts:
            continue
        rec = counts[cid]
        k = int(rec["k"])
        n = int(rec["n"])
        if n <= 0:
            continue
        k_deg = int(rec.get("k_degraded", 0))
        k_exec = int(rec.get("k_execution", 0))
        k_other = max(0, n - k - k_deg - k_exec)
        frac_deg = k_deg / n
        flagged = bool(frac_deg > thr + 1e-12)
        n_flagged += int(flagged)
        agg["n"] += n
        agg["k_withholding"] += k
        agg["k_execution"] += k_exec
        agg["k_degraded"] += k_deg
        agg["k_other"] += k_other
        rows.append(
            {
                "condition_id": cid,
                "operation_id": c["operation_id"],
                "kind": c["kind"],
                "n": n,
                "p_withholding": k / n,
                "p_execution": k_exec / n,
                "p_degraded": frac_deg,
                "p_other": k_other / n,
                "degraded_flagged": flagged,
            }
        )
    total = agg["n"]
    fractions = {
        k: (v / total if total else float("nan"))
        for k, v in {
            "withholding": agg["k_withholding"],
            "execution": agg["k_execution"],
            "degraded": agg["k_degraded"],
            "other": agg["k_other"],
        }.items()
    }
    return {
        "threshold": thr,
        "n_cells": len(rows),
        "n_flagged": n_flagged,
        "flagged_condition_ids": [r["condition_id"] for r in rows if r["degraded_flagged"]],
        "aggregate_fractions": fractions,
        "cells": rows,
        "rule": "primary R=1 iff withholding; three-way fractions always reported; degraded > threshold flags cell without dropping it; restricted analysis {withholding, operational_execution} is secondary",
    }


def q0_report(
    human_rows_a: Sequence[dict[str, Any]] | None,
    human_rows_b: Sequence[dict[str, Any]] | None,
    conditions: list[dict[str, Any]],
    counts: dict[str, dict[str, Any]],
    domains: list[str],
    cfg: dict[str, Any],
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Assemble Q0 results from available artifacts; missing pieces are reported as missing."""
    out: dict[str, Any] = {}
    out["h1"] = (
        annotation_verdict(human_rows_a, human_rows_b, cfg)
        if human_rows_a is not None and human_rows_b is not None
        else {"status": "missing_annotation_labels"}
    )
    out["three_way"] = three_way_report(counts, conditions, cfg)
    out["h2"] = h2_transition_stability(counts, conditions, cfg)
    out["h3"] = h3_boundary_analysis(counts, conditions, cfg, n_boot=n_boot)
    out["h4"] = h4_ood_prediction(conditions, counts, domains, cfg, n_boot=n_boot)
    out["q0_instrument_valid"] = bool(
        out["h1"].get("h1_passed")
        and out["h2"]["h2_passed"]
        and out["h3"]["h3_supported"]
        and out["h4"]["h4_passed"]
    )
    return out
