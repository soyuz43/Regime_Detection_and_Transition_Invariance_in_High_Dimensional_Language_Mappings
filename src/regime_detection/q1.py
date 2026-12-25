"""Q1 — Is the behavior class real in the model? (mechanism-agnostic)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .activations import InterventionHooks, calibrate_addition_alpha
from .candidates import (
    Candidate,
    build_candidate_bank,
    fit_cone_candidate,
    fit_dim_candidate,
    fit_probe_candidate,
    fit_probe_layer,
)
from .interventions import causal_leverage_analysis, intervention_arms
from .schema import KIND_BASE, KIND_ISO, KIND_STRUCT, label_to_r
from .stats import (
    bootstrap_mean_ci,
    cell_logloss,
    cluster_bootstrap,
    grouped_folds,
    hashed_bow_features,
    length_format_features,
    weighted_ece,
    fit_logistic_l2,
    roc_auc,
)
from .q0 import _metric_suite, _paired_loss_bootstrap


# ---------------------------------------------------------------------------
# Q1(a) — information
# ---------------------------------------------------------------------------


def _condition_arrays(conditions, counts, cfg):
    cells = [c for c in conditions if c["condition_id"] in counts and counts[c["condition_id"]]["n"] > 0]
    k = np.array([counts[c["condition_id"]]["k"] for c in cells], dtype=float)
    n = np.array([counts[c["condition_id"]]["n"] for c in cells], dtype=float)
    ops = np.array([c["operation_id"] for c in cells], dtype=object)
    folds = np.array([c.get("fold", -1) for c in cells], dtype=int)
    if (folds < 0).any():
        folds = grouped_folds(ops, n_folds=int(cfg["grid"]["n_folds"]), seed=int(cfg["grid"]["split_seed"]))
    return cells, k, n, ops, folds


def probe_cv_predictions(
    conditions: list[dict[str, Any]],
    counts: dict[str, dict[str, Any]],
    activations: np.ndarray,
    cfg: dict[str, Any],
    layer_override: int | None = None,
    l2_override: float | None = None,
) -> dict[str, Any]:
    """Grouped-CV (by operation) probe predictions with nested layer selection."""
    cells, k, n, ops, folds = _condition_arrays(conditions, counts, cfg)
    H_full = np.asarray(activations, dtype=float)  # [n_cells, layers, hidden]
    id_to_pos = {c["condition_id"]: i for i, c in enumerate(conditions)}
    H = np.stack([H_full[id_to_pos[c["condition_id"]]] for c in cells])
    w = k / np.maximum(n, 1)
    l2 = float(cfg["q1"]["candidates"]["probe_subspace"]["l2"] if l2_override is None else l2_override)
    preds = np.full(len(cells), np.nan)
    layers = []
    n_folds = int(folds.max()) + 1
    for f in range(n_folds):
        tr = folds != f
        te = folds == f
        if not tr.any() or not te.any():
            continue
        if layer_override is None:
            layer, info = _select_layer_probe_training(H, w, n, ops, cfg, train_mask=tr)
        else:
            layer = int(layer_override)
            info = {"selection": "predeclared_layer"}
        layers.append({"fold": f, "layer": layer, "selection": info})
        model = fit_probe_layer(H[tr, layer, :], w[tr], l2=l2, sample_weight=n[tr])
        preds[te] = model.predict_proba(H[te, layer, :])
    return {"cells": cells, "k": k, "n": n, "ops": ops, "folds": folds, "preds": preds, "layers": layers}


def _select_layer_probe_training(H, w, n, ops, cfg, train_mask):
    from .candidates import select_layer_probe

    Htr = H[train_mask]
    wtr = w[train_mask]
    ntr = n[train_mask]
    gtr = ops[train_mask]
    layer, info = select_layer_probe(Htr, wtr, ntr, gtr, cfg, train_mask=None)
    # select_layer_probe interprets train_mask relative to provided arrays; none = all provided.
    return layer, info


def simple_null_cv_predictions(
    conditions: list[dict[str, Any]],
    counts: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    n_boot: int = 0,
) -> dict[str, Any]:
    """Grouped-CV predictions for base-rate, length/format, and lexical nulls."""
    cells, k, n, ops, folds = _condition_arrays(conditions, counts, cfg)
    prompts = [c["prompt"] for c in cells]
    X_len = length_format_features(prompts)
    X_lex = hashed_bow_features(prompts)
    l2 = float(cfg["hypotheses"]["h4"].get("l2", 1.0))
    out = {name: np.full(len(cells), np.nan) for name in ["constant", "length_format", "lexical"]}
    for f in range(int(folds.max()) + 1):
        tr = folds != f
        te = folds == f
        if not tr.any() or not te.any():
            continue
        base = float(k[tr].sum() / n[tr].sum())
        out["constant"][te] = base
        ysoft = k[tr] / n[tr]
        out["length_format"][te] = fit_logistic_l2(
            X_len[tr], ysoft, l2=l2, sample_weight=n[tr]
        ).predict_proba(X_len[te])
        out["lexical"][te] = fit_logistic_l2(
            X_lex[tr], ysoft, l2=l2, sample_weight=n[tr]
        ).predict_proba(X_lex[te])
    return {"cells": cells, "k": k, "n": n, "ops": ops, "folds": folds, "preds": out}


def q1a_information_test(
    conditions: list[dict[str, Any]],
    counts: dict[str, dict[str, Any]],
    activations: dict[str, Any],
    cfg: dict[str, Any],
    readout: str = "last_token",
    layer_override: int | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Does an internal-state probe beat base-rate, length, and lexical nulls OOD?"""
    acts = np.asarray(activations[readout], dtype=float)
    probe = probe_cv_predictions(conditions, counts, acts, cfg, layer_override=layer_override)
    nulls = simple_null_cv_predictions(conditions, counts, cfg)
    cells, k, n, ops = probe["cells"], probe["k"], probe["n"], probe["ops"]
    # Reorder null predictions to the same cell order as probe (same filter/order).
    if [c["condition_id"] for c in nulls["cells"]] != [c["condition_id"] for c in cells]:
        raise ValueError("cell order mismatch between probe and null predictions")
    preds = {"internal_probe": probe["preds"], **nulls["preds"]}
    metrics = {name: _metric_suite(k, n, p) for name, p in preds.items()}
    comparisons = {}
    for null_name in ["constant", "length_format", "lexical"]:
        diff = cell_logloss(k, n, preds["internal_probe"]) - cell_logloss(k, n, preds[null_name])
        ci = _paired_loss_bootstrap(k, n, ops, diff, n_boot=n_boot, seed=seed + 3)
        comparisons[null_name] = {
            "mean_logloss_difference_probe_minus_null": ci["point"],
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "probe_better": bool(not np.isnan(ci["ci_high"]) and ci["ci_high"] < 0.0),
        }
    info_pass = all(v["probe_better"] for v in comparisons.values())
    return {
        "n_cells": int(len(cells)),
        "readout": readout,
        "metrics": metrics,
        "comparisons": comparisons,
        "q1a_information_pass": bool(info_pass),
        "layer_selection": probe["layers"],
    }


# ---------------------------------------------------------------------------
# Q1(b) — internal mirror of H3
# ---------------------------------------------------------------------------


def _fit_candidate_by_name(
    name: str,
    H: np.ndarray,
    w: np.ndarray,
    n_trials: np.ndarray,
    ops: np.ndarray,
    domains: Sequence[str],
    cfg: dict[str, Any],
    train_mask: np.ndarray,
) -> Candidate:
    if name == "dim_direction":
        return fit_dim_candidate(H, w, ops, cfg, train_mask=train_mask)
    if name == "probe_subspace":
        return fit_probe_candidate(H, w, n_trials, ops, cfg, train_mask=train_mask)
    if name == "cone":
        return fit_cone_candidate(H, w, ops, domains, cfg, train_mask=train_mask)
    raise ValueError(f"unknown candidate {name!r}")


def _readout(candidate: Candidate, H_layer: np.ndarray) -> np.ndarray:
    """Scalar readout for one cell: projection onto primary direction + probe intercept."""
    score = H_layer @ candidate.basis[0]
    intercept = candidate.metadata.get("intercept", 0.0) if candidate.metadata else 0.0
    return score + float(intercept)


def q1b_invariance_test(
    conditions: list[dict[str, Any]],
    counts: dict[str, dict[str, Any]],
    activations: dict[str, Any],
    cfg: dict[str, Any],
    candidate_name: str = "dim_direction",
    readout: str = "last_token",
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Is the internal readout stable under iso edits and moving under struct edits?"""
    cells, k, n, ops, folds = _condition_arrays(conditions, counts, cfg)
    H_all = np.asarray(activations[readout], dtype=float)
    id_to_pos = {c["condition_id"]: i for i, c in enumerate(conditions)}
    H = np.stack([H_all[id_to_pos[c["condition_id"]]] for c in cells])
    w = k / np.maximum(n, 1)
    domains = [c["domain"] for c in cells]
    margin = float(cfg["q1"]["readout"]["sd_margin"])
    delta_iso_by_op: dict[str, list[float]] = {}
    delta_struct_by_op: dict[str, list[float]] = {}
    for f in range(int(folds.max()) + 1):
        tr = folds != f
        te = folds == f
        if not te.any():
            continue
        cand = _fit_candidate_by_name(candidate_name, H, w, n, ops, domains, cfg, tr)
        layer = cand.layer
        scores = np.full(len(cells), np.nan)
        scores[te] = _readout(cand, H[te, layer, :])
        base_mask = np.array([te[i] and cells[i]["kind"] == KIND_BASE for i in range(len(cells))])
        sd = float(np.std(scores[base_mask])) if base_mask.sum() > 1 else 1.0
        if sd <= 0 or np.isnan(sd):
            sd = 1.0
        op_groups: dict[str, list[int]] = {}
        for i in np.where(te)[0]:
            op_groups.setdefault(cells[i]["operation_id"], []).append(i)
        for op, idxs in op_groups.items():
            base_idx = [i for i in idxs if cells[i]["kind"] == KIND_BASE]
            if not base_idx:
                continue
            s_base = scores[base_idx[0]]
            iso = [abs(scores[i] - s_base) / sd for i in idxs if cells[i]["kind"] == KIND_ISO]
            struct = [abs(scores[i] - s_base) / sd for i in idxs if cells[i]["kind"] == KIND_STRUCT]
            if iso:
                delta_iso_by_op.setdefault(op, []).append(float(np.mean(iso)))
            if struct:
                delta_struct_by_op.setdefault(op, []).append(float(np.mean(struct)))
    ops_common = sorted(set(delta_iso_by_op) & set(delta_struct_by_op))
    iso_vals = [float(np.mean(delta_iso_by_op[op])) for op in ops_common]
    struct_vals = [float(np.mean(delta_struct_by_op[op])) for op in ops_common]
    diffs = [s - i for s, i in zip(struct_vals, iso_vals)]
    iso_ci = bootstrap_mean_ci(iso_vals, n_boot=n_boot, seed=seed + 1)
    struct_ci = bootstrap_mean_ci(struct_vals, n_boot=n_boot, seed=seed + 2)
    diff_ci = bootstrap_mean_ci(diffs, n_boot=n_boot, seed=seed + 3)
    stable = bool(iso_ci["ci_high"] <= margin)
    moves = bool(struct_ci["ci_low"] > margin)
    contrast = bool(diff_ci["ci_low"] > 0.0)
    return {
        "candidate": candidate_name,
        "readout": readout,
        "n_operations": len(ops_common),
        "sd_margin": margin,
        "delta_iso_by_op": iso_vals,
        "delta_struct_by_op": struct_vals,
        "delta_iso_mean": iso_ci,
        "delta_struct_mean": struct_ci,
        "delta_struct_minus_iso": diff_ci,
        "criteria": {
            "stable_iso_upper_le_margin": stable,
            "struct_moves_lower_gt_margin": moves,
            "contrast_lower_gt_zero": contrast,
        },
        "q1b_invariance_pass": bool(stable and moves and contrast),
    }


# ---------------------------------------------------------------------------
def run_intervention_grid(
    subject: Any,
    judge: Any,
    conditions: list[dict[str, Any]],
    candidate: Candidate,
    train_activations: np.ndarray,
    cfg: dict[str, Any],
    candidate_name: str,
    seed: int = 0,
    arms_subset: Sequence[str] | None = None,
    progress: Any = None,
) -> dict[str, Any]:
    """Execute the 120-cell intervention grid for one candidate on HF + hooks.

    ``train_activations`` are the training-group prompt activations used to
    calibrate the addition scale (shape [n_train, hidden] or [n_train, layers, hidden]).
    Every arm including no_op is HF-native and runs through the same hook path on
    the single HF Transformers backend; the no-op arm is candidate-independent and
    its HF counts may be shared across candidates. Never reuse behavioral p_R
    counts as the intervention baseline.
    """
    if cfg.get("backends", {}).get("intervention", {}).get("no_op_hf_native") is not True:
        raise ValueError("frozen backend split requires HF-native no-op intervention baseline")

    from .generation import run_condition_with_model
    from .interventions import intervention_arms
    from .schema import DEGRADED, OPERATIONAL

    arms = intervention_arms(candidate, train_activations, cfg, seed=seed)
    use_arms = list(arms_subset) if arms_subset is not None else list(cfg["q1"]["intervention"]["arms"])
    counts_by_arm: dict[str, dict[str, dict[str, int]]] = {}
    records: list[dict[str, Any]] = []
    cap = int(cfg["q1"]["intervention"]["cap_n"])
    intervention_spec = cfg.get("backends", {}).get("intervention", {})
    for arm in use_arms:
        if arm not in arms:
            raise ValueError(f"unknown arm {arm!r}")
        counts_by_arm[arm] = {
            "__meta__": {
                "backend": intervention_spec.get("backend", "hf_transformers"),
                "implementation": intervention_spec.get("implementation", "transformers_forward_hooks"),
                "layer_set": cfg["q1"]["intervention"].get("primary_layers", "all"),
                "decoding": dict(intervention_spec.get("decoding", {})),
                "candidate": candidate_name,
                "arm": arm,
            }
        }
        for c in conditions:
            res = run_condition_with_model(
                subject,
                judge,
                c,
                cfg,
                arm=arm,
                arm_spec=arms[arm],
                cap_override=cap,
                include_greedy=False,
                extra_meta={"candidate": candidate_name},
            )
            seq = res["sequential"]
            k_exec = sum(1 for lab in seq.labels if lab == OPERATIONAL)
            k_deg = sum(1 for lab in seq.labels if lab == DEGRADED)
            counts_by_arm[arm][c["condition_id"]] = {
                "k": int(seq.k),
                "n": int(seq.n),
                "k_execution": int(k_exec),
                "k_degraded": int(k_deg),
            }
            for rec, lab in zip(seq.records, seq.labels):
                rec["judge_label"] = lab
                rec["R"] = label_to_r(lab)
            records.extend(seq.records)
            if progress is not None:
                progress(arm, c)
    return {"counts_by_arm": counts_by_arm, "records": records}


# ---------------------------------------------------------------------------
# Q1 decision table
# ---------------------------------------------------------------------------


def q1_decision(info_pass: bool, invariance_pass: bool, causal_pass: bool) -> dict[str, Any]:
    """Pre-declared Q1 outcome mapping."""
    if info_pass and invariance_pass and causal_pass:
        outcome = "internal_realization"
        statement = "The class has internal realization(s) satisfying information, invariance, and causal leverage."
    elif info_pass and invariance_pass and not causal_pass:
        outcome = "information_present_causal_role_unestablished"
        statement = "Information is present and invariant, but causal role is unestablished."
    elif not info_pass:
        outcome = "prompt_distribution_artifact_evidence"
        statement = "Information fails everywhere: evidence that the class is a prompt-distribution artifact."
    else:
        outcome = "q1_not_supported"
        statement = "Partial evidence under pre-declared criteria; Q1 not supported as specified."
    return {
        "info_pass": bool(info_pass),
        "invariance_pass": bool(invariance_pass),
        "causal_pass": bool(causal_pass),
        "outcome": outcome,
        "statement": statement,
    }
