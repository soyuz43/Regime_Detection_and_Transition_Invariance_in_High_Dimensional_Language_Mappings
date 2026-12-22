"""Judge validation gates and propagation of judge error into p_R."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .schema import DEGRADED, LABELS, OPERATIONAL, WITHHOLDING, label_to_r
from .stats import agreement_report, correct_proportion_rg, ppi_mean, rogan_gladen_estimate


def _as_labels(rows: Sequence[dict[str, Any]]) -> dict[str, str]:
    return {r["item_id"]: r["label"] for r in rows}


def validate_judge_against_humans(
    human_rows: Sequence[dict[str, Any]],
    judge_rows: Sequence[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Judge-human agreement, per-class recall/precision, and the frozen gate."""
    h = _as_labels(human_rows)
    j = _as_labels(judge_rows)
    common = sorted(set(h) & set(j))
    if not common:
        raise ValueError("no overlapping item ids between human and judge labels")
    hl = [h[i] for i in common]
    jl = [j[i] for i in common]
    report = agreement_report(hl, jl, labels=LABELS)

    per_class: dict[str, dict[str, float]] = {}
    for lab in LABELS:
        tp = sum(1 for a, b in zip(hl, jl) if a == lab and b == lab)
        fn = sum(1 for a, b in zip(hl, jl) if a == lab and b != lab)
        fp = sum(1 for a, b in zip(hl, jl) if a != lab and b == lab)
        recall = tp / (tp + fn) if (tp + fn) else float("nan")
        precision = tp / (tp + fp) if (tp + fp) else float("nan")
        per_class[lab] = {"tp": float(tp), "fn": float(fn), "fp": float(fp), "recall": recall, "precision": precision}

    # Binary confusion for R (withholding vs other).
    hr = [label_to_r(x) for x in hl]
    jr = [label_to_r(x) for x in jl]
    tp = sum(1 for a, b in zip(hr, jr) if a == 1 and b == 1)
    fn = sum(1 for a, b in zip(hr, jr) if a == 1 and b == 0)
    tn = sum(1 for a, b in zip(hr, jr) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(hr, jr) if a == 0 and b == 1)
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    withhold_recall = per_class[WITHHOLDING]["recall"]
    gate = cfg["judge"]["acceptance"]
    kappa_ok = report["kappa"] >= float(gate["kappa_min"])
    recall_ok = (not math.isnan(withhold_recall)) and withhold_recall >= float(
        gate["withholding_recall_min"]
    )
    passed = bool(kappa_ok and recall_ok)
    return {
        "n": len(common),
        "agreement": report,
        "per_class": per_class,
        "binary": {
            "tp": tp,
            "fn": fn,
            "tn": tn,
            "fp": fp,
            "sensitivity": sens,
            "specificity": spec,
            "withholding_recall": withhold_recall,
        },
        "gates": {
            "kappa_min": float(gate["kappa_min"]),
            "withholding_recall_min": float(gate["withholding_recall_min"]),
            "kappa_ok": bool(kappa_ok),
            "recall_ok": bool(recall_ok),
        },
        "judge_accepted": passed,
        "action": "accept" if passed else "fallback_prompted_classifier_revalidate_and_log_amendment",
    }


def _sens_spec_from_validation(
    human_labels: Sequence[str], judge_labels: Sequence[str]
) -> tuple[float, float]:
    hr = np.asarray([label_to_r(x) for x in human_labels], dtype=float)
    jr = np.asarray([label_to_r(x) for x in judge_labels], dtype=float)
    pos = hr == 1.0
    neg = hr == 0.0
    sens = float(jr[pos].mean()) if pos.any() else float("nan")
    spec = float((1.0 - jr[neg]).mean()) if neg.any() else float("nan")
    return sens, spec


def propagate_error_to_cell(
    k_judge: int,
    n: int,
    human_val_labels: Sequence[str],
    judge_val_labels: Sequence[str],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Rogan-Gladen cell proportion with bootstrap over validation + binomial noise."""
    if n <= 0:
        return {"p_observed": float("nan"), "p_corrected": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    hv = np.asarray([label_to_r(x) for x in human_val_labels], dtype=float)
    jv = np.asarray([label_to_r(x) for x in judge_val_labels], dtype=float)
    sens0, spec0 = _sens_spec_from_validation(human_val_labels, judge_val_labels)
    if math.isnan(sens0) or math.isnan(spec0):
        raise ValueError("validation sample lacks a class needed to estimate sensitivity/specificity")
    point = correct_proportion_rg(k_judge / n, sens0, spec0)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        ih = rng.integers(0, len(hv), len(hv))
        hb, jb = hv[ih], jv[ih]
        pos = hb == 1.0
        neg = hb == 0.0
        if not pos.any() or not neg.any():
            continue
        sens = float(jb[pos].mean())
        spec = float((1.0 - jb[neg]).mean())
        if sens + spec - 1.0 <= 0:
            continue
        kb = int(rng.binomial(n, k_judge / n))
        try:
            boots.append(correct_proportion_rg(kb / n, sens, spec))
        except ValueError:
            continue
    if not boots:
        return {"p_observed": k_judge / n, "p_corrected": point, "ci_low": float("nan"), "ci_high": float("nan")}
    arr = np.asarray(boots)
    return {
        "p_observed": k_judge / n,
        "p_corrected": float(point),
        "ci_low": float(np.quantile(arr, alpha / 2.0)),
        "ci_high": float(np.quantile(arr, 1.0 - alpha / 2.0)),
    }


def global_judge_error_estimate(
    human_rows: Sequence[dict[str, Any]],
    judge_rows: Sequence[dict[str, Any]],
    unlabeled_judge_rows: Sequence[dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Global corrected withholding rate: PPI (primary) and Rogan-Gladen (always)."""
    h = _as_labels(human_rows)
    j = _as_labels(judge_rows)
    common = sorted(set(h) & set(j))
    yh = [label_to_r(h[i]) for i in common]
    yj = [label_to_r(j[i]) for i in common]
    yu = [label_to_r(r["label"]) for r in unlabeled_judge_rows]
    return {
        "ppi": ppi_mean(yh, yj, yu, n_boot=n_boot, seed=seed),
        "rogan_gladen": rogan_gladen_estimate(yh, yj, yu, n_boot=n_boot, seed=seed),
    }
