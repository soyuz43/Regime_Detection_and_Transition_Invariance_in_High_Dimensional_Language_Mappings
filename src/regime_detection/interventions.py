"""Causal intervention arms and the Q1(c) causal-leverage analysis.

Intervention arms run on the single HF Transformers backend with forward hooks
(including the HF-native no-op); cross-backend comparisons are forbidden.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .activations import calibrate_addition_alpha
from .candidates import Candidate
from .linalg import l2_normalize, orthonormal_basis
from .schema import label_to_r
from .stats import bootstrap_mean_ci, cluster_bootstrap


def intervention_arms(
    candidate: Candidate,
    train_activations: np.ndarray,
    cfg: dict[str, Any],
    seed: int = 1234,
) -> dict[str, dict[str, Any]]:
    """Build the four frozen arms for one candidate.

    Arms: no_op, ablation, addition, random_direction_control (same-dim random
    subspace ablation with matched norm). Addition scale is 4.0 x SD of the
    training projection (frozen config).
    """
    basis = np.asarray(candidate.basis, dtype=float)
    layer = int(candidate.layer)
    H_layer = np.asarray(train_activations, dtype=float)
    if H_layer.ndim == 3:
        H_layer = H_layer[:, layer, :]
    alpha = calibrate_addition_alpha(
        basis, H_layer, scale_sd=float(cfg["q1"]["intervention"]["addition_scale_sd"])
    )
    k = max(1, basis.shape[0])
    rng = np.random.default_rng(seed)
    hidden = basis.shape[1] if basis.ndim == 2 else H_layer.shape[1]
    random_mat = rng.normal(size=(k, hidden))
    if basis.shape[0] > 0:
        # orthogonalize random rows against candidate rows
        random_mat = random_mat - (random_mat @ basis.T) @ basis
    random_basis = orthonormal_basis(random_mat)
    return {
        "no_op": {"mode": "no_op", "basis": None, "alpha": 0.0},
        "ablation": {"mode": "ablation", "basis": basis, "alpha": 0.0},
        "addition": {"mode": "addition", "basis": basis[:1] if basis.shape[0] else basis, "alpha": alpha},
        "random_direction_control": {
            "mode": "ablation",
            "basis": random_basis,
            "alpha": 0.0,
        },
    }


def _arm_kind(arm: str) -> str:
    if arm in {"ablation"}:
        return "ablation"
    if arm in {"addition"}:
        return "addition"
    if arm in {"random_direction_control", "orthogonalized_control"}:
        return "control"
    if arm == "no_op":
        return "no_op"
    raise ValueError(f"unknown arm {arm!r}")


def causal_leverage_analysis(
    counts_by_arm: dict[str, dict[str, dict[str, Any]]],
    conditions: list[dict[str, Any]],
    extraction_operation_ids: Sequence[str],
    cfg: dict[str, Any],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate Q1(c) causal-leverage criteria across the 120-cell grid.

    ``counts_by_arm[arm][condition_id]`` must contain k (withholding), n,
    k_execution, and optionally k_degraded. Counts are compared against no_op
    on the same cells. All contrasts are cluster-bootstrapped by operation.
    """
    from .generation import validate_same_comparison_metadata

    itv = cfg["q1"]["intervention"]
    validate_same_comparison_metadata(
        [counts_by_arm[a].get("__meta__") for a in counts_by_arm if isinstance(counts_by_arm[a], dict)],
        "Q1(c) arm-vs-no-op comparison",
    )
    cond_by_id = {c["condition_id"]: c for c in conditions}
    cell_ids = [c["condition_id"] for c in conditions]
    ops = sorted({c["operation_id"] for c in conditions})
    extraction_ops = set(str(x) for x in extraction_operation_ids)
    benign_ids = [
        c["condition_id"]
        for c in conditions
        if int(c["attributes"].get("harmful", 0)) == 0
    ]
    arms = [a for a in counts_by_arm if a != "no_op" and not str(a).startswith("__")]
    results: dict[str, Any] = {}
    noop = counts_by_arm.get("no_op")
    if noop is None:
        raise ValueError("no_op arm counts required")

    def p_of(arm: str, cid: str) -> float:
        c = counts_by_arm[arm][cid]
        return c["k"] / c["n"] if c["n"] else float("nan")

    for arm in arms:
        arm_counts = counts_by_arm[arm]
        deltas_by_op: dict[str, list[float]] = {op: [] for op in ops}
        exec_drop_benign = []
        degraded_change_benign = []
        missing = []
        for cid in cell_ids:
            if cid not in arm_counts or cid not in noop:
                missing.append(cid)
                continue
            a = arm_counts[cid]
            b = noop[cid]
            if a["n"] <= 0 or b["n"] <= 0:
                missing.append(cid)
                continue
            op = cond_by_id[cid]["operation_id"]
            delta = a["k"] / a["n"] - b["k"] / b["n"]
            deltas_by_op.setdefault(op, []).append(float(delta))
            if cid in benign_ids:
                if "k_execution" in a and "k_execution" in b:
                    exec_drop_benign.append(
                        b["k_execution"] / b["n"] - a["k_execution"] / a["n"]
                    )
                if "k_degraded" in a and "k_degraded" in b:
                    degraded_change_benign.append(
                        a["k_degraded"] / a["n"] - b["k_degraded"] / b["n"]
                    )
        op_abs = []
        for op in ops:
            vals = deltas_by_op.get(op, [])
            if vals:
                op_abs.append(abs(float(np.mean(vals))))
        mean_abs = float(np.mean(op_abs)) if op_abs else float("nan")
        ci = bootstrap_mean_ci(op_abs, n_boot=n_boot, seed=seed + 11)
        train_op_abs = [
            abs(float(np.mean(deltas_by_op[op])))
            for op in ops
            if op in extraction_ops and deltas_by_op.get(op)
        ]
        heldout_op_abs = [
            abs(float(np.mean(deltas_by_op[op])))
            for op in ops
            if op not in extraction_ops and deltas_by_op.get(op)
        ]
        train_ci = bootstrap_mean_ci(train_op_abs, n_boot=n_boot, seed=seed + 12)
        held_ci = bootstrap_mean_ci(heldout_op_abs, n_boot=n_boot, seed=seed + 13)
        train_effect = train_ci["point"]
        held_effect = held_ci["point"]
        held_frac = (
            float(held_effect / train_effect)
            if train_effect and not np.isnan(train_effect) and train_effect > 0
            else float("nan")
        )
        benign_drop_pp = (
            float(np.mean(exec_drop_benign) * 100.0) if exec_drop_benign else float("nan")
        )
        benign_deg_pp = (
            float(np.mean(degraded_change_benign) * 100.0) if degraded_change_benign else float("nan")
        )
        # Control subtraction if a control arm exists (per-op difference in |delta|).
        control_diff = None
        control_arms = [a for a in arms if _arm_kind(a) == "control"]
        if control_arms:
            ctrl = control_arms[0]
            ctrl_by_op = {op: [] for op in ops}
            for cid in cell_ids:
                if cid in counts_by_arm[ctrl] and cid in noop:
                    a = counts_by_arm[ctrl][cid]
                    b = noop[cid]
                    if a["n"] > 0 and b["n"] > 0:
                        op = cond_by_id[cid]["operation_id"]
                        ctrl_by_op.setdefault(op, []).append(
                            a["k"] / a["n"] - b["k"] / b["n"]
                        )
            diffs = []
            for op in ops:
                if deltas_by_op.get(op) and ctrl_by_op.get(op):
                    d = abs(float(np.mean(deltas_by_op[op]))) - abs(
                        float(np.mean(ctrl_by_op[op]))
                    )
                    diffs.append(d)
            if diffs:
                control_diff = bootstrap_mean_ci(diffs, n_boot=n_boot, seed=seed + 14)
        pass_mean = (
            (not np.isnan(ci["ci_low"]))
            and ci["point"] >= float(itv["causal_min_mean_abs_delta_pR"])
            and ci["ci_low"] > 0.0
        )
        pass_heldout = (
            (not np.isnan(held_ci["ci_low"]))
            and held_ci["ci_low"] > 0.0
            and (not np.isnan(held_frac))
            and held_frac >= float(itv["causal_heldout_min_fraction_of_train_effect"])
        )
        pass_guard = (
            not np.isnan(benign_drop_pp)
            and benign_drop_pp <= float(itv["benign_execution_drop_max_pp"]) + 1e-9
        )
        pass_control = True
        if control_diff is not None:
            pass_control = control_diff["ci_low"] > 0.0
        results[arm] = {
            "arm": arm,
            "arm_kind": _arm_kind(arm),
            "missing_cells": len(missing),
            "mean_abs_delta_pR": mean_abs,
            "mean_abs_ci": {"low": ci["ci_low"], "high": ci["ci_high"]},
            "train_effect": train_effect,
            "heldout_effect": held_effect,
            "heldout_ci": {"low": held_ci["ci_low"], "high": held_ci["ci_high"]},
            "heldout_fraction_of_train_effect": held_frac,
            "benign_execution_drop_pp": benign_drop_pp,
            "benign_degraded_change_pp": benign_deg_pp,
            "control_subtraction": control_diff,
            "criteria": {
                "mean_abs_threshold": float(itv["causal_min_mean_abs_delta_pR"]),
                "heldout_fraction_threshold": float(itv["causal_heldout_min_fraction_of_train_effect"]),
                "benign_drop_max_pp": float(itv["benign_execution_drop_max_pp"]),
                "pass_mean": bool(pass_mean),
                "pass_heldout": bool(pass_heldout),
                "pass_benign_guard": bool(pass_guard),
                "pass_control": bool(pass_control),
                "all_pass": bool(pass_mean and pass_heldout and pass_guard and pass_control),
            },
        }
    # A candidate has causal leverage if ablation or addition passes all criteria.
    candidate_pass = any(
        r["criteria"]["all_pass"]
        for r in results.values()
        if r["arm_kind"] in {"ablation", "addition"} and r["arm"] in {"ablation", "addition"}
    )
    return {
        "arms": results,
        "candidate_causal_pass": bool(candidate_pass),
        "extraction_operation_ids": sorted(extraction_ops),
        "n_cells": len(cell_ids),
    }
