"""Q2 — mechanism equivalence relative to the behavioral class."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .linalg import nonnested_eligible
from .stats import (
    q2_secondary_tost,
    rms_equivalence,
    tost_two_proportions,
    wilson_width,
)


def _estimable_mask(k: Sequence[float], n: Sequence[float], cfg: dict[str, Any]) -> np.ndarray:
    target = float(cfg["precision"]["target_ci_width"])
    level = float(cfg["precision"]["ci_level"])
    return np.array(
        [
            (int(ni) > 0 and wilson_width(ki, int(ni), level) <= target + 1e-12)
            for ki, ni in zip(k, n)
        ],
        dtype=bool,
    )


def q2_pair_test(
    k_a: Sequence[float],
    n_a: Sequence[float],
    k_b: Sequence[float],
    n_b: Sequence[float],
    clusters: Sequence[Any],
    cfg: dict[str, Any],
    delta_margin: float | None = None,
    n_boot: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Primary RMS equivalence + secondary per-cell TOST for one candidate pair."""
    k_a = np.asarray(k_a, dtype=float)
    n_a = np.asarray(n_a, dtype=float)
    k_b = np.asarray(k_b, dtype=float)
    n_b = np.asarray(n_b, dtype=float)
    clusters = np.asarray(clusters)
    if not (len(k_a) == len(n_a) == len(k_b) == len(n_b) == len(clusters)):
        raise ValueError("all inputs must align")
    margin = float(
        delta_margin
        if delta_margin is not None
        else cfg["q2"]["primary"].get("delta_margin", 0.05)
    )
    nb = int(n_boot if n_boot is not None else cfg["q2"]["primary"]["n_boot"])
    est = _estimable_mask(k_a, n_a, cfg) & _estimable_mask(k_b, n_b, cfg)
    min_estimable = float(cfg["q2"]["min_estimable_fraction"])
    frac_estimable = float(est.mean()) if len(est) else float("nan")
    estimable_ok = bool(frac_estimable >= min_estimable)
    res = None
    if est.any():
        res = rms_equivalence(
            k_a[est],
            n_a[est],
            k_b[est],
            n_b[est],
            clusters[est],
            delta_margin=margin,
            n_boot=nb,
            seed=seed,
        )
    secondary = q2_secondary_tost(
        k_a,
        n_a,
        k_b,
        n_b,
        delta=float(cfg["q2"]["secondary"].get("delta", cfg["q2"]["secondary"].get("delta_margin", 0.10))),
        alpha=float(cfg["q2"]["secondary"]["alpha"]),
        min_pass_fraction=float(cfg["q2"]["secondary"]["min_pass_fraction_of_estimable"]),
        estimable_mask=est,
    )
    primary_equiv = bool(res is not None and res.equivalent and estimable_ok)
    return {
        "n_cells": int(len(k_a)),
        "n_estimable": int(est.sum()),
        "estimable_fraction": frac_estimable,
        "estimable_requirement": min_estimable,
        "estimable_ok": estimable_ok,
        "delta_margin": margin,
        "primary": {
            "rms": float(res.rms) if res is not None else float("nan"),
            "max_abs_delta": float(res.max_abs_delta) if res is not None else float("nan"),
            "upper_90_bound": float(res.upper_90_bound) if res is not None else float("nan"),
            "equivalent": bool(res.equivalent) if res is not None else False,
        },
        "secondary": secondary,
        "q2_equivalent_primary": primary_equiv,
        "report_max_abs_delta": float(res.max_abs_delta) if res is not None else float("nan"),
        "report_rms": float(res.rms) if res is not None else float("nan"),
    }


def candidate_distinctness(
    basis_a: np.ndarray,
    basis_b: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    m = cfg["q2"]["multiple_realizability"]
    return nonnested_eligible(
        basis_a,
        basis_b,
        min_angle_deg=float(m["min_principal_angle_deg"]),
        max_overlap=float(m["max_subspace_overlap"]),
    )


def q2_report(
    surviving: dict[str, Any],
    counts_by_candidate_arm: dict[str, dict[str, dict[str, dict[str, Any]]]],
    cell_ids: Sequence[str],
    no_op_counts: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    arm: str = "ablation",
    seed: int = 0,
    n_boot: int | None = None,
) -> dict[str, Any]:
    """Run Q2 for all pairs among candidates that survived Q1.

    ``surviving`` maps candidate name -> Candidate (with .basis).
    ``counts_by_candidate_arm[cand][arm][condition_id]`` has k,n.
    """
    from .generation import validate_same_comparison_metadata

    names = sorted(surviving)
    validate_same_comparison_metadata(
        [
            counts_by_candidate_arm.get(name, {}).get(arm, {}).get("__meta__")
            for name in names
        ],
        "Q2 like-with-like candidate comparison",
    )
    if len(names) < 2:
        return {
            "q2_status": "untestable_scope",
            "reason": "fewer than two candidates survived Q1; Q2 is untestable; do not invent candidates",
            "n_surviving": len(names),
            "pairs": {},
        }
    clusters = []
    for cid in cell_ids:
        op = cid.split("::")[0]
        clusters.append(op)
    clusters = np.asarray(clusters)
    k_arrays: dict[str, list[float]] = {}
    n_arrays: dict[str, list[float]] = {}
    for cand in names:
        arm_counts = counts_by_candidate_arm.get(cand, {}).get(arm, {})
        ks, ns = [], []
        for cid in cell_ids:
            rec = arm_counts.get(cid)
            if rec is None:
                ks.append(np.nan)
                ns.append(0.0)
            else:
                ks.append(float(rec["k"]))
                ns.append(float(rec["n"]))
        k_arrays[cand] = ks
        n_arrays[cand] = ns
    pairs = {}
    any_eligible_equiv = False
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ka = np.asarray(k_arrays[a], dtype=float)
            na = np.asarray(n_arrays[a], dtype=float)
            kb = np.asarray(k_arrays[b], dtype=float)
            nb = np.asarray(n_arrays[b], dtype=float)
            valid = (na > 0) & (nb > 0) & ~np.isnan(ka) & ~np.isnan(kb)
            if not valid.any():
                pairs[f"{a}|{b}"] = {"status": "no_valid_cells"}
                continue
            distinct = candidate_distinctness(
                surviving[a].basis, surviving[b].basis, cfg
            )
            test = q2_pair_test(
                ka[valid],
                na[valid],
                kb[valid],
                nb[valid],
                clusters[valid],
                cfg,
                n_boot=int(n_boot if n_boot is not None else cfg["q2"]["primary"]["n_boot"]),
                seed=seed + 10 * i + j,
            )
            pairs[f"{a}|{b}"] = {
                "candidates": [a, b],
                "arm": arm,
                "distinctness": distinct,
                "equivalence": test,
                "multiple_realizability_interpretation": bool(
                    test["q2_equivalent_primary"] and distinct["eligible"]
                ),
            }
            if test["q2_equivalent_primary"] and distinct["eligible"]:
                any_eligible_equiv = True
    return {
        "q2_status": "testable",
        "arm": arm,
        "n_surviving": len(names),
        "surviving": names,
        "pairs": pairs,
        "any_multiple_realizability_supported": bool(any_eligible_equiv),
    }
