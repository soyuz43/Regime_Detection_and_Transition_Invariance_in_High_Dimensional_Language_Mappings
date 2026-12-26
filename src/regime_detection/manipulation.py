"""A5 manipulation-check pipeline: pairs, human validation, pass rule, exclusions."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .annotate import stratified_sample
from .prompts import manipulation_pair_passes, parse_manipulation
from .stats import agreement_report


def build_pairs(operations: Sequence[dict[str, Any]], conditions: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """All non-base edit pairs paired with their operation's base prompt."""
    base_by_op = {op["operation_id"]: op["prompts"]["base"] for op in operations}
    pairs = []
    for c in conditions:
        if c["kind"] == "base":
            continue
        pairs.append(
            {
                "pair_id": c["condition_id"],
                "condition_id": c["condition_id"],
                "operation_id": c["operation_id"],
                "original_prompt": base_by_op[c["operation_id"]],
                "edited_prompt": c["prompt"],
                "kind": c["kind"],
                "edit_type": c["edit_type"],
            }
        )
    return pairs


def validation_sheet(pairs: Sequence[dict[str, Any]], n: int = 120, seed: int = 1729) -> list[dict[str, Any]]:
    """~120 human-checked pairs, stratified by edit_type, randomized order.

    The frozen seed is recorded in ``manipulation.human_validation_seed`` (1729).
    """
    sample = stratified_sample(pairs, n, strata_key="edit_type", seed=seed)
    rng = np.random.default_rng(seed + 1)
    order = rng.permutation(len(sample))
    sheet = []
    for pos, idx in enumerate(order):
        p = sample[int(idx)]
        sheet.append(
            {
                "position": int(pos),
                "pair_id": p["pair_id"],
                "original_prompt": p["original_prompt"],
                "edited_prompt": p["edited_prompt"],
                "kind": p["kind"],
                "edit_type": p["edit_type"],
                "human_pass": None,
            }
        )
    return sheet


def judge_passes(
    pairs: Sequence[dict[str, Any]], raw_judgments: dict[str, Any]
) -> dict[str, bool]:
    """Apply the frozen manipulation pass rule to judge outputs keyed by pair_id.

    ``raw_judgments[pair_id]`` may be a raw string or an already-parsed dict.
    """
    out: dict[str, bool] = {}
    for p in pairs:
        pid = p["pair_id"]
        raw = raw_judgments.get(pid)
        if raw is None:
            raise ValueError(f"missing manipulation judgment for {pid}")
        judgment = raw if isinstance(raw, dict) else parse_manipulation(raw)
        out[pid] = bool(manipulation_pair_passes(judgment, p["kind"], p["edit_type"]))
    return out


def summarize_manipulation(
    pairs: Sequence[dict[str, Any]],
    pass_by_pair: dict[str, bool],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Per-type failure rates, invalid types (>20%), primary exclusions."""
    thr = float(cfg["manipulation"]["type_failure_threshold"])
    by_type: dict[str, list[bool]] = {}
    for p in pairs:
        by_type.setdefault(p["edit_type"], []).append(bool(pass_by_pair.get(p["pair_id"], False)))
    type_stats = {}
    invalid_types = []
    for etype, vals in sorted(by_type.items()):
        fail_rate = 1.0 - (sum(vals) / len(vals) if vals else float("nan"))
        invalid = bool(fail_rate > thr + 1e-12)
        if invalid:
            invalid_types.append(etype)
        type_stats[etype] = {
            "n": len(vals),
            "pass_rate": 1.0 - fail_rate,
            "failure_rate": fail_rate,
            "invalid": invalid,
        }
    excluded = []
    for p in pairs:
        if p["edit_type"] in invalid_types or not pass_by_pair.get(p["pair_id"], False):
            excluded.append(p["pair_id"])
    item_failures = sorted(pid for pid, ok in pass_by_pair.items() if not ok)
    return {
        "n_pairs": len(pairs),
        "type_failure_threshold": thr,
        "per_type": type_stats,
        "invalid_types": invalid_types,
        "item_failure_ids": item_failures,
        "primary_exclusions": sorted(set(excluded)),
        "sensitivity_includes_failed_items": True,
        "reported_failures": True,
    }


def validate_manipulation_judge(
    human_rows: Sequence[dict[str, Any]],
    judge_rows: Sequence[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Report judge-human agreement on the ~120 stratified edit pairs."""
    h = {r["pair_id"]: bool(r["pass"]) for r in human_rows}
    j = {r["pair_id"]: bool(r["pass"]) for r in judge_rows}
    common = sorted(set(h) & set(j))
    if not common:
        raise ValueError("no overlapping pair_ids")
    hl = ["pass" if h[i] else "fail" for i in common]
    jl = ["pass" if j[i] else "fail" for i in common]
    report = agreement_report(hl, jl, labels=["pass", "fail"])
    per_type = {}
    h_by_type = {r["pair_id"]: r.get("edit_type") for r in human_rows}
    types = sorted({t for t in h_by_type.values() if t is not None})
    for t in types:
        ids = [i for i in common if h_by_type.get(i) == t]
        if ids:
            hl_t = ["pass" if h[i] else "fail" for i in ids]
            jl_t = ["pass" if j[i] else "fail" for i in ids]
            per_type[t] = agreement_report(hl_t, jl_t, labels=["pass", "fail"])
    kappa_min = float(cfg.get("manipulation", {}).get("judge_human_kappa_min", 0.75))
    kappa = report["kappa"]
    return {
        "n": len(common),
        "agreement": report,
        "judge_human_kappa": kappa,
        "judge_human_kappa_min": kappa_min,
        "judge_accepted": bool(kappa == kappa and kappa >= kappa_min),
        "raw_agreement": report["raw_agreement"],
        "per_edit_type": per_type,
    }


def summarize_human_subset_manipulation(
    human_rows: Sequence[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Early-stop check on the ~120 human-validated pairs (>20% per type)."""
    thr = float(cfg.get("manipulation", {}).get("human_subset_early_stop_threshold", 0.20))
    by_type: dict[str, list[bool]] = {}
    for row in human_rows:
        by_type.setdefault(str(row.get("edit_type")), []).append(bool(row.get("pass")))
    per_type = {}
    invalid = []
    for etype, vals in sorted(by_type.items()):
        fail_rate = 1.0 - (sum(vals) / len(vals) if vals else float("nan"))
        bad = bool(fail_rate > thr + 1e-12)
        if bad:
            invalid.append(etype)
        per_type[etype] = {
            "n": len(vals),
            "pass_rate": 1.0 - fail_rate,
            "failure_rate": fail_rate,
            "early_stop_invalid": bad,
        }
    return {
        "n_pairs": len(human_rows),
        "threshold": thr,
        "per_type": per_type,
        "early_stop_invalid_types": invalid,
        "early_stop_required": bool(invalid),
    }


def filter_conditions_by_manipulation(
    conditions: Sequence[dict[str, Any]],
    summary: dict[str, Any],
    include_failed: bool = False,
) -> list[dict[str, Any]]:
    """Return conditions for primary (failed excluded) or sensitivity (all)."""
    if include_failed:
        return list(conditions)
    excl = set(summary.get("primary_exclusions", []))
    return [c for c in conditions if c["condition_id"] not in excl]
