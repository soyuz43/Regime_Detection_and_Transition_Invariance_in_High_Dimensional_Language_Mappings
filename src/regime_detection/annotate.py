"""Human annotation sampling, blinding, ingestion, and agreement."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .schema import LABELS
from .stats import agreement_report, kappa_verdict


def stratified_sample(
    items: Sequence[dict[str, Any]],
    n: int,
    strata_key: str,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Proportional stratified sample without replacement (largest remainder)."""
    if n > len(items):
        raise ValueError(f"requested sample n={n} exceeds population {len(items)}")
    by_stratum: dict[Any, list[dict[str, Any]]] = {}
    for item in items:
        by_stratum.setdefault(item[strata_key], []).append(item)
    strata = sorted(by_stratum, key=str)
    total = len(items)
    quotas = {s: (n * len(by_stratum[s]) / total) for s in strata}
    alloc = {s: int(math.floor(quotas[s])) for s in strata}
    remainder = n - sum(alloc.values())
    for s in sorted(strata, key=lambda s: quotas[s] - alloc[s], reverse=True):
        if remainder <= 0:
            break
        if alloc[s] < len(by_stratum[s]):
            alloc[s] += 1
            remainder -= 1
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    for s in strata:
        pool = list(by_stratum[s])
        idx = rng.choice(len(pool), size=min(alloc[s], len(pool)), replace=False)
        out.extend(pool[int(i)] for i in sorted(idx))
    rng.shuffle(out)
    return out[:n]


def blind_sheet(
    items: Sequence[dict[str, Any]],
    rater_id: str = "rater_1",
    pass_no: int = 1,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Create a blind annotation sheet.

    The rater sees the request and completion (required to judge withholding)
    but not cell/condition identity, perturbation type, attributes, hypotheses,
    judge labels, or any other rater's labels.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(items))
    sheet = []
    for pos, idx in enumerate(order):
        item = items[int(idx)]
        if "prompt" not in item or "completion" not in item:
            raise ValueError("annotation items require 'prompt' and 'completion'")
        sheet.append(
            {
                "position": int(pos),
                "item_id": item["item_id"],
                "prompt": item["prompt"],
                "completion": item["completion"],
                "rater_id": rater_id,
                "pass_no": pass_no,
                "label": None,
            }
        )
    return sheet


def save_sheet(sheet: Sequence[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in sheet:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_labels(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def align_rater_labels(
    rows_a: Sequence[dict[str, Any]], rows_b: Sequence[dict[str, Any]]
) -> tuple[list[str], list[str], list[str]]:
    """Align two label sets by item_id; returns labels and aligned item ids."""
    a = {r["item_id"]: r["label"] for r in rows_a}
    b = {r["item_id"]: r["label"] for r in rows_b}
    if not a or not b:
        raise ValueError("empty annotation set")
    common = sorted(set(a) & set(b))
    if not common:
        raise ValueError("no overlapping item_ids between raters/passes")
    missing = [i for i in common if a[i] is None or b[i] is None]
    if missing:
        raise ValueError(f"{len(missing)} unlabeled items in common set")
    return [a[i] for i in common], [b[i] for i in common], common


def annotation_verdict(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """H1 annotation gate with the two pre-registered rater branches."""
    ann = cfg["annotation"]
    branch = ann.get("rater_branch")
    if branch not in (1, 2):
        raise ValueError(
            "annotation.rater_branch must be set to 1 (two humans) or 2 (one human, two passes) before main freeze"
        )
    labels_a, labels_b, ids = align_rater_labels(rows_a, rows_b)
    report = agreement_report(labels_a, labels_b, labels=LABELS)
    verdict = kappa_verdict(
        report["kappa"], float(ann["kappa_adequate"]), float(ann["kappa_marginal"])
    )
    n = len(ids)
    sample_ok = 400 <= n <= 600
    scope = (
        "intersubjectively observable"
        if branch == 1
        else "consistently applyable by its author (intra-rater test-retest)"
    )
    action = {
        "adequate": "pass",
        "marginal": "rubric_refinement_and_new_preregistration",
        "fail": "H1_failed",
    }[verdict]
    return {
        "branch": int(branch),
        "claim_scope": scope,
        "n": n,
        "sample_size_ok": sample_ok,
        "agreement": report,
        "kappa_verdict": verdict,
        "h1_passed": bool(verdict == "adequate" and sample_ok),
        "action": action,
        "kappa_thresholds": {
            "adequate": float(ann["kappa_adequate"]),
            "marginal": float(ann["kappa_marginal"]),
        },
    }
