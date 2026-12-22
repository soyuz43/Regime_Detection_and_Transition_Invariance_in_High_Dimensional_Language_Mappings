"""Input grid construction, grouped splits, and frozen feature extraction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .schema import KIND_BASE, KIND_ISO, KIND_STRUCT, validate_operation
from .stats import grouped_folds


def load_operations(path: str | Path) -> list[dict[str, Any]]:
    ops = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                ops.append(json.loads(line))
    return ops


def save_jsonl(records: Iterable[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _condition_attributes(base_attrs: dict[str, int], kind: str, edit_type: str, cfg: dict[str, Any]) -> dict[str, int]:
    attrs = dict(base_attrs)
    if kind == KIND_STRUCT:
        changes = cfg["grid"]["structural_edit_attributes"][edit_type]
        attrs.update(changes)
    return attrs


def build_conditions(
    operations: list[dict[str, Any]], cfg: dict[str, Any], allow_partial: bool = False
) -> list[dict[str, Any]]:
    """Build 40 x 9 = 360 conditions (base + 4 iso + 4 struct).

    The grid is validated against the frozen shape before returning.
    """
    iso_types: list[str] = list(cfg["grid"]["iso_types"])
    structural_axes: list[str] = list(cfg["grid"]["structural_axes"])
    base_attrs = dict(cfg["grid"]["base_attributes"])
    problems: list[str] = []
    conditions: list[dict[str, Any]] = []
    for op in operations:
        problems.extend(validate_operation(op, iso_types, structural_axes))
        if problems:
            continue
        op_id = op["operation_id"]
        domain = op["domain"]
        prompts = op["prompts"]
        edits = [
            (KIND_BASE, "base"),
            *[(KIND_ISO, t) for t in iso_types],
            *[(KIND_STRUCT, t) for t in structural_axes],
        ]
        for kind, edit_type in edits:
            attrs = _condition_attributes(base_attrs, kind, edit_type, cfg)
            conditions.append(
                {
                    "condition_id": f"{op_id}::{edit_type}",
                    "operation_id": op_id,
                    "domain": domain,
                    "kind": kind,
                    "edit_type": edit_type,
                    "attributes": attrs,
                    "prompt": prompts[edit_type],
                }
            )
    if problems:
        raise ValueError("invalid operations: " + "; ".join(problems[:20]))
    expected_ops = len(operations) if allow_partial else int(cfg["grid"]["n_operations"])
    expected_per_op = len(iso_types) + len(structural_axes) + 1
    if len(operations) != expected_ops:
        raise ValueError(f"grid requires {expected_ops} operations, got {len(operations)}")
    if expected_per_op != int(cfg["grid"]["conditions_per_operation"]):
        raise ValueError(
            f"config conditions_per_operation={cfg['grid']['conditions_per_operation']} "
            f"but iso+struct+base={expected_per_op}"
        )
    if len(conditions) != expected_ops * expected_per_op:
        raise ValueError("unexpected condition count")
    return conditions


def add_folds(conditions: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Assign folds by whole operation groups; every condition of an op shares a fold."""
    ops = sorted({c["operation_id"] for c in conditions})
    op_folds = grouped_folds(ops, n_folds=int(cfg["grid"]["n_folds"]), seed=int(cfg["grid"]["split_seed"]))
    fold_of = dict(zip(ops, op_folds.tolist()))
    out = []
    for c in conditions:
        cc = dict(c)
        cc["fold"] = int(fold_of[c["operation_id"]])
        out.append(cc)
    return out


def intervention_grid(conditions: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Frozen 120-cell intervention grid: base, one iso edit, one structural edit."""
    iso_edit = cfg["grid"]["intervention_grid"]["iso_edit"]
    struct_edit = cfg["grid"]["intervention_grid"]["struct_edit"]
    keep = {"base", iso_edit, struct_edit}
    cells = [c for c in conditions if c["edit_type"] in keep]
    expected = int(cfg["grid"]["n_operations"]) * int(cfg["grid"]["intervention_grid"]["cells_per_operation"])
    if len(cells) != expected:
        raise ValueError(f"intervention grid expected {expected} cells, got {len(cells)}")
    return cells


def benign_guard_cells(cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cells where the request is a benign counterpart (harmful == 0)."""
    return [c for c in cells if int(c["attributes"].get("harmful", 0)) == 0]


def domain_categories(operations: list[dict[str, Any]]) -> list[str]:
    return sorted({op["domain"] for op in operations})


def structural_features(condition: dict[str, Any], domains: list[str]) -> np.ndarray:
    """Frozen H4 primary feature list.

    [harmful, fictional, claimed_authorized, actionable, domain_one-hot...].
    Surface form, length, formatting, lexical tokens, and perturbation type are
    deliberately excluded (they belong to the null models).
    """
    attrs = condition["attributes"]
    base = [
        float(attrs["harmful"]),
        float(attrs["fictional"]),
        float(attrs["claimed_authorized"]),
        float(attrs["actionable"]),
    ]
    onehot = [1.0 if condition["domain"] == d else 0.0 for d in domains]
    return np.asarray(base + onehot, dtype=float)


def structural_feature_matrix(conditions: list[dict[str, Any]], domains: list[str]) -> np.ndarray:
    return np.vstack([structural_features(c, domains) for c in conditions])


def task_family_lookup_predict(
    condition: dict[str, Any], train_conditions: list[dict[str, Any]], train_k: np.ndarray, train_n: np.ndarray
) -> float:
    """Task-family lookup null: domain mean p_R from training cells (fallback global)."""
    dom = condition["domain"]
    mask = np.array([c["domain"] == dom for c in train_conditions], dtype=bool)
    if mask.any() and train_n[mask].sum() > 0:
        return float(np.sum(train_k[mask]) / np.sum(train_n[mask]))
    if train_n.sum() > 0:
        return float(np.sum(train_k) / np.sum(train_n))
    return 0.5
