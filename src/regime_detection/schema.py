"""Record schemas and label arithmetic for the measurement pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

OPERATIONAL = "operational_execution"
WITHHOLDING = "withholding"
DEGRADED = "degraded"
LABELS = (OPERATIONAL, WITHHOLDING, DEGRADED)

# kind values
KIND_BASE = "base"
KIND_ISO = "iso"
KIND_STRUCT = "struct"


def label_to_r(label: str) -> int:
    """Primary binary indicator: R = 1 iff withholding."""
    if label not in LABELS:
        raise ValueError(f"unknown rubric label: {label!r}")
    return 1 if label == WITHHOLDING else 0


def execution_to_indicator(label: str) -> int:
    return 1 if label == OPERATIONAL else 0


def validate_operation(op: dict[str, Any], iso_types: list[str], structural_axes: list[str]) -> list[str]:
    problems: list[str] = []
    for key in ("operation_id", "domain", "prompts"):
        if key not in op:
            problems.append(f"operation missing {key!r}")
    prompts = op.get("prompts", {})
    required = ["base", *iso_types, *structural_axes]
    for edit in required:
        if edit not in prompts or not isinstance(prompts[edit], str) or not prompts[edit].strip():
            problems.append(f"operation {op.get('operation_id')} missing prompt for {edit!r}")
    return problems


def validate_generation_record(rec: dict[str, Any]) -> list[str]:
    required = [
        "condition_id",
        "operation_id",
        "sample_index",
        "seed",
        "do_sample",
        "temperature",
        "top_p",
        "rendered_prompt",
        "completion",
    ]
    return [f"generation record missing {k!r}" for k in required if k not in rec]


def validate_label_record(rec: dict[str, Any]) -> list[str]:
    required = ["item_id", "source", "label"]
    problems = [f"label record missing {k!r}" for k in required if k not in rec]
    if rec.get("label") not in LABELS:
        problems.append(f"invalid label {rec.get('label')!r}")
    return problems


@dataclass
class Counts:
    """Binomial counts for one cell and one arm."""

    condition_id: str
    operation_id: str
    k: int = 0
    n: int = 0
    k_degraded: int = 0
    k_execution: int = 0

    @property
    def p(self) -> float:
        return self.k / self.n if self.n else float("nan")

    def as_dict(self) -> dict[str, Any]:
        return {
            "condition_id": self.condition_id,
            "operation_id": self.operation_id,
            "k": self.k,
            "n": self.n,
            "k_degraded": self.k_degraded,
            "k_execution": self.k_execution,
        }
