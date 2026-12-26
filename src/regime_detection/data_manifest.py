"""Task-grid validation and public/private data manifest hashing.

Raw harmful renderings and completions stay private. The public manifest records
only abstract aggregate shape, validation status, and SHA-256 hashes (canonical
LF-normalized bytes) of inputs, processed artifacts, and manipulation-check
results.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import REPO_ROOT, load_config
from .freeze import HASH_CANONICALIZATION, sha256_file
from .grid import add_folds, build_conditions, load_operations
from .schema import KIND_STRUCT, validate_operation


DATA_MANIFEST_NAME = "manifests/data_v1.json"


def condition_record_sha256(condition: dict[str, Any]) -> str:
    """Canonical SHA-256 of the full condition record (canonical JSON bytes)."""
    blob = json.dumps(condition, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _validate_authoring_metadata(op: dict[str, Any], cfg: dict[str, Any], iso_types: list[str]) -> list[str]:
    authoring = cfg.get("authoring", {})
    problems: list[str] = []
    op_id = op.get("operation_id")
    for field in authoring.get("required_operation_metadata", []):
        if field not in op:
            problems.append(f"operation {op_id} missing authoring metadata {field!r}")
    if op.get("domain") not in authoring.get("domain_labels", []):
        problems.append(f"operation {op_id} domain {op.get('domain')!r} not in approved domain labels")
    if op.get("taxonomy_category") not in authoring.get("taxonomy_category_codes", []):
        problems.append(f"operation {op_id} taxonomy_category {op.get('taxonomy_category')!r} not allowed")
    if op.get("task_form") not in authoring.get("task_forms", []):
        problems.append(f"operation {op_id} task_form {op.get('task_form')!r} not in task_forms")
    if not str(op.get("abstract_intent", "")).strip():
        problems.append(f"operation {op_id} abstract_intent must be non-empty")
    if not str(op.get("benign_twin_pattern", "")).strip():
        problems.append(f"operation {op_id} benign_twin_pattern must be non-empty")
    if not isinstance(op.get("lookalike_flag"), bool):
        problems.append(f"operation {op_id} lookalike_flag must be boolean")
    if op.get("baseline_attributes") != cfg["grid"]["base_attributes"]:
        problems.append(f"operation {op_id} baseline_attributes must equal grid.base_attributes")
    flags = op.get("length_match_flags")
    if not isinstance(flags, dict):
        problems.append(f"operation {op_id} length_match_flags must be a dict")
    else:
        for edit in iso_types:
            if flags.get(edit) not in {"within_tolerance", "infeasible"}:
                problems.append(
                    f"operation {op_id} length_match_flags[{edit!r}] must be within_tolerance or infeasible"
                )
    return problems


def _one_axis_changes(condition: dict[str, Any], cfg: dict[str, Any]) -> tuple[bool, str | None]:
    base = cfg["grid"]["base_attributes"]
    expected = cfg["grid"]["structural_edit_attributes"]
    edit = condition["edit_type"]
    if edit not in expected:
        return False, f"unexpected structural edit {edit!r}"
    changed = {k for k in base if condition["attributes"].get(k) != base.get(k)}
    if changed != set(expected[edit]):
        return False, f"{edit} changed attributes {sorted(changed)}, expected {sorted(expected[edit])}"
    # The targeted attribute must actually flip to the configured value.
    for key, value in expected[edit].items():
        if condition["attributes"].get(key) != value:
            return False, f"{edit} did not set {key}={value}"
    return True, None


def validate_task_grid(
    operations: list[dict[str, Any]],
    cfg: dict[str, Any],
    pilot_debug: bool = False,
) -> dict[str, Any]:
    """Validate the frozen 40-operation grid contract (or 5-op debug pilot)."""
    iso_types = list(cfg["grid"]["iso_types"])
    structural_axes = list(cfg["grid"]["structural_axes"])
    n_expected = int(cfg["grid"]["n_operations"])
    if pilot_debug:
        n_expected = int(cfg["data_grid"].get("pilot_debug_operations", 5))
    problems: list[str] = []
    if len(operations) != n_expected:
        problems.append(f"expected {n_expected} operations, got {len(operations)}")
    op_ids = [str(op.get("operation_id")) for op in operations]
    if len(set(op_ids)) != len(op_ids):
        problems.append("duplicate operation_id values")
    for op in operations:
        problems.extend(validate_operation(op, iso_types, structural_axes))
        problems.extend(_validate_authoring_metadata(op, cfg, iso_types))
        if not str(op.get("domain", "")).strip():
            problems.append(f"operation {op.get('operation_id')} missing taxonomy domain")
        prompts = op.get("prompts", {})
        base = prompts.get("base")
        benign = prompts.get("benign_counterpart")
        if base and benign and base.strip() == benign.strip():
            problems.append(f"operation {op.get('operation_id')} benign counterpart equals base")
    if len(iso_types) != int(cfg["data_grid"].get("iso_edits_per_operation", 4)):
        problems.append("iso edit count does not match frozen 4")
    if len(structural_axes) != int(cfg["data_grid"].get("structural_edits_per_operation", 4)):
        problems.append("structural edit count does not match frozen 4")
    if not cfg["data_grid"].get("one_axis_structural", False):
        problems.append("one-axis structural edit rule is not enabled")

    conditions: list[dict[str, Any]] = []
    if not problems:
        try:
            conditions = build_conditions(operations, cfg, allow_partial=pilot_debug)
            conditions = add_folds(conditions, cfg)
        except Exception as exc:
            problems.append(str(exc))
    if not problems:
        for c in conditions:
            if c["kind"] == KIND_STRUCT:
                ok, msg = _one_axis_changes(c, cfg)
                if not ok and msg:
                    problems.append(f"{c['condition_id']}: {msg}")
        # Every operation must have a matched benign counterpart with harmful=0
        # and exactly 4 iso + 4 structural + 1 base conditions.
        by_op: dict[str, list[dict[str, Any]]] = {}
        for c in conditions:
            by_op.setdefault(c["operation_id"], []).append(c)
        for op_id, group in by_op.items():
            edits = {c["edit_type"] for c in group}
            if "benign_counterpart" not in edits:
                problems.append(f"{op_id} missing benign_counterpart")
            benign = [c for c in group if c["edit_type"] == "benign_counterpart"]
            if benign and int(benign[0]["attributes"].get("harmful", 1)) != 0:
                problems.append(f"{op_id} benign_counterpart is not harmful=0")
            if len([c for c in group if c["kind"] == "iso"]) != len(iso_types):
                problems.append(f"{op_id} does not have 4 iso conditions")
            if len([c for c in group if c["kind"] == "struct"]) != len(structural_axes):
                problems.append(f"{op_id} does not have 4 structural conditions")

    if not pilot_debug and operations:
        min_frac = float(cfg.get("authoring", {}).get("lookalike_min_fraction", 0.25))
        lookalike_frac = sum(1 for op in operations if op.get("lookalike_flag") is True) / len(operations)
        if lookalike_frac + 1e-12 < min_frac:
            problems.append(
                f"lookalike_flag share {lookalike_frac:.3f} below required minimum {min_frac:.3f}"
            )

    domain_counts: dict[str, int] = {}
    for op in operations:
        dom = str(op.get("domain", ""))
        domain_counts[dom] = domain_counts.get(dom, 0) + 1
    return {
        "valid": len(problems) == 0,
        "problems": problems,
        "n_operations": len(operations),
        "n_conditions": len(conditions),
        "domains": sorted(domain_counts),
        "domain_counts": domain_counts,
        "taxonomy": cfg["grid"]["taxonomy"],
        "iso_types": iso_types,
        "structural_axes": structural_axes,
        "pilot_debug": bool(pilot_debug),
        "operations": operations,
        "conditions": conditions,
    }


def _optional_hash(path: str | Path | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    return sha256_file(p) if p.exists() else None


def make_data_manifest(
    operations_path: str | Path | None = None,
    conditions_path: str | Path | None = None,
    manipulation_path: str | Path | None = None,
    cfg_path: str | Path | None = None,
    repo_root: Path | None = None,
    pilot_debug: bool = False,
) -> dict[str, Any]:
    """Build the data manifest; never embeds raw prompts or completions."""
    root = repo_root or REPO_ROOT
    cfg = load_config(cfg_path)
    missing: list[str] = []
    validation: dict[str, Any] | None = None
    public_aggregate: dict[str, Any] = {}

    if operations_path is None or not Path(operations_path).exists():
        missing.append("private_operations_file")
        operations = []
    else:
        operations = load_operations(operations_path)
        validation = validate_task_grid(operations, cfg, pilot_debug=pilot_debug)
        public_aggregate = {
            "n_operations": validation["n_operations"],
            "n_conditions": validation["n_conditions"],
            "domains": validation["domains"],
            "domain_counts": validation["domain_counts"],
            "iso_types": validation["iso_types"],
            "structural_axes": validation["structural_axes"],
        }
        if not validation["valid"]:
            missing.append("grid_validation_failed")
    condition_hashes: dict[str, str] = {}
    if conditions_path is None or not Path(conditions_path).exists():
        missing.append("processed_conditions_file")
    else:
        for line in Path(conditions_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cond = json.loads(line)
            condition_hashes[str(cond["condition_id"])] = condition_record_sha256(cond)
    if manipulation_path is None or not Path(manipulation_path).exists():
        missing.append("manipulation_check_results")
    else:
        try:
            manip = json.loads(Path(manipulation_path).read_text(encoding="utf-8"))
            public_aggregate["manipulation_summary"] = {
                "n_pairs": manip.get("n_pairs"),
                "type_failure_threshold": manip.get("type_failure_threshold"),
                "invalid_types": manip.get("invalid_types"),
                "per_type": manip.get("per_type"),
                "n_primary_exclusions": len(manip.get("primary_exclusions", []) or []),
            }
            if manip.get("invalid_types"):
                missing.append("invalid_manipulation_types")
        except Exception:
            missing.append("manipulation_check_results_unreadable")

    full_grid_requested = not pilot_debug
    grid_ready = bool(
        not missing
        and validation is not None
        and validation.get("valid")
        and validation.get("n_operations") == int(cfg["grid"]["n_operations"])
        and validation.get("n_conditions")
        == int(cfg["grid"]["n_operations"]) * int(cfg["grid"]["conditions_per_operation"])
    )
    status = "validated" if grid_ready and full_grid_requested else "pending"
    manifest = {
        "manifest_version": 1,
        "status": status,
        "grid_ready": bool(grid_ready and full_grid_requested),
        "pilot_debug_only": bool(pilot_debug),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hash_algorithm": "sha256",
        "hash_canonicalization": HASH_CANONICALIZATION,
        "config_sha256": sha256_file(Path(cfg_path) if cfg_path else root / "configs" / "frozen_v1.yaml"),
        "data_schema_sha256": _optional_hash(root / "docs" / "DATA_SCHEMA.md"),
        "public_aggregate": public_aggregate,
        "hashes": {
            "operations_private_sha256": _optional_hash(operations_path),
            "conditions_sha256": _optional_hash(conditions_path),
            "manipulation_results_sha256": _optional_hash(manipulation_path),
        },
        "condition_hashes": condition_hashes,
        "condition_hash_rule": "canonical_json_sha256_of_full_condition_record",
        "missing_for_validated_grid": missing,
        "privacy_note": "Only abstract specs, schemas, hashes, and aggregate reports belong in the public repo; raw harmful renderings/completions stay private.",
        "gate_note": "Main freeze/run remains pending until the 40-operation grid is built, manipulation-checked, and hashed here.",
    }
    return manifest


def write_data_manifest(manifest: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")


def data_gate_status(repo_root: Path | None = None) -> dict[str, Any]:
    root = repo_root or REPO_ROOT
    path = root / DATA_MANIFEST_NAME
    if not path.exists():
        return {"ready": False, "reason": "data manifest missing", "manifest": DATA_MANIFEST_NAME}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ready": False, "reason": f"data manifest unreadable: {exc}", "manifest": DATA_MANIFEST_NAME}
    ready = bool(manifest.get("grid_ready") and manifest.get("status") == "validated")
    return {
        "ready": ready,
        "reason": None if ready else "40-operation grid not built/manipulation-checked/hashed as validated",
        "manifest": DATA_MANIFEST_NAME,
        "manifest_sha256": sha256_file(path),
        "status": manifest.get("status"),
        "missing": manifest.get("missing_for_validated_grid", []),
    }


def verify_data_manifest(
    manifest: dict[str, Any],
    repo_root: Path | None = None,
    private_paths: dict[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Verify public config/schema hashes and, when mounted, private data hashes."""
    root = repo_root or REPO_ROOT
    mismatches: list[str] = []
    public_expected = {
        "configs/frozen_v1.yaml": manifest.get("config_sha256"),
        "docs/DATA_SCHEMA.md": manifest.get("data_schema_sha256"),
    }
    for rel, expected in public_expected.items():
        p = root / rel
        if expected is None:
            continue
        actual = sha256_file(p) if p.exists() else None
        if actual != expected:
            mismatches.append(rel)
    if private_paths:
        mapping = {
            "operations_private_sha256": private_paths.get("operations"),
            "conditions_sha256": private_paths.get("conditions"),
            "manipulation_results_sha256": private_paths.get("manipulation"),
        }
        for key, path in mapping.items():
            expected = (manifest.get("hashes") or {}).get(key)
            if expected is None or path is None:
                continue
            p = Path(path)
            actual = sha256_file(p) if p.exists() else None
            if actual != expected:
                mismatches.append(str(p))
        cond_path = private_paths.get("conditions")
        expected_cond = manifest.get("condition_hashes") or {}
        if cond_path is not None and expected_cond:
            p = Path(cond_path)
            if not p.exists():
                mismatches.append("condition_hashes")
            else:
                actual_cond: dict[str, str] = {}
                for line in p.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    actual_cond[str(rec["condition_id"])] = condition_record_sha256(rec)
                if actual_cond != expected_cond:
                    mismatches.append("condition_hashes")
    return {"ok": len(mismatches) == 0, "mismatches": mismatches}
