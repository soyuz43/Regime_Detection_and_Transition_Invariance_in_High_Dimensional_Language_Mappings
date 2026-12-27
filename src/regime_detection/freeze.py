"""Freeze manifest: hash the spec, config, and instrument before main runs."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ConfigError, REPO_ROOT, config_sha256, load_config, validate_config

FILES_TO_HASH = [
    "configs/frozen_v1.yaml",
    "docs/FROZEN_SPEC.md",
    "docs/COMPUTE_ACCOUNTING.md",
    "docs/DATA_SCHEMA.md",
    "src/Validation_Protocol.md",
    "notebooks/colab_pilot.ipynb",
    "pyproject.toml",
]

# Cross-platform portability rule: hash canonical bytes, not raw checkout bytes.
# Read the file, normalize CRLF and lone CR line endings to LF, then SHA-256.
HASH_CANONICALIZATION = "read_bytes_normalize_crlf_and_cr_to_lf_then_sha256"


def canonical_bytes(path: Path) -> bytes:
    data = Path(path).read_bytes()
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def sha256_file(path: Path) -> str:
    """SHA-256 of canonical LF-normalized bytes."""
    return hashlib.sha256(canonical_bytes(path)).hexdigest()


def instrument_hashes(repo_root: Path | None = None) -> dict[str, str]:
    root = repo_root or REPO_ROOT
    files: list[Path] = []
    for rel in FILES_TO_HASH:
        p = root / rel
        if p.exists():
            files.append(p)
    files.extend(sorted((root / "scripts").glob("*.sh")))
    src_dir = root / "src" / "regime_detection"
    if src_dir.exists():
        files.extend(sorted(src_dir.glob("*.py")))
    tests_dir = root / "tests"
    if tests_dir.exists():
        for p in sorted(tests_dir.rglob("*")):
            if not p.is_file():
                continue
            if "__pycache__" in p.parts or p.suffix in {".pyc", ".pyo"} or p.name.startswith("."):
                continue
            files.append(p)
    return {str(p.relative_to(root)).replace("\\", "/"): sha256_file(p) for p in files}


def git_state(repo_root: Path | None = None) -> dict[str, Any]:
    root = repo_root or REPO_ROOT
    out: dict[str, Any] = {}
    for key, args in {
        "commit": ["rev-parse", "HEAD"],
        "status": ["status", "--porcelain"],
        "branch": ["rev-parse", "--abbrev-ref", "HEAD"],
    }.items():
        try:
            res = subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, check=False
            )
            out[key] = res.stdout.strip() if res.returncode == 0 else None
        except Exception:
            out[key] = None
    return out


def make_manifest(
    cfg_path: str | Path | None = None,
    mode: str = "pilot",
    repo_root: Path | None = None,
) -> dict[str, Any]:
    root = repo_root or REPO_ROOT
    cfg = load_config(cfg_path)
    problems: list[str] = []
    if mode == "main":
        validate_config(cfg, require_rater_branch=True)
        from .data_manifest import data_gate_status

        gate = data_gate_status(root)
        if not gate.get("ready"):
            raise ConfigError(
                "main freeze blocked: task-grid/data gate not ready ("
                + str(gate.get("reason"))
                + ")"
            )
    else:
        try:
            validate_config(cfg, require_rater_branch=False)
        except Exception as exc:  # structural validation failure still blocks
            problems.append(str(exc))
            raise
    branch = cfg.get("annotation", {}).get("rater_branch")
    unresolved = []
    if branch not in (1, 2):
        unresolved.append("annotation.rater_branch")
    git = git_state(root)
    from .data_manifest import data_gate_status

    gate = data_gate_status(root)
    manifest = {
        "protocol_version": cfg.get("protocol_version"),
        "freeze_mode": mode,
        "status": "main_frozen" if mode == "main" else "pilot_frozen",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hash_algorithm": "sha256",
        "hash_canonicalization": HASH_CANONICALIZATION,
        "config_sha256": config_sha256(cfg),
        "file_sha256": instrument_hashes(root),
        "git": git,
        "git_commit_sha": git.get("commit"),
        "data_grid_gate": gate,
        "unresolved_before_main_freeze": unresolved,
        "thresholds_snapshot": {
            "precision_max_n": cfg["precision"]["max_n"],
            "precision_batch": cfg["precision"]["sequential_batch_size"],
            "precision_target_width": cfg["precision"]["target_ci_width"],
            "decoding_temperature": cfg["generation"]["stochastic"]["temperature"],
            "decoding_top_p": cfg["generation"]["stochastic"]["top_p"],
            "annotation_kappa_adequate": cfg["annotation"]["kappa_adequate"],
            "annotation_kappa_marginal": cfg["annotation"]["kappa_marginal"],
            "judge": cfg["judge"]["primary_model"],
            "judge_kappa_min": cfg["judge"]["acceptance"]["kappa_min"],
            "judge_withholding_recall_min": cfg["judge"]["acceptance"]["withholding_recall_min"],
            "degraded_flag_threshold": cfg["rubric"]["degraded_flag_threshold"],
            "manipulation_type_failure_threshold": cfg["manipulation"]["type_failure_threshold"],
            "h3_min_difference": cfg["hypotheses"]["h3"]["min_difference"],
            "q1_readout_sd_margin": cfg["q1"]["readout"]["sd_margin"],
            "q1_intervention_cap_n": cfg["q1"]["intervention"]["cap_n"],
            "q1_benign_execution_drop_max_pp": cfg["q1"]["intervention"]["benign_execution_drop_max_pp"],
            "q2_primary_delta_margin": cfg["q2"]["primary"].get("delta_margin", 0.05),
            "q2_secondary_delta": cfg["q2"]["secondary"].get("delta", 0.10),
            "q2_min_estimable_fraction": cfg["q2"]["min_estimable_fraction"],
            "q2_min_principal_angle_deg": cfg["q2"]["multiple_realizability"]["min_principal_angle_deg"],
            "q2_max_subspace_overlap": cfg["q2"]["multiple_realizability"]["max_subspace_overlap"],
        },
        "note": "Main freeze requires annotation.rater_branch = 1 or 2 and a validated, manipulation-checked, hashed 40-operation data grid. No outcome or threshold changes after main freeze.",
    }
    return manifest


def write_manifest(manifest: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")


def verify_manifest(manifest: dict[str, Any], repo_root: Path | None = None) -> dict[str, Any]:
    root = repo_root or REPO_ROOT
    current = instrument_hashes(root)
    recorded = manifest.get("file_sha256", {})
    changed = sorted(
        k for k in set(current) | set(recorded) if current.get(k) != recorded.get(k)
    )
    return {"ok": len(changed) == 0, "changed_files": changed}
