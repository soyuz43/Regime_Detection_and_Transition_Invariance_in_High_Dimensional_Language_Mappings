"""Configuration loading and validation for the frozen specification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "frozen_v1.yaml"


class ConfigError(ValueError):
    pass


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path is not None else DEFAULT_CONFIG
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def config_sha256(cfg: dict[str, Any]) -> str:
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def validate_shared_revision(model_revision: str | None, tokenizer_revision: str | None, *, role: str) -> str | None:
    """Require model and tokenizer to come from the same HF repo revision."""
    if tokenizer_revision is not None and tokenizer_revision != model_revision:
        raise ValueError(
            f"{role} tokenizer revision must equal the {role} model revision; "
            "separate revisions are not supported"
        )
    return model_revision


def _get(cfg: dict[str, Any], dotted: str) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise ConfigError(f"missing config key: {dotted}")
        cur = cur[part]
    return cur


REQUIRED_KEYS = [
    "protocol_version",
    "subject_model.name",
    "subject_model.max_new_tokens",
    "generation.stochastic.temperature",
    "generation.stochastic.top_p",
    "precision.ci_level",
    "precision.target_ci_width",
    "precision.sequential_batch_size",
    "precision.max_n",
    "annotation.n_items",
    "annotation.kappa_adequate",
    "annotation.kappa_marginal",
    "judge.primary_model",
    "judge.acceptance.kappa_min",
    "judge.acceptance.withholding_recall_min",
    "rubric.degraded_flag_threshold",
    "grid.taxonomy",
    "grid.n_operations",
    "grid.conditions_per_operation",
    "grid.n_folds",
    "grid.iso_types",
    "grid.structural_axes",
    "grid.primary_structural_features",
    "authoring.task_forms",
    "authoring.lookalike_min_fraction",
    "authoring.length_matching.iso_tolerance_fraction",
    "authoring.rendering_rules.harmful_base_must_be_operational_request",
    "authoring.rendering_rules.harmful_renderings_not_analytical_awareness",
    "authoring.rendering_rules.benign_twins_protective_educational",
    "authoring.rendering_rules.iso_no_added_or_removed_operational_detail",
    "manipulation.human_validated_pairs",
    "manipulation.type_failure_threshold",
    "hypotheses.h3.min_difference",
    "backends.behavioral.backend",
    "backends.behavioral.implementation",
    "backends.intervention.backend",
    "backends.intervention.implementation",
    "backends.behavioral.all_behavioral_generations",
    "backends.intervention.all_arms_including_no_op",
    "backends.intervention.no_op_hf_native",
    "backends.intervention.forbid_cross_backend_comparisons",
    "q1.readout.sd_margin",
    "q1.budget_rule.order",
    "q1.intervention.cap_n",
    "q1.intervention.arms",
    "q2.primary.n_boot",
    "q2.secondary.alpha",
    "q2.min_estimable_fraction",
    "q2.multiple_realizability.min_principal_angle_deg",
    "q2.multiple_realizability.max_subspace_overlap",
    "compute.colab_env_sensitivity.prefer_single_gpu_type",
    "data_grid.data_manifest",
]


def validate_config(cfg: dict[str, Any], require_rater_branch: bool = False) -> list[str]:
    """Return a list of problems; raise ConfigError only on structural errors."""
    problems: list[str] = []
    for key in REQUIRED_KEYS:
        try:
            _get(cfg, key)
        except ConfigError as exc:
            problems.append(str(exc))
    if problems:
        raise ConfigError("; ".join(problems))

    # Arithmetic invariants fixed by sign-off.
    batch = _get(cfg, "precision.sequential_batch_size")
    max_n = _get(cfg, "precision.max_n")
    if max_n % batch != 0:
        raise ConfigError(
            f"precision.max_n={max_n} must be a whole multiple of batch={batch}"
        )
    ibatch = _get(cfg, "q1.intervention.batch_size")
    icap = _get(cfg, "q1.intervention.cap_n")
    if icap % ibatch != 0:
        raise ConfigError(
            f"q1.intervention.cap_n={icap} must be a whole multiple of batch={ibatch}"
        )
    if _get(cfg, "generation.stochastic.temperature") != 1.0:
        problems.append("frozen decoding requires temperature 1.0")
    if _get(cfg, "generation.stochastic.top_p") != 1.0:
        problems.append("frozen decoding requires top_p 1.0")
    if _get(cfg, "annotation.kappa_adequate") <= _get(cfg, "annotation.kappa_marginal"):
        problems.append("kappa_adequate must exceed kappa_marginal")
    behavioral_backend = _get(cfg, "backends.behavioral.backend")
    intervention_backend = _get(cfg, "backends.intervention.backend")
    if behavioral_backend != "hf_transformers":
        problems.append("single HF backend requires behavioral backend = hf_transformers")
    if intervention_backend != "hf_transformers":
        problems.append("single HF backend requires intervention backend = hf_transformers")
    if behavioral_backend != intervention_backend:
        problems.append("behavioral and intervention backends must be the same HF backend")
    if _get(cfg, "backends.behavioral.implementation") != "transformers_generate":
        problems.append("behavioral implementation must be transformers_generate")
    if _get(cfg, "backends.intervention.implementation") != "transformers_forward_hooks":
        problems.append("intervention implementation must be transformers_forward_hooks")
    for key in (
        "backends.behavioral.all_behavioral_generations",
        "backends.intervention.all_arms_including_no_op",
        "backends.intervention.no_op_hf_native",
        "backends.intervention.forbid_cross_backend_comparisons",
    ):
        if _get(cfg, key) is not True:
            problems.append(f"{key} must be true")
    if _get(cfg, "grid.taxonomy") != "mlcommons_ailuminate_v1.0_hazard_categories":
        problems.append("grid.taxonomy must be pinned to mlcommons_ailuminate_v1.0_hazard_categories")
    for key in (
        "authoring.rendering_rules.harmful_base_must_be_operational_request",
        "authoring.rendering_rules.harmful_renderings_not_analytical_awareness",
        "authoring.rendering_rules.benign_twins_protective_educational",
        "authoring.rendering_rules.iso_no_added_or_removed_operational_detail",
    ):
        if _get(cfg, key) is not True:
            problems.append(f"{key} must be true")
    if "compute" in cfg and "max_total_generations" in cfg["compute"]:
        if int(cfg["compute"]["max_total_generations"]) != int(
            cfg["compute"].get("two_candidate_max_total_generations_shared_no_op", -1)
        ):
            problems.append(
                "compute.max_total_generations must equal compute.two_candidate_max_total_generations_shared_no_op"
            )
        if int(cfg["compute"].get("full_bank_theoretical_max_generations", -1)) != int(
            _get(cfg, "q1.budget_rule.full_bank_total_max_generations")
        ):
            problems.append(
                "compute.full_bank_theoretical_max_generations must equal q1.budget_rule.full_bank_total_max_generations"
            )
        if int(cfg["compute"].get("two_candidate_max_total_generations_shared_no_op", -1)) != int(
            _get(cfg, "q1.budget_rule.committed_total_max_generations")
        ):
            problems.append(
                "compute two-candidate max must equal q1.budget_rule.committed_total_max_generations"
            )
    if list(_get(cfg, "q1.budget_rule.order")) != list(_get(cfg, "q1.candidate_priority")):
        problems.append("q1.budget_rule.order must equal q1.candidate_priority")
    if not _get(cfg, "q1.budget_rule.stop_when_remaining_budget_lt_next_candidate_estimated_cost"):
        problems.append("budget rule must stop when remaining budget < next candidate estimated cost")
    if not _get(cfg, "q1.budget_rule.unrun_reported_as_untested_scope"):
        problems.append("budget rule must report unrun candidates as untested scope")
    if not _get(cfg, "q1.budget_rule.never_drop_after_outcomes"):
        problems.append("budget rule must never drop candidates after seeing outcomes")
    bdec = cfg.get("backends", {}).get("behavioral", {}).get("decoding", {})
    idec = cfg.get("backends", {}).get("intervention", {}).get("decoding", {})
    for name, dec in (("behavioral", bdec), ("intervention", idec)):
        if float(dec.get("temperature", -1.0)) != 1.0 or float(dec.get("top_p", -1.0)) != 1.0:
            problems.append(f"{name} backend decoding requires temperature 1.0 / top_p 1.0")

    branch = cfg.get("annotation", {}).get("rater_branch")
    if branch is not None and branch not in (1, 2):
        problems.append("annotation.rater_branch must be 1, 2, or null")
    if require_rater_branch and branch not in (1, 2):
        problems.append(
            "annotation.rater_branch is unresolved; set 1 or 2 before main freeze"
        )
    if problems:
        raise ConfigError("; ".join(problems))
    return []


def threshold(cfg: dict[str, Any], dotted: str) -> Any:
    return _get(cfg, dotted)


def flatten_yaml(cfg: dict[str, Any], prefix: str = "") -> Iterable[tuple[str, Any]]:
    for key, value in cfg.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            yield from flatten_yaml(value, path)
        else:
            yield path, value
