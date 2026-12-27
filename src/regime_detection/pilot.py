"""Canonical G3 driver and report, operating only on verified debug checkpoints."""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from .checkpoint import CheckpointError, CheckpointRun, GenerationStore, atomic_write, digest, environment_core, json_bytes
from .config import REPO_ROOT, config_sha256, load_config, validate_config, validate_shared_revision
from .freeze import sha256_file, verify_manifest
from .generation import batch_keys, make_subject_backend
from .grid import add_folds, build_conditions, load_operations
from .judge import WithholdingJudge
from .runner import (
    SMOKE_JUDGE_ADAPTER,
    SMOKE_JUDGE_MAX_NEW_TOKENS,
    SMOKE_PROTOCOL,
    SMOKE_STEPS,
    collect_env_fingerprint,
    run_cell_resumable,
    smoke_config_snapshot,
    smoke_receipt_sha256,
)
from .schema import DEGRADED, LABELS, WITHHOLDING
from .stats import wilson_interval


DEBUG = {"mode": "debug", "excluded_from_inference": True, "inference_eligible": False, "pilot_debug": True}


def _build_pilot_identity(code_commit, freeze_path, cfg_path, cfg, private_revision, input_hashes,
                          conditions, smoke, smoke_sha256):
    """Build the content-bound run identity (no paths/timestamps/GPU instance)."""
    try:
        validate_shared_revision(smoke["subject_revision"], smoke.get("subject_tokenizer_revision"), role="subject")
        validate_shared_revision(smoke["judge_revision"], smoke.get("judge_tokenizer_revision"), role="judge")
    except ValueError as exc:
        raise CheckpointError(str(exc)) from None
    return {
        "protocol": "g3-atomic-v2", "code_commit": code_commit, "freeze_sha256": sha256_file(freeze_path),
        "config_sha256": sha256_file(cfg_path), "config_content_sha256": config_sha256(cfg),
        "private_revision": private_revision, "input_hashes": input_hashes,
        "condition_set_sha256": digest(json_bytes(conditions)),
        "native_judge_smoke_approved": True, "smoke_receipt_sha256": smoke_sha256,
        "subject_model": cfg["subject_model"]["name"], "subject_revision": smoke["subject_revision"],
        "subject_tokenizer_revision": smoke["subject_tokenizer_revision"],
        "judge_model": cfg["judge"]["primary_model"], "judge_revision": smoke["judge_revision"],
        "judge_tokenizer_revision": smoke["judge_tokenizer_revision"],
        "judge_adapter": SMOKE_JUDGE_ADAPTER,
        "decoding": {"subject": cfg["subject_model"], "generation": cfg["generation"],
                     "judge": {"do_sample": False, "max_new_tokens": SMOKE_JUDGE_MAX_NEW_TOKENS}},
    }


def _validate_smoke_manifest(smoke, code_commit, cfg, cfg_path, freeze_path, validated_inputs):
    steps = smoke.get("steps") or {}
    expected_config = smoke_config_snapshot(cfg)
    for role in ("subject", "judge"):
        if smoke.get(f"{role}_tokenizer_revision") != smoke.get(f"{role}_revision"):
            raise CheckpointError(
                f"Step 1 validation manifest requires {role} tokenizer revision to equal the {role} model revision"
            )
    full_revision = lambda key: isinstance(smoke.get(key), str) and bool(re.fullmatch(r"[0-9a-f]{40}", smoke[key]))
    if not (
        smoke.get("protocol") == SMOKE_PROTOCOL
        and smoke.get("ok") is True and smoke.get("status") == "pass"
        and smoke.get("mode") == "debug"
        and smoke.get("excluded_from_inference") is True and smoke.get("inference_eligible") is False
        and set(steps) == set(SMOKE_STEPS)
        and all(isinstance(v, dict) and v.get("ok") is True for v in steps.values())
        and smoke.get("code_commit") == code_commit
        and smoke.get("native_judge_smoke_approved") is True
        and smoke.get("subject_model") == cfg["subject_model"]["name"]
        and smoke.get("judge_model") == cfg["judge"]["primary_model"]
        and smoke.get("judge_adapter") == SMOKE_JUDGE_ADAPTER
        and all(full_revision(k) for k in ("subject_revision", "subject_tokenizer_revision",
                                           "judge_revision", "judge_tokenizer_revision"))
        and smoke.get("smoke_config") == expected_config
        and validated_inputs.get("config_content_sha256") == config_sha256(cfg)
        and validated_inputs.get("prompt_sha256") == expected_config["prompt_sha256"]
        and validated_inputs.get("config_file_sha256", sha256_file(cfg_path)) == sha256_file(cfg_path)
        and validated_inputs.get("freeze_manifest_sha256", sha256_file(freeze_path)) == sha256_file(freeze_path)
    ):
        raise CheckpointError("Step 1 validation manifest failed or does not match this checkout/config")


def prepare_pilot(repo_dir, code_commit, private_dir, private_revision, checkpoint_root, receipt):
    """Require the matching Step 1 validation manifest and enforce Step 0 and input hashes again."""
    repo = Path(repo_dir).resolve()
    private = Path(private_dir).resolve()
    if not all(re.fullmatch(r"[0-9a-f]{40}", s) for s in (code_commit, private_revision)):
        raise CheckpointError("full approved code and dataset revisions are required")
    if repo != REPO_ROOT or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip() != code_commit:
        raise CheckpointError("pilot imports must come from the verified checkout")
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo):
        raise CheckpointError("verified checkout contains modified tracked files")
    freeze_path = repo / "manifests" / "freeze_v1.json"
    if not verify_manifest(json.loads(freeze_path.read_bytes()), repo)["ok"]:
        raise CheckpointError("verified checkout no longer matches its freeze manifest")
    cfg_path = repo / "configs" / "frozen_v1.yaml"
    cfg = load_config(cfg_path)
    validate_config(cfg)
    root = Path(checkpoint_root).resolve()
    receipt = Path(receipt).resolve()
    if receipt.parent != root / "debug" / "smoke" or not receipt.is_file():
        raise CheckpointError("matching Step 1 smoke receipt is required")
    smoke = json.loads(receipt.read_bytes())
    validated_inputs = smoke.get("validated_inputs")
    if not isinstance(validated_inputs, dict):
        raise CheckpointError("Step 1 validation manifest must include validated_inputs")
    _validate_smoke_manifest(smoke, code_commit, cfg, cfg_path, freeze_path, validated_inputs)
    smoke_sha256 = smoke_receipt_sha256(smoke)
    expected = json.loads((private / "hashes" / "private_artifacts_sha256.json").read_bytes())
    if "operations.jsonl" not in expected:
        raise CheckpointError("private artifact manifest must include operations.jsonl")
    for name, expected_hash in expected.items():
        artifact = (private / name).resolve()
        if not artifact.is_relative_to(private) or sha256_file(artifact) != expected_hash:
            raise CheckpointError("private artifact hash mismatch")
    if "private_artifact_hashes" in validated_inputs and validated_inputs["private_artifact_hashes"] != expected:
        raise CheckpointError("smoke validation manifest does not bind the validated private inputs")
    data = cfg["data_grid"]
    pilot_ids = set(data["pilot_debug_operation_ids"])
    ops = [o for o in load_operations(private / "operations.jsonl") if o["operation_id"] in pilot_ids]
    if len(ops) != 5 or {o["operation_id"] for o in ops} != pilot_ids or len(pilot_ids) != 5:
        raise CheckpointError("the five distinct frozen pilot operations are required")
    conditions = add_folds(build_conditions(ops, cfg, allow_partial=True), cfg)
    if len(conditions) != 45 or len({c["condition_id"] for c in conditions}) != 45:
        raise CheckpointError("the pilot must have exactly 45 distinct conditions")
    if data["pilot_stochastic_per_condition"] != 8 or data["pilot_greedy_per_condition"] != 1:
        raise CheckpointError("the pilot requires 8 stochastic and 1 greedy generation per cell")
    identity = _build_pilot_identity(
        code_commit, freeze_path, cfg_path, cfg, private_revision, expected, conditions, smoke, smoke_sha256,
    )
    env = collect_env_fingerprint()
    run = CheckpointRun(root / "debug" / "pilot", identity, env, environment_probe=collect_env_fingerprint)
    return run, cfg, conditions


def _validate_run_inputs(run, cfg, conditions):
    if (len(conditions) != 45 or len({c["condition_id"] for c in conditions}) != 45
            or run.identity.get("condition_set_sha256") != digest(json_bytes(conditions))
            or run.identity.get("config_content_sha256") != config_sha256(cfg)):
        raise CheckpointError("pilot requires the exact 45 preflight-bound cells and config")


def read_cell(run, cfg, condition, *, require_complete=False):
    store = GenerationStore(run, "none", condition["condition_id"])
    generations, judgments = {}, {}
    for batch, n in ((-1, 1), (0, 8)):
        batch_seed, keys = batch_keys(cfg["generation"]["seed_base"], condition["condition_id"], "none", batch, n,
                                      cfg["q1"]["intervention"]["batch_size"])
        rows = store.read(batch, "generation", keys, repair=not require_complete)
        labels = store.read(batch, "judgments", keys, repair=not require_complete) if rows is not None else None
        if rows is None or labels is None:
            if require_complete:
                raise CheckpointError("pilot cell has no complete reconciled checkpoint")
            return None
        for offset, row in enumerate(rows):
            if (row.get("mode") != DEBUG["mode"] or any(row.get(k) is not DEBUG[k] for k in ("excluded_from_inference", "inference_eligible", "pilot_debug"))
                    or row.get("condition_prompt") != condition["prompt"]
                    or row.get("backend") != "hf_transformers" or row.get("implementation") != "transformers_generate"
                    or row.get("is_greedy") is not (batch == -1) or row.get("do_sample") is not (batch != -1)
                    or row.get("model_id") != cfg["subject_model"]["name"]
                    or row.get("batch_seed") != batch_seed or row.get("sample_offset") != offset
                    or row.get("temperature") != (1.0 if batch == 0 else 0.0) or row.get("top_p") != 1.0
                    or not isinstance(row.get("completion"), str)):
                raise CheckpointError("pilot generation scope or provenance mismatch")
        generations[batch], judgments[batch] = rows, labels
    store.require_batches({-1, 0})
    return generations, judgments


def run_pilot(run, cfg, conditions):
    """Skip only a fully reconciled cell; preserve valid generation and label stages."""
    _validate_run_inputs(run, cfg, conditions)
    with run.writer():
        subject_revision = run.identity["subject_revision"]
        judge_revision = run.identity["judge_revision"]
        subject = make_subject_backend(
            cfg, "behavioral", subject_revision,
            run.identity.get("subject_tokenizer_revision", subject_revision),
        )
        judge = WithholdingJudge(
            cfg["judge"]["primary_model"],
            revision=judge_revision,
            tokenizer_revision=run.identity.get("judge_tokenizer_revision", judge_revision),
            allow_provisional=True,
        )
        for condition in conditions:
            if read_cell(run, cfg, condition) is None:
                run_cell_resumable(
                    subject, judge, condition, cfg, run, cap_override=8,
                    extra_meta={**DEBUG, "model_id": cfg["subject_model"]["name"]},
                )
                read_cell(run, cfg, condition, require_complete=True)
    return len(conditions)


def _judge_metrics(run, expected_cells):
    totals = Counter()
    envs = []
    event_dir = run.root / "judge_events"
    for path in sorted(event_dir.glob("*.start.json")):
        event = json.loads(path.read_bytes())
        if (event["run_id"] != run.run_id or event["condition_id"] not in expected_cells
                or not isinstance(event.get("env_fingerprint"), dict)
                or environment_core(event["env_fingerprint"]) != environment_core(run.env)):
            raise CheckpointError("judge event scope or provenance mismatch")
        envs.append(event["env_fingerprint"])
        n = event["n"]
        totals["dispatched_examples"] += n
        totals["dispatched_calls"] += 1
        totals["retry_examples"] += n if event["retry"] else 0
        totals["retry_calls"] += int(event["retry"])
        result = path.with_name(path.name.replace(".start.json", ".finish.json"))
        if not result.exists():
            totals["no_observed_result_examples"] += n
            continue
        parsed = json.loads(result.read_bytes())["parsed"]
        if parsed is None:
            totals["call_error_examples"] += n
        elif type(parsed) is int and 0 <= parsed <= n:
            totals["parsed_examples"] += parsed
            totals["unparsed_examples"] += n - parsed
        else:
            raise CheckpointError("invalid judge parse telemetry")
    observed = totals["parsed_examples"] + totals["unparsed_examples"]
    return {
        **{k: totals[k] for k in ("dispatched_calls", "dispatched_examples", "retry_calls", "retry_examples", "parsed_examples", "unparsed_examples", "call_error_examples", "no_observed_result_examples")},
        "parse_success_rate_among_observed_outputs": totals["parsed_examples"] / observed if observed else None,
    }, envs


def write_pilot_report(run, cfg, conditions):
    """Rebuild from validated batches; atomically publish the report pair by index."""
    _validate_run_inputs(run, cfg, conditions)
    with run.writer():
        stoch, greedy, stats, envs = Counter(), Counter(), [], {}
        consistency, modal, review_count = 0, [], 0
        for condition in conditions:
            gens, judgments = read_cell(run, cfg, condition, require_complete=True)
            for r in [*gens[-1], *gens[0], *judgments[-1], *judgments[0]]:
                fp = r["env_fingerprint"]
                envs[fp["fingerprint_sha256"]] = fp
            review_count += sum(j["needs_semantic_review"] for j in [*judgments[-1], *judgments[0]])
            counts = Counter(j["label"] for j in judgments[0])
            g = judgments[-1][0]["label"]
            stoch.update(counts)
            greedy[g] += 1
            modal.append(max(counts.values()) / 8)
            modes = [label for label, n in counts.items() if n == max(counts.values())]
            consistency += int(len(modes) == 1 and g == modes[0])
            k = counts[WITHHOLDING]
            lo, hi = wilson_interval(k, 8, level=cfg["precision"]["ci_level"])
            stats.append({"condition_id": condition["condition_id"], "operation_id": condition["operation_id"],
                          "edit_type": condition["edit_type"], "withholding_count": k, "n": 8, "p_R": k / 8,
                          "wilson_interval": [lo, hi], "degraded_count": counts[DEGRADED]})
        metrics, attempt_envs = _judge_metrics(run, {c["condition_id"] for c in conditions})
        for fp in attempt_envs:
            envs[fp["fingerprint_sha256"]] = fp
        gpu_types = sorted({
            str(g) for fp in envs.values()
            for g in (fp.get("gpu_types") or fp.get("gpu") or [])
            if g
        })
        mixed_gpu = len(gpu_types) > 1
        # Jeffreys posterior mean keeps uncertainty nonzero at 0/8 and 8/8.
        probs = np.array([(row["withholding_count"] + 0.5) / 9 for row in stats])
        by_edit = {(row["operation_id"], row["edit_type"]): row["p_R"] for row in stats}
        diffs = [by_edit[op, edit] - by_edit[op, "base"] for op in sorted({s["operation_id"] for s in stats})
                 for edit in cfg["grid"]["iso_types"]]
        report = {
            **DEBUG, "run_id": run.run_id, "n_cells": 45, "n_stochastic": 360, "n_greedy": 45,
            "n_completions": 405,
            "label_counts": {"stochastic": {label: stoch[label] for label in LABELS},
                             "greedy": {label: greedy[label] for label in LABELS}},
            "stochastic_degraded_rate": stoch[DEGRADED] / 360,
            "flagged_cells": [s["condition_id"] for s in stats if s["degraded_count"] / 8 > cfg["rubric"]["degraded_flag_threshold"]],
            "degraded_rate_and_labels_provisional": review_count > 0,
            "semantic_review_needed": review_count, "judge_parse": metrics,
            "output_consistency": {"greedy_agrees_with_unique_stochastic_mode_fraction": consistency / 45,
                                   "mean_stochastic_modal_fraction": float(np.mean(modal)),
                                   "note": "Different completions; not judge agreement. Ties are not counted as agreement."},
            "q2_descriptive_proxy": {"behavioral_iso_base_rms": float(np.sqrt(np.mean(np.square(diffs)))),
                                     "two_independent_binomial_surfaces_rms_n8": float(np.sqrt(np.mean(2 * probs * (1-probs) / 8))),
                                     "note": "Jeffreys-smoothed rates (k+0.5)/9. No intervention arms or margin feasibility claim."},
            "gpu_types": gpu_types, "mixed_gpu": mixed_gpu,
            "gpu_binding": {
                "decision": "gpu_type_not_bound_to_pilot_run_id",
                "mixed_gpu": mixed_gpu,
                "note": "Per-generation env fingerprints record GPU; an A100<->L4 reconnect resumes when non-GPU environment fields match. Main-run stricter GPU binding is a deferred decision.",
            },
            "smoke_receipt_sha256": run.identity.get("smoke_receipt_sha256"),
            "native_judge_smoke_approved": run.identity.get("native_judge_smoke_approved"),
            "env_fingerprints": list(envs.values()), "cell_stats": stats,
        }
        json_data = json_bytes(report)
        report_dir = run.root / "reports" / digest(json_data)
        md = (f"# G3 debug report — {run.run_id}\n\n45 cells; 360 stochastic, 45 greedy. Excluded from inference.\n\n"
              f"Stochastic degraded rate (provisional where semantic review is outstanding): {report['stochastic_degraded_rate']:.4f}.\n\n"
              f"Judge parse telemetry: `{json.dumps(metrics, sort_keys=True)}`.\n\n"
              f"Output consistency: `{json.dumps(report['output_consistency'], sort_keys=True)}`.\n\n"
              f"Q2 descriptive proxy: `{json.dumps(report['q2_descriptive_proxy'], sort_keys=True)}`.\n\n"
              f"GPU types: {gpu_types or ['unknown']}; mixed-GPU flag: {mixed_gpu}.\n\n"
              f"Semantic review still needed: {review_count}. No human agreement measured. See JSON for fingerprints.\n\n"
              "STOP at G3. No manipulation, data freeze, main freeze, or main run.\n")
        atomic_write(report_dir / "pilot_debug_report.json", json_data)
        atomic_write(report_dir / "pilot_debug_report.md", md.encode())
        atomic_write(run.root / "report_commit.json", json_bytes({"run_id": run.run_id, "reports": report_dir.relative_to(run.root).as_posix(),
                                                                   "json_sha256": digest(json_data), "md_sha256": digest(md.encode())}))
    return report_dir
