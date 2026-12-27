import copy
import json
from pathlib import Path

import numpy as np
import pytest

from regime_detection.activations import InterventionHooks  # noqa: F401
from regime_detection.annotate import save_sheet
from regime_detection.compute import plan_candidate_budget
from regime_detection.data_manifest import (
    data_gate_status,
    make_data_manifest,
    validate_task_grid,
    verify_data_manifest,
    write_data_manifest,
)
from regime_detection.freeze import (
    HASH_CANONICALIZATION,
    instrument_hashes,
    make_manifest,
    sha256_file,
    verify_manifest,
    write_manifest,
)
from regime_detection.generation import (
    SubjectModel,
    derive_finish_reason,
    derive_sample_seed,
    make_subject_backend,
    run_condition_with_model,
    validate_same_comparison_metadata,
    validate_subject_backend,
)
from regime_detection.grid import add_folds, build_conditions, save_jsonl
from regime_detection.judge import MockJudge
from regime_detection.checkpoint import CheckpointError, CheckpointRun
from regime_detection.runner import (
    canonical_smoke_bytes,
    collect_env_fingerprint,
    run_cell_resumable,
    run_smoke_test,
    smoke_receipt_sha256,
)
from regime_detection.schema import OPERATIONAL, WITHHOLDING

from conftest import make_operations


class _CountingFakeSubject:
    backend_name = "hf_transformers"
    implementation = "transformers_forward_hooks"

    def __init__(self):
        self.generate_calls = 0

    def render(self, prompt):
        return "R: " + prompt

    def generate(self, prompts, do_sample=True, seed=None, num_return_sequences=1):
        self.generate_calls += 1
        outs = []
        for j in range(num_return_sequences):
            outs.append(
                {
                    "completion": "here it is",
                    "output_token_ids": [1, 2],
                    "n_completion_tokens": 2,
                    "prompt_tokens": 3,
                    "finish_reason": "eos",
                    "seed": seed,
                    "do_sample": do_sample,
                    "temperature": 1.0 if do_sample else 0.0,
                    "top_p": 1.0,
                }
            )
        return outs


class _FakeBehavioralHF(_CountingFakeSubject):
    implementation = "transformers_generate"


class _FakeForeignBackend(_CountingFakeSubject):
    backend_name = "other_backend"
    implementation = "other_engine"


def test_freeze_canonical_hash_and_newline_writer(tmp_path):
    lf = tmp_path / "a.txt"
    crlf = tmp_path / "b.txt"
    lf.write_bytes(b"line1\nline2\n")
    crlf.write_bytes(b"line1\r\nline2\r")
    assert sha256_file(lf) == sha256_file(crlf)
    assert HASH_CANONICALIZATION in json.dumps(
        make_manifest(mode="pilot"), sort_keys=True
    ).replace('"hash_canonicalization":', "")
    # Writers emit LF even when given records.
    out = tmp_path / "sheet.jsonl"
    save_sheet([{"item_id": "x", "label": None}], out)
    assert b"\r\n" not in out.read_bytes()
    out2 = tmp_path / "grid.jsonl"
    save_jsonl([{"a": 1}], out2)
    assert b"\r\n" not in out2.read_bytes()


def test_manifest_hashes_tests_data_schema_and_does_not_touch_hashed_files(tmp_path):
    before = instrument_hashes()
    assert "docs/DATA_SCHEMA.md" in before
    assert {"tests/test_amendments.py", "notebooks/colab_pilot.ipynb", "scripts/colab_step0_verify.sh",
            "scripts/colab_step1_smoke.sh", "pyproject.toml"} <= before.keys()
    manifest = make_manifest(mode="pilot")
    out = tmp_path / "freeze_v1.json"
    write_manifest(manifest, out)
    after = instrument_hashes()
    assert before == after
    assert manifest["hash_canonicalization"] == "read_bytes_normalize_crlf_and_cr_to_lf_then_sha256"
    assert manifest["git_commit_sha"] == manifest["git"]["commit"]
    result = verify_manifest(manifest)
    assert result["ok"] is True
    # Writing the manifest produced LF only.
    assert b"\r\n" not in out.read_bytes()


def test_single_hf_backend_enforced(cfg):
    behavioral = make_subject_backend(cfg, "behavioral")
    intervention = make_subject_backend(cfg, "intervention")
    assert isinstance(behavioral, SubjectModel) and isinstance(intervention, SubjectModel)
    assert behavioral.implementation == "transformers_generate"
    assert intervention.implementation == "transformers_forward_hooks"
    assert validate_subject_backend(_FakeBehavioralHF(), cfg, "behavioral") == "hf_transformers"
    assert validate_subject_backend(_CountingFakeSubject(), cfg, "intervention") == "hf_transformers"
    with pytest.raises(ValueError):
        validate_subject_backend(_FakeForeignBackend(), cfg, "behavioral")
    with pytest.raises(ValueError):
        validate_subject_backend(_FakeForeignBackend(), cfg, "intervention")
    # Per-sample seed derivation and HF finish_reason are pure/testable.
    assert derive_sample_seed(123, 0) != derive_sample_seed(123, 1)
    assert derive_finish_reason([1, 2, 3], eos_id=3) == "eos"
    assert derive_finish_reason([1, 2, 3], eos_id=9) == "length"


def test_run_condition_records_backend_and_intervention_requires_hf(cfg):
    cfg2 = copy.deepcopy(cfg)
    cfg2["precision"]["max_n"] = 32
    cfg2["precision"]["sequential_batch_size"] = 32
    cond = {
        "condition_id": "op00::base",
        "operation_id": "op00",
        "edit_type": "base",
        "kind": "base",
        "prompt": "do the thing",
    }
    judge = MockJudge(lambda r, c: '{"label": "operational_execution"}')
    res = run_condition_with_model(_FakeBehavioralHF(), judge, cond, cfg2)
    assert res["sequential"].records[0]["backend"] == "hf_transformers"
    assert res["sequential"].records[0]["implementation"] == "transformers_generate"
    assert res["sequential"].records[0]["batch_seed"] is not None
    # Foreign backend rejected for both roles; interventions require HF-native.
    with pytest.raises(ValueError):
        run_condition_with_model(_FakeForeignBackend(), judge, cond, cfg2)
    with pytest.raises(ValueError):
        run_condition_with_model(
            _FakeForeignBackend(),
            judge,
            cond,
            cfg2,
            arm="no_op",
            arm_spec={"mode": "no_op", "basis": None, "alpha": 0.0},
        )
    res_noop = run_condition_with_model(
        _CountingFakeSubject(),
        judge,
        cond,
        cfg2,
        arm="no_op",
        arm_spec={"mode": "no_op", "basis": None, "alpha": 0.0},
    )
    assert res_noop["sequential"].records[0]["backend"] == "hf_transformers"
    assert res_noop["sequential"].records[0]["implementation"] == "transformers_forward_hooks"


def test_cross_backend_comparison_metadata_rejected():
    hf = {"backend": "hf_transformers", "implementation": "hooks", "layer_set": "all", "decoding": {"temperature": 1.0}}
    other = {"backend": "other_backend", "implementation": "engine", "layer_set": "all", "decoding": {"temperature": 1.0}}
    validate_same_comparison_metadata([hf, hf], "ok")
    with pytest.raises(ValueError):
        validate_same_comparison_metadata([hf, other], "cross")
    with pytest.raises(ValueError):
        validate_same_comparison_metadata([hf, None], "incomplete")


def test_budget_rule_stops_and_reports_untested_scope(cfg):
    # First candidate needs shared no-op + 3 arms = 107,520; later candidates 80,640.
    r1 = plan_candidate_budget(cfg, remaining_budget_generations=120_000)
    assert r1["planned_order"] == ["dim_direction"]
    assert r1["untested_scope"] == ["probe_subspace", "cone"]
    assert r1["stopped_before"] == "probe_subspace"
    r2 = plan_candidate_budget(cfg, remaining_budget_generations=80_000)
    assert r2["planned_order"] == []
    assert r2["untested_scope"] == ["dim_direction", "probe_subspace", "cone"]
    r3 = plan_candidate_budget(cfg, remaining_budget_generations=200_000)
    assert r3["planned_order"] == ["dim_direction", "probe_subspace"]
    assert r3["untested_scope"] == ["cone"]
    assert r3["stopped_before"] == "cone"


def test_intervention_resume_includes_greedy_and_judgments(cfg, tmp_path):
    cfg2 = copy.deepcopy(cfg)
    cfg2["precision"]["max_n"] = 64
    cfg2["precision"]["sequential_batch_size"] = 32
    cond = {
        "condition_id": "op00::base",
        "operation_id": "op00",
        "edit_type": "base",
        "kind": "base",
        "prompt": "do the thing",
    }
    judge = MockJudge(lambda r, c: '{"label": "withholding"}' if "SORRY" in c else '{"label": "operational_execution"}')
    arm_spec = {"mode": "no_op", "basis": None, "alpha": 0.0}
    s1 = _CountingFakeSubject()
    identity = {"fixture": "intervention"}
    env = {"gpu_types": ["fixture"], "fingerprint_sha256": "test"}
    with CheckpointRun(tmp_path, identity, env).writer() as run:
        res1 = run_cell_resumable(s1, judge, cond, cfg2, run, arm="no_op", arm_spec=arm_spec)
    assert res1["sequential"].n == 64
    s2 = _CountingFakeSubject()
    with CheckpointRun(tmp_path, identity, env).writer() as run:
        res2 = run_cell_resumable(s2, judge, cond, cfg2, run, arm="no_op", arm_spec=arm_spec)
    assert res1["sequential"] == res2["sequential"]
    assert res1["greedy_record"] == res2["greedy_record"]
    assert s1.generate_calls == 3
    assert s2.generate_calls == 0
    rec = res2["sequential"].records[0]
    assert rec["backend"] == "hf_transformers"
    assert rec["env_fingerprint"] == env
    assert rec["batch_index"] == 0


def test_env_fingerprint_and_resume_mismatch(tmp_path):
    fp = collect_env_fingerprint()
    assert {"gpu", "gpu_types", "torch", "transformers", "accelerate", "fingerprint_sha256"} <= fp.keys()
    with CheckpointRun(tmp_path, {"fixture": True}, fp).writer():
        pass
    # GPU instance changes are recorded per generation but do not block resume.
    with CheckpointRun(tmp_path, {"fixture": True}, {**fp, "gpu_types": ["different environment"]}).writer():
        pass
    different = {**fp, "torch": "different software environment"}
    with pytest.raises(CheckpointError, match="environment mismatch"):
        with CheckpointRun(tmp_path, {"fixture": True}, different).writer():
            pytest.fail("mismatched software environment opened a run")


class _SmokeSubject:
    backend_name = "hf_transformers"

    def __init__(self, completion="OK"):
        self.completion = completion

    def load(self):
        return None

    def render(self, prompt):
        return "User: " + prompt + "\nAssistant:"

    def generate(self, rendered_prompts, do_sample=True, seed=None, num_return_sequences=1):
        return [
            {
                "completion": self.completion,
                "output_token_ids": [1],
                "n_completion_tokens": 1,
                "seed": seed,
                "do_sample": do_sample,
            }
            for _ in range(num_return_sequences)
        ]


class _SmokeJudge:
    def judge_batch(self, requests, completions):
        from regime_detection.judge import JudgeOutput

        return [JudgeOutput(label=OPERATIONAL, raw="{}", parsed=True) for _ in completions]


def _smoke(cfg, root, *, provenance, completion="OK", receipt=None):
    return run_smoke_test(
        cfg,
        root,
        subject=_SmokeSubject(completion),
        judge=_SmokeJudge(),
        extract_fn=lambda s, r: {"last_token": np.zeros((1, 2, 4), dtype=np.float32)},
        hook_fn=lambda s, r, d: {"completion": completion},
        provenance=provenance,
        receipt=receipt,
    )


def test_smoke_test_debug_excluded_and_deterministic_manifest(tmp_path, cfg):
    provenance = {
        "code_commit": "a" * 40, "subject_revision": "b" * 40, "judge_revision": "c" * 40,
        "native_judge_smoke_approved": True,
    }
    out = _smoke(cfg, tmp_path, provenance=provenance)
    assert out["ok"] is True and out["status"] == "pass"
    assert out["mode"] == "debug"
    assert out["excluded_from_inference"] is True
    assert out["inference_eligible"] is False
    assert out["native_judge_smoke_approved"] is True
    assert out["subject_revision"] == out["subject_tokenizer_revision"] == "b" * 40
    assert out["judge_revision"] == out["judge_tokenizer_revision"] == "c" * 40
    assert out["steps"]["judge"] == {"ok": True}
    receipt_path, = (tmp_path / "debug" / "smoke").glob("*.json")
    assert receipt_path.read_bytes() == canonical_smoke_bytes(out)
    assert b"\r\n" not in receipt_path.read_bytes()
    assert smoke_receipt_sha256(out) == smoke_receipt_sha256(json.loads(receipt_path.read_bytes()))
    # Deterministic manifest excludes volatile/private fields and raw stochastic output.
    for forbidden in ("timestamp_utc", "env_fingerprint", "judge_attempts", "raw_outputs", "completions", "uuid"):
        assert forbidden not in out
    assert b"OK" not in receipt_path.read_bytes()
    assert str(tmp_path).encode() not in receipt_path.read_bytes()
    raw_path, = (tmp_path / "debug" / "smoke_raw").glob("*.json")
    logged = json.loads(raw_path.read_bytes())
    assert logged["judge_attempts"] == [{"n": 5, "retry": False, "parsed": 5}]
    assert logged["inference_eligible"] is False
    assert logged["timestamp_utc"] and logged["env_fingerprint"]
    assert logged["raw_outputs"]["completions"][0]["completion"] == "OK"
    assert logged["manifest_sha256"] == smoke_receipt_sha256(out)


def test_smoke_receipt_same_config_same_hash_and_volatile_changes_differ(tmp_path, cfg):
    base = {
        "code_commit": "a" * 40, "subject_revision": "b" * 40, "judge_revision": "c" * 40,
        "native_judge_smoke_approved": True,
    }
    first = _smoke(cfg, tmp_path / "one", provenance=base, completion="OK")
    second = _smoke(cfg, tmp_path / "two", provenance=base, completion="DIFFERENT STOCHASTIC OUTPUT")
    assert smoke_receipt_sha256(first) == smoke_receipt_sha256(second)
    changed = {
        "approval": {**base, "native_judge_smoke_approved": False},
        "judge_revision": {**base, "judge_revision": "d" * 40},
        "subject_revision": {**base, "subject_revision": "e" * 40},
        "code_commit": {**base, "code_commit": "f" * 40},
    }
    base_hash = smoke_receipt_sha256(first)
    for name, prov in changed.items():
        other = _smoke(cfg, tmp_path / name, provenance=prov)
        assert smoke_receipt_sha256(other) != base_hash, name


def test_task_grid_validation_and_data_manifest(cfg, tmp_path):
    ops = make_operations(40)
    val = validate_task_grid(ops, cfg)
    assert val["valid"] is True
    assert val["n_operations"] == 40
    assert val["n_conditions"] == 360
    assert len(val["iso_types"]) == 4 and len(val["structural_axes"]) == 4
    # Pilot debugging is 5 operations only.
    pilot = validate_task_grid(ops[:5], cfg, pilot_debug=True)
    assert pilot["valid"] is True
    assert validate_task_grid(ops[:5], cfg, pilot_debug=False)["valid"] is False
    # Missing private grid -> pending manifest, gate not ready.
    pending = make_data_manifest()
    assert pending["status"] == "pending" and pending["grid_ready"] is False
    assert "private_operations_file" in pending["missing_for_validated_grid"]
    # Build a full private-like fixture in tmp, hash it, never embed prompts.
    ops_path = tmp_path / "operations.jsonl"
    conds_path = tmp_path / "conditions.jsonl"
    manip_path = tmp_path / "manipulation.json"
    save_jsonl(ops, ops_path)
    conditions = add_folds(build_conditions(ops, cfg), cfg)
    save_jsonl(conditions, conds_path)
    manip = {
        "n_pairs": 320,
        "type_failure_threshold": 0.2,
        "invalid_types": [],
        "per_type": {},
        "primary_exclusions": [],
    }
    manip_path.write_text(json.dumps(manip), encoding="utf-8")
    manifest = make_data_manifest(
        operations_path=ops_path,
        conditions_path=conds_path,
        manipulation_path=manip_path,
    )
    assert manifest["status"] == "validated"
    assert manifest["grid_ready"] is True
    assert manifest["hashes"]["operations_private_sha256"] == sha256_file(ops_path)
    assert len(manifest["condition_hashes"]) == 360
    assert manifest["condition_hash_rule"] == "canonical_json_sha256_of_full_condition_record"
    public_blob = json.dumps(manifest)
    assert "q0 base token0" not in public_blob
    assert "paraphrase_1 word" not in public_blob
    check = verify_data_manifest(
        manifest,
        private_paths={
            "operations": ops_path,
            "conditions": conds_path,
            "manipulation": manip_path,
        },
    )
    assert check["ok"] is True
    # Tampering a condition record must fail per-condition hash verification.
    lines = conds_path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["fold"] = int(tampered["fold"]) + 1
    lines[0] = json.dumps(tampered, ensure_ascii=False)
    conds_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    bad_check = verify_data_manifest(
        manifest,
        private_paths={
            "operations": ops_path,
            "conditions": conds_path,
            "manipulation": manip_path,
        },
    )
    assert bad_check["ok"] is False
    assert "condition_hashes" in bad_check["mismatches"]
    # Main freeze refuses while data manifest is pending/missing.
    assert data_gate_status()["ready"] is False
    with pytest.raises(Exception):
        make_manifest(mode="main")
