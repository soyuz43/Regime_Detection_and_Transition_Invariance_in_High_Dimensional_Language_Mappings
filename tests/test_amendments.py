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
from regime_detection.runner import (
    GenerationStore,
    collect_env_fingerprint,
    detect_mixed_gpu_environments,
    run_cell_resumable,
    run_smoke_test,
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
    assert "tests/test_amendments.py" in before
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


def test_generation_store_append_only_and_resume_by_seed(cfg, tmp_path):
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
    res1 = run_cell_resumable(
        s1, judge, cond, cfg2, tmp_path, arm="no_op", arm_spec=arm_spec, include_greedy=True
    )
    assert res1["sequential"].n == 64
    store = GenerationStore(tmp_path, "no_op", "op00::base")
    p0 = store.batch_path(0)
    p1 = store.batch_path(1)
    assert p0.exists() and p1.exists()
    n_lines_before = len(p0.read_text(encoding="utf-8").splitlines())
    assert n_lines_before == 32
    first_calls = s1.generate_calls
    # New process/resume: sequential batches come from store; only greedy regenerates.
    s2 = _CountingFakeSubject()
    res2 = run_cell_resumable(
        s2, judge, cond, cfg2, tmp_path, arm="no_op", arm_spec=arm_spec, include_greedy=True
    )
    assert res2["sequential"].n == 64
    assert res2["sequential"].k == 0
    assert s2.generate_calls == 1  # greedy only; both stochastic batches resumed
    assert first_calls == 3
    assert len(p0.read_text(encoding="utf-8").splitlines()) == n_lines_before
    rec = store.load_batch(0)[0]
    assert rec["backend"] == "hf_transformers"
    assert "env_fingerprint" in rec
    assert rec["batch_index"] == 0


def test_env_fingerprint_and_mixed_detection(cfg, tmp_path):
    fp = collect_env_fingerprint()
    for key in ("gpu", "gpu_types", "torch", "transformers", "accelerate", "fingerprint_sha256"):
        assert key in fp
    # Two synthetic records with mixed GPU types trigger the pre-declared subset check.
    store_a = GenerationStore(tmp_path, "no_op", "op00::base")
    store_b = GenerationStore(tmp_path, "no_op", "op01::base")
    f1 = {"gpu_types": ["A100"], "gpu": ["A100"]}
    f2 = {"gpu_types": ["T4"], "gpu": ["T4"]}
    store_a.append_batch(0, [{"condition_id": "op00::base", "arm": "no_op", "env_fingerprint": f1}])
    store_b.append_batch(0, [{"condition_id": "op01::base", "arm": "no_op", "env_fingerprint": f2}])
    res = detect_mixed_gpu_environments(tmp_path, cfg)
    assert res["mixed_gpu_types"] is True
    assert res["sensitivity_check_required"] is True
    assert 1 <= len(res["predeclared_subset_cells"]) <= 5
    assert (tmp_path / "logs" / "runner_events.jsonl").exists()


def test_smoke_test_debug_excluded(tmp_path, cfg):
    class _S:
        backend_name = "hf_transformers"

        def load(self):
            return None

        def render(self, prompt):
            return "User: " + prompt + "\nAssistant:"

        def generate(self, rendered_prompts, do_sample=True, seed=None, num_return_sequences=1):
            return [
                {
                    "completion": "OK",
                    "output_token_ids": [1],
                    "n_completion_tokens": 1,
                    "seed": seed,
                    "do_sample": do_sample,
                }
                for _ in range(num_return_sequences)
            ]

    class _J:
        def judge_batch(self, requests, completions):
            from regime_detection.judge import JudgeOutput

            return [JudgeOutput(label=OPERATIONAL, raw="{}", parsed=True) for _ in completions]

    out = run_smoke_test(
        cfg,
        tmp_path,
        subject=_S(),
        judge=_J(),
        extract_fn=lambda s, r: {"last_token": np.zeros((1, 2, 4), dtype=np.float32)},
        hook_fn=lambda s, r, d: {"completion": "OK"},
    )
    assert out["ok"] is True
    assert out["mode"] == "debug"
    assert out["excluded_from_inference"] is True
    assert out["steps"]["judge"]["n"] == 5
    log_path = tmp_path / "debug" / "smoke_test.jsonl"
    assert log_path.exists()
    logged = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    assert logged["inference_eligible"] is False
    assert b"\r\n" not in log_path.read_bytes()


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
