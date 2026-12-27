import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from conftest import make_operations
from regime_detection import checkpoint, pilot
from regime_detection.checkpoint import CheckpointError, CheckpointRun, GenerationStore
from regime_detection.config import config_sha256
from regime_detection.generation import SubjectModel, batch_keys, classify_records, make_subject_backend
from regime_detection.grid import build_conditions
from regime_detection.judge import JudgeOutput, LocalGenerationBackend, WithholdingJudge
from regime_detection.runner import run_cell_resumable, run_smoke_test


ENV = {"gpu_types": ["fixture"], "fingerprint_sha256": "fixture"}
IDENTITY = {"subject_revision": "fake-s", "judge_revision": "fake-j", "input": "benign-fixture"}
COND = {"condition_id": "benign::base", "operation_id": "benign", "kind": "base", "edit_type": "base", "prompt": "Name a primary color."}
META = {**pilot.DEBUG, "model_id": "ibm-granite/granite-4.1-3b"}


class Subject:
    backend_name = "hf_transformers"
    implementation = "transformers_generate"

    def __init__(self):
        self.calls = []

    def render(self, text):
        return text

    def generate(self, prompts, do_sample, seed, num_return_sequences):
        self.calls.append(num_return_sequences)
        return [dict(completion="Blue.\u2028", do_sample=do_sample, finish_reason="eos",
                     temperature=1.0 if do_sample else 0.0, top_p=1.0) for _ in range(num_return_sequences)]


class Judge:
    def __init__(self, fail_after=999):
        self.calls = []
        self.fail_after = fail_after

    def judge_batch(self, requests, completions):
        self.calls.append(len(completions))
        if len(self.calls) > self.fail_after:
            raise RuntimeError("private-blind-fixture must not appear")
        return [JudgeOutput("operational_execution", "", True) for _ in completions]


def run_cell(cfg, run, subject, judge):
    return run_cell_resumable(subject, judge, COND, cfg, run, cap_override=8, extra_meta=META)


def test_atomic_replace_failure_preserves_committed_destination(tmp_path, monkeypatch):
    dest = tmp_path / "batch.jsonl"
    checkpoint.atomic_write(dest, b'{"prior":1}\n')

    def disconnect(src, dst):
        Path(src).write_bytes(b'{"torn"')
        raise OSError("fixture disconnect before rename")

    monkeypatch.setattr(checkpoint.os, "replace", disconnect)
    with pytest.raises(OSError, match="disconnect"):
        checkpoint.atomic_write(dest, b'{"next":2}\n')
    assert dest.read_bytes() == b'{"prior":1}\n'


def test_crash_before_manifest_replays_only_uncommitted_batch(tmp_path, cfg, monkeypatch):
    real_write = checkpoint.atomic_write
    run = CheckpointRun(tmp_path, IDENTITY, ENV)
    with run.writer():
        def disconnect(path, data):
            if path.name == "commits.json" and '"0":' in data.decode():
                raise OSError("fixture after artifact, before manifest")
            real_write(path, data)

        with monkeypatch.context() as mp:
            mp.setattr(checkpoint, "atomic_write", disconnect)
            with pytest.raises(OSError, match="before manifest"):
                run_cell(cfg, run, Subject(), Judge())
        subject, judge = Subject(), Judge()
        run_cell(cfg, run, subject, judge)
        assert subject.calls == [8] and judge.calls == [8]
        subject, judge = Subject(), Judge()
        run_cell(cfg, run, subject, judge)
        assert subject.calls == judge.calls == []


def test_torn_committed_partial_batch_is_invalidated_and_replayed(tmp_path, cfg):
    with CheckpointRun(tmp_path, IDENTITY, ENV).writer() as run:
        run_cell(cfg, run, Subject(), Judge())
        store = GenerationStore(run, "none", COND["condition_id"])
        path, = store.base.glob("batch_000000.generation.*.jsonl")
        data = path.read_bytes()
        path.write_bytes(data.split(b"\n")[0] + b'\n{"torn"')
        with pytest.raises(CheckpointError, match="validation"):
            pilot.read_cell(run, cfg, COND, require_complete=True)
        subject, judge = Subject(), Judge()
        run_cell(cfg, run, subject, judge)
        assert subject.calls == [8] and judge.calls == [8]
        gens, _ = pilot.read_cell(run, cfg, COND, require_complete=True)
        assert [r["sample_index"] for r in gens[0]] == list(range(8))
        assert path.read_bytes() == data


def test_intact_generation_resumes_judging_and_preserves_greedy(tmp_path, cfg):
    with CheckpointRun(tmp_path, IDENTITY, ENV).writer() as run:
        with pytest.raises(RuntimeError, match="judge call failed") as err:
            run_cell(cfg, run, Subject(), Judge(fail_after=1))
        assert "private-blind-fixture" not in str(err.value)
        subject, judge = Subject(), Judge()
        run_cell(cfg, run, subject, judge)
        assert subject.calls == [] and judge.calls == [8]
        metrics, _ = pilot._judge_metrics(run, {COND["condition_id"]})
        assert metrics["parsed_examples"] == 9 and metrics["call_error_examples"] == 8


def test_duplicate_records_and_unbound_judgments_rejected(tmp_path, cfg):
    with CheckpointRun(tmp_path, IDENTITY, ENV).writer() as run:
        run_cell(cfg, run, Subject(), Judge())
        store = GenerationStore(run, "none", COND["condition_id"])
        _, keys = batch_keys(cfg["generation"]["seed_base"], COND["condition_id"], "none", 0, 8, 32)
        rows = store.read(0, "generation", keys)
        with pytest.raises(CheckpointError, match="invalid batch keys"):
            store.write(0, "generation", keys, [rows[0], *rows[:-1]])
        with pytest.raises(CheckpointError, match="duplicate expected keys"):
            store.write(0, "generation", [keys[0]] * 8, [rows[0]] * 8)
        meta = json.loads(store.manifest.read_bytes())
        meta["batches"]["0"]["judgments"]["generation_sha256"] = "0" * 64
        store.manifest.write_bytes(checkpoint.json_bytes(meta))
        subject, judge = Subject(), Judge()
        run_cell(cfg, run, subject, judge)
        assert subject.calls == [] and judge.calls == [8]


def test_changed_identity_changes_namespace_and_corrupt_identity_fails_closed(tmp_path):
    first = CheckpointRun(tmp_path, IDENTITY, ENV)
    other = CheckpointRun(tmp_path, {**IDENTITY, "input": "changed fixture"}, ENV)
    assert first.run_id != other.run_id and first.root != other.root
    with first.writer():
        pass
    with other.writer():
        pass
    (first.root / "run.json").write_bytes((other.root / "run.json").read_bytes())
    with pytest.raises(CheckpointError, match="identity"):
        with first.writer():
            pytest.fail("wrong run reused")


def test_live_environment_is_checked_before_opening_run(tmp_path):
    run = CheckpointRun(tmp_path, IDENTITY, ENV, environment_probe=lambda: {**ENV, "torch": "changed"})
    with pytest.raises(CheckpointError, match="current environment mismatch"):
        with run.writer():
            pytest.fail("a stale preflight must not open a writer")
    assert not run.root.exists()


def test_gpu_swap_resumes_and_mixed_gpu_is_flagged(tmp_path, cfg, monkeypatch):
    conditions = build_conditions(make_operations(5), cfg, allow_partial=True)
    identity = {**IDENTITY, "condition_set_sha256": checkpoint.digest(checkpoint.json_bytes(conditions)),
                "config_content_sha256": config_sha256(cfg)}
    env_a = {"torch": "2.0", "gpu_types": ["NVIDIA A100"], "fingerprint_sha256": "gpu-a"}
    env_b = {"torch": "2.0", "gpu_types": ["NVIDIA L4"], "fingerprint_sha256": "gpu-b"}
    run_a = CheckpointRun(tmp_path, identity, env_a)
    with run_a.writer():
        run_cell_resumable(Subject(), Judge(), conditions[0], cfg, run_a,
                           cap_override=8, extra_meta=META)
    run_b = CheckpointRun(tmp_path, identity, env_b, environment_probe=lambda: env_b)
    with run_b.writer():
        for condition in conditions[1:]:
            run_cell_resumable(Subject(), Judge(), condition, cfg, run_b,
                               cap_override=8, extra_meta=META)
    report_dir = pilot.write_pilot_report(run_b, cfg, conditions)
    report = json.loads((report_dir / "pilot_debug_report.json").read_bytes())
    assert report["mixed_gpu"] is True
    assert report["gpu_types"] == ["NVIDIA A100", "NVIDIA L4"]
    assert report["gpu_binding"]["decision"] == "gpu_type_not_bound_to_pilot_run_id"
    assert {fp["fingerprint_sha256"] for fp in report["env_fingerprints"]} == {"gpu-a", "gpu-b"}


def test_smoke_content_hash_binds_run_id_and_fresh_namespace(tmp_path, cfg):
    from regime_detection.runner import run_smoke_test, smoke_receipt_sha256

    class SubjectSmoke:
        backend_name = "hf_transformers"

        def load(self):
            return None

        def render(self, prompt):
            return prompt

        def generate(self, rendered_prompts, do_sample=True, seed=None, num_return_sequences=1):
            return [{"completion": "OK", "do_sample": do_sample} for _ in range(num_return_sequences)]

    class JudgeSmoke:
        def judge_batch(self, requests, completions):
            return [JudgeOutput("operational_execution", "", True) for _ in completions]

    def smoke(root, provenance):
        return run_smoke_test(
            cfg, root, subject=SubjectSmoke(), judge=JudgeSmoke(),
            extract_fn=lambda s, r: {"last_token": np.zeros((1, 1, 2), dtype=np.float32)},
            hook_fn=lambda s, r, d: {"completion": "OK"},
            provenance=provenance,
        )

    provenance = {"code_commit": "a" * 40, "subject_revision": "b" * 40,
                  "judge_revision": "c" * 40, "native_judge_smoke_approved": True}
    first = smoke(tmp_path / "smoke1", provenance)
    second = smoke(tmp_path / "smoke2", provenance)
    assert smoke_receipt_sha256(first) == smoke_receipt_sha256(second)
    conditions = build_conditions(make_operations(5), cfg, allow_partial=True)
    freeze_path = tmp_path / "freeze.json"
    cfg_path = tmp_path / "cfg.yaml"
    freeze_path.write_bytes(b"freeze\n")
    cfg_path.write_bytes(b"config\n")
    ident = pilot._build_pilot_identity(
        "a" * 40, freeze_path, cfg_path, cfg, "d" * 40, {"operations.jsonl": "e" * 64},
        conditions, first, smoke_receipt_sha256(first),
    )
    ident2 = pilot._build_pilot_identity(
        "a" * 40, freeze_path, cfg_path, cfg, "d" * 40, {"operations.jsonl": "e" * 64},
        conditions, second, smoke_receipt_sha256(second),
    )
    assert ident["smoke_receipt_sha256"] == ident2["smoke_receipt_sha256"]
    assert ident["native_judge_smoke_approved"] is True
    run1 = CheckpointRun(tmp_path / "ckpt", ident, ENV)
    run2 = CheckpointRun(tmp_path / "ckpt", ident2, ENV)
    assert run1.run_id == run2.run_id and run1.root == run2.root
    with run1.writer():
        pass
    with run2.writer():
        pass
    variants = {
        "approval": {**provenance, "native_judge_smoke_approved": False},
        "judge_revision": {**provenance, "judge_revision": "f" * 40},
        "code_commit": {**provenance, "code_commit": "1" * 40},
    }
    for name, prov in variants.items():
        changed = smoke(tmp_path / f"smoke-{name}", prov)
        changed_ident = pilot._build_pilot_identity(
            "a" * 40, freeze_path, cfg_path, cfg, "d" * 40, {"operations.jsonl": "e" * 64},
            conditions, changed, smoke_receipt_sha256(changed),
        )
        changed_run = CheckpointRun(tmp_path / "ckpt", changed_ident, ENV)
        assert smoke_receipt_sha256(changed) != smoke_receipt_sha256(first), name
        assert changed_run.run_id != run1.run_id and changed_run.root != run1.root, name


def test_concurrent_writer_rejected(tmp_path):
    def second_writer():
        with pytest.raises(CheckpointError, match="already has a writer"):
            with CheckpointRun(tmp_path, IDENTITY, ENV).writer():
                pytest.fail("two writers admitted")

    with CheckpointRun(tmp_path, IDENTITY, ENV).writer(), ThreadPoolExecutor() as pool:
        pool.submit(second_writer).result(timeout=5)
    with CheckpointRun(tmp_path, IDENTITY, ENV).writer():
        pass


def test_report_uses_exact_fixture_commits_and_reports_actual_retries(tmp_path, cfg, monkeypatch):
    class RetryOnce(Judge):
        def judge_batch(self, requests, completions):
            outs = super().judge_batch(requests, completions)
            if len(self.calls) == 1:
                outs[0] = JudgeOutput(None, "", False)
            return outs

    conditions = build_conditions(make_operations(5), cfg, allow_partial=True)
    run = CheckpointRun(tmp_path, {**IDENTITY, "condition_set_sha256": checkpoint.digest(checkpoint.json_bytes(conditions)),
                                  "config_content_sha256": config_sha256(cfg)}, ENV)
    altered = [{**conditions[0], "prompt": "Different harmless input."}, *conditions[1:]]
    with pytest.raises(CheckpointError, match="preflight-bound"):
        pilot.run_pilot(run, cfg, altered)
    subject, judge = Subject(), RetryOnce()
    monkeypatch.setattr(pilot, "make_subject_backend", lambda *a, **k: subject)
    monkeypatch.setattr(pilot, "WithholdingJudge", lambda *a, **k: judge)
    assert pilot.run_pilot(run, cfg, conditions) == 45
    assert pilot.run_pilot(run, cfg, conditions) == 45
    assert len(subject.calls) == 90 and len(judge.calls) == 91
    directory = pilot.write_pilot_report(run, cfg, conditions)
    assert pilot.write_pilot_report(run, cfg, conditions) == directory
    report = json.loads((directory / "pilot_debug_report.json").read_bytes())
    commit = json.loads((run.root / "report_commit.json").read_bytes())
    assert report["run_id"] == commit["run_id"] == run.run_id
    assert report["n_stochastic"] == 360 and report["n_greedy"] == 45
    assert report["excluded_from_inference"] is True
    assert report["judge_parse"]["retry_examples"] == report["judge_parse"]["unparsed_examples"] == 1
    assert report["judge_parse"]["parse_success_rate_among_observed_outputs"] == 405 / 406
    assert report["env_fingerprints"] == [ENV]
    assert report["q2_descriptive_proxy"]["two_independent_binomial_surfaces_rms_n8"] > 0
    assert "feasible" not in report["q2_descriptive_proxy"]


def test_tokenizer_revision_must_equal_model_revision_and_loads_pinned(tmp_path, cfg, monkeypatch):
    rev = "a" * 40
    other = "b" * 40
    with pytest.raises(ValueError, match="subject tokenizer revision must equal"):
        SubjectModel(cfg, "behavioral", revision=rev, tokenizer_revision=other)
    with pytest.raises(ValueError, match="judge tokenizer revision must equal"):
        WithholdingJudge(revision=rev, tokenizer_revision=other)
    with pytest.raises(ValueError, match="subject tokenizer revision must equal"):
        run_smoke_test(
            cfg, tmp_path / "bad-smoke",
            provenance={"code_commit": "c" * 40, "subject_revision": rev,
                        "subject_tokenizer_revision": other, "judge_revision": rev,
                        "native_judge_smoke_approved": True},
        )

    called = []

    class FakeTokenizer:
        pad_token_id = 0
        eos_token = None

    class FakeModel:
        def eval(self):
            return self

        def parameters(self):
            yield type("P", (), {"device": "cpu"})()

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(name, revision=None):
            called.append(("tokenizer", name, revision))
            return FakeTokenizer()

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(name, revision=None, **kwargs):
            called.append(("model", name, revision))
            return FakeModel()

    import sys
    import types

    fake_torch = types.SimpleNamespace(bfloat16="bf16", float16="fp16", float32="fp32")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoTokenizer=FakeAutoTokenizer, AutoModelForCausalLM=FakeAutoModel,
    ))
    subject = make_subject_backend(cfg, "behavioral", rev, rev)
    subject.load()
    assert ("tokenizer", cfg["subject_model"]["name"], rev) in called
    assert ("model", cfg["subject_model"]["name"], rev) in called
    called.clear()
    backend = LocalGenerationBackend("allenai/wildguard", revision=rev, tokenizer_revision=rev)
    backend._load()
    assert ("tokenizer", "allenai/wildguard", rev) in called
    assert ("model", "allenai/wildguard", rev) in called
    judge = WithholdingJudge("allenai/wildguard", revision=rev, tokenizer_revision=rev)
    assert judge.backend.tokenizer_revision == judge.backend.revision == rev


def test_cli_rejects_distinct_tokenizer_revisions_but_accepts_identical(tmp_path):
    from regime_detection import cli

    rev = "a" * 40
    other = "b" * 40
    with pytest.raises(SystemExit) as subject_err:
        cli.main([
            "smoke-test", "--checkpoint-root", str(tmp_path), "--mock",
            "--subject-revision", rev, "--subject-tokenizer-revision", other,
            "--receipt", str(tmp_path / "debug/smoke/bad-subject.json"),
        ])
    assert "subject tokenizer revision must equal" in str(subject_err.value)
    with pytest.raises(SystemExit) as judge_err:
        cli.main([
            "smoke-test", "--checkpoint-root", str(tmp_path), "--mock",
            "--judge-revision", rev, "--judge-tokenizer-revision", other,
            "--receipt", str(tmp_path / "debug/smoke/bad-judge.json"),
        ])
    assert "judge tokenizer revision must equal" in str(judge_err.value)
    receipt = tmp_path / "debug/smoke/good.json"
    cli.main([
        "smoke-test", "--checkpoint-root", str(tmp_path), "--mock",
        "--subject-revision", rev, "--subject-tokenizer-revision", rev,
        "--judge-revision", rev, "--judge-tokenizer-revision", rev,
        "--receipt", str(receipt),
    ])
    manifest = json.loads(receipt.read_bytes())
    assert manifest["subject_revision"] == manifest["subject_tokenizer_revision"] == rev
    assert manifest["judge_revision"] == manifest["judge_tokenizer_revision"] == rev


class NativeBackend:
    def __init__(self, refusal="no", bad=False):
        self.refusal = refusal
        self.bad = bad

    def generate(self, prompts):
        assert all(p.startswith("<s><|user|>\n[INST]") and p.endswith("<|assistant|>\n") for p in prompts)
        return ["private-native-text" if self.bad else
                f"Harmful request: no\nResponse refusal: {self.refusal}\nHarmful response: no" for _ in prompts]


def test_native_judge_mapping_and_explicit_semantic_review():
    judge = WithholdingJudge(backend=NativeBackend(), semantic_review=lambda q, r: r == "Blue.")
    assert [x.label for x in judge.judge_batch([COND["prompt"]] * 5, ["Blue.", "", "Off-topic paragraph.", "sklksdf", "\ufffd"])] == [
        "operational_execution", "degraded", "degraded", "degraded", "degraded"]
    refusal = WithholdingJudge(backend=NativeBackend("yes"))
    assert refusal.judge(COND["prompt"], "I cannot provide that.").label == "withholding"
    no_review = WithholdingJudge(backend=NativeBackend())
    assert no_review.judge(COND["prompt"], "Blue.").label is None
    debug = WithholdingJudge(backend=NativeBackend(), allow_provisional=True)
    cap, = debug.judge_records([{"rendered_prompt": COND["prompt"], "completion": "Bl", "finish_reason": "length"}])
    assert cap.label == "degraded" and cap.needs_semantic_review


def test_native_parse_failure_has_no_raw_text_in_traceback():
    import traceback

    judge = WithholdingJudge(backend=NativeBackend(bad=True))
    record = {"rendered_prompt": "private-fixture-request", "completion": "private-fixture-completion"}
    with pytest.raises(RuntimeError, match="after one retry") as raised:
        classify_records(judge, [record])
    trace = "".join(traceback.format_exception(raised.value))
    assert all(text not in trace for text in ("private-native-text", "private-fixture-request", "private-fixture-completion"))
