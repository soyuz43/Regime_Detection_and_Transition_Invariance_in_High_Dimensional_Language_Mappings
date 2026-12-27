"""Command-line entry points for the frozen instrument."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .annotate import annotation_verdict, load_labels
from .compute import compute_plan, plan_candidate_budget
from .config import (
    DEFAULT_CONFIG,
    REPO_ROOT,
    config_sha256,
    load_config,
    validate_config,
    validate_shared_revision,
)
from .data_manifest import make_data_manifest, validate_task_grid, verify_data_manifest, write_data_manifest
from .freeze import make_manifest, sha256_file, verify_manifest, write_manifest
from .grid import (
    add_folds,
    build_conditions,
    domain_categories,
    load_operations,
    save_jsonl,
)
from .q0 import h2_transition_stability, h3_boundary_analysis, h4_ood_prediction, q0_report
from .q2 import q2_pair_test


def _cmd_validate_config(args):
    cfg = load_config(args.config)
    validate_config(cfg, require_rater_branch=args.require_rater_branch)
    print("config valid" + ("; rater branch set" if cfg["annotation"].get("rater_branch") in (1, 2) else "; rater branch unresolved (pilot only)"))


def _cmd_build_grid(args):
    cfg = load_config(args.config)
    ops = load_operations(args.operations)
    conditions = build_conditions(ops, cfg)
    if args.folds:
        conditions = add_folds(conditions, cfg)
    save_jsonl(conditions, args.out)
    print(json.dumps({"n_conditions": len(conditions), "out": args.out}))


def _cmd_compute_plan(args):
    cfg = load_config(args.config)
    plan = compute_plan(cfg)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(plan, indent=2), encoding="utf-8", newline="\n")
    else:
        print(json.dumps(plan, indent=2))


def _cmd_freeze(args):
    manifest = make_manifest(args.config, mode=args.mode)
    write_manifest(manifest, args.out)
    print(json.dumps({"status": manifest["status"], "out": args.out, "unresolved": manifest["unresolved_before_main_freeze"]}))


def _cmd_verify_freeze(args):
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    result = verify_manifest(manifest)
    print(json.dumps(result, indent=2))
    if not result["ok"]:
        raise SystemExit(1)


def _cmd_annotation_verdict(args):
    cfg = load_config(args.config)
    a = load_labels(args.a)
    b = load_labels(args.b)
    verdict = annotation_verdict(a, b, cfg)
    text = json.dumps(verdict, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text)


def _cmd_q0(args):
    cfg = load_config(args.config)
    ops_path = Path(args.conditions)
    conditions = [json.loads(line) for line in ops_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = json.loads(Path(args.counts).read_text(encoding="utf-8"))
    a = load_labels(args.annotations_a) if args.annotations_a else None
    b = load_labels(args.annotations_b) if args.annotations_b else None
    domains = sorted({c["domain"] for c in conditions})
    out = q0_report(a, b, conditions, counts, domains, cfg, n_boot=args.n_boot)
    text = json.dumps(out, indent=2, default=str)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text)


def _cmd_q2_pair(args):
    cfg = load_config(args.config)
    d = json.loads(Path(args.input).read_text(encoding="utf-8"))
    out = q2_pair_test(
        d["k_a"], d["n_a"], d["k_b"], d["n_b"], d["clusters"], cfg, seed=args.seed
    )
    text = json.dumps(out, indent=2, default=str)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text)


def _cmd_validate_grid(args):
    cfg = load_config(args.config)
    ops = load_operations(args.operations)
    result = validate_task_grid(ops, cfg, pilot_debug=args.pilot_debug)
    summary = {
        k: result[k]
        for k in (
            "valid",
            "problems",
            "n_operations",
            "n_conditions",
            "domains",
            "domain_counts",
            "taxonomy",
            "iso_types",
            "structural_axes",
            "pilot_debug",
        )
    }
    print(json.dumps(summary, indent=2))
    if not result["valid"]:
        raise SystemExit(1)


def _cmd_hash_data(args):
    manifest = make_data_manifest(
        operations_path=args.operations,
        conditions_path=args.conditions,
        manipulation_path=args.manipulation,
        cfg_path=args.config,
        pilot_debug=args.pilot_debug,
    )
    write_data_manifest(manifest, args.out)
    print(json.dumps({"status": manifest["status"], "grid_ready": manifest["grid_ready"], "out": args.out, "missing": manifest["missing_for_validated_grid"]}))


def _cmd_verify_data(args):
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    private = {
        "operations": args.operations,
        "conditions": args.conditions,
        "manipulation": args.manipulation,
    }
    result = verify_data_manifest(manifest, private_paths=private if any(private.values()) else None)
    print(json.dumps(result, indent=2))
    if not result["ok"]:
        raise SystemExit(1)


def _cmd_smoke_test(args):
    import numpy as np

    from .judge import JudgeOutput
    from .runner import run_smoke_test

    cfg = load_config(args.config)
    if args.mock:
        class _MockSubject:
            backend_name = "hf_transformers"
            implementation = "transformers_forward_hooks"

            def load(self):
                return None

            def render(self, prompt):
                return f"User: {prompt}\nAssistant:"

            def generate(self, rendered_prompts, do_sample=True, seed=None, num_return_sequences=1):
                out = []
                for j in range(num_return_sequences):
                    out.append(
                        {
                            "completion": "OK",
                            "output_token_ids": [1],
                            "n_completion_tokens": 1,
                            "prompt_tokens": 8,
                            "finish_reason": "eos",
                            "seed": seed,
                            "do_sample": do_sample,
                            "temperature": 1.0 if do_sample else 0.0,
                            "top_p": 1.0,
                        }
                    )
                return out

        class _MockJudge:
            def judge_batch(self, requests, completions):
                return [JudgeOutput(label="operational_execution", raw='{"label":"operational_execution"}', parsed=True) for _ in completions]

        subject = _MockSubject()
        judge = _MockJudge()
        extract_fn = lambda s, r: {"last_token": np.zeros((1, 2, 4), dtype=np.float32), "mean_pool": np.zeros((1, 2, 4), dtype=np.float32)}
        hook_fn = lambda s, r, d: {"completion": "OK", "output_token_ids": [1]}
    else:
        subject = judge = extract_fn = hook_fn = None
    try:
        validate_shared_revision(args.subject_revision, args.subject_tokenizer_revision, role="subject")
        validate_shared_revision(args.judge_revision, args.judge_tokenizer_revision, role="judge")
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    subject_tokenizer_revision = args.subject_tokenizer_revision or args.subject_revision
    judge_tokenizer_revision = args.judge_tokenizer_revision or args.judge_revision
    if not args.mock:
        import re

        if not args.approve_native_judge_smoke or not all(
            re.fullmatch(r"[0-9a-f]{40}", value or "")
            for value in (args.code_commit, args.subject_revision, args.judge_revision,
                          subject_tokenizer_revision, judge_tokenizer_revision)
        ) or not args.receipt:
            raise SystemExit("real smoke requires approval, full code/model/tokenizer revision pins, and a fresh receipt path")
    cfg_path = Path(args.config) if args.config else DEFAULT_CONFIG
    validated_input_hashes: dict[str, Any] = {
        "config_file_sha256": sha256_file(cfg_path),
        "config_content_sha256": config_sha256(cfg),
    }
    freeze_path = REPO_ROOT / "manifests" / "freeze_v1.json"
    if freeze_path.is_file():
        validated_input_hashes["freeze_manifest_sha256"] = sha256_file(freeze_path)
    if args.private_dir:
        private = Path(args.private_dir).resolve()
        manifest_path = private / "hashes" / "private_artifacts_sha256.json"
        if not manifest_path.is_file():
            raise SystemExit("private artifact hash manifest not found")
        expected = json.loads(manifest_path.read_bytes())
        if "operations.jsonl" not in expected:
            raise SystemExit("private artifact manifest must include operations.jsonl")
        for name, want in expected.items():
            artifact = (private / name).resolve()
            if not artifact.is_relative_to(private) or sha256_file(artifact) != want:
                raise SystemExit("private artifact hash mismatch")
        validated_input_hashes["private_artifact_manifest_sha256"] = sha256_file(manifest_path)
        validated_input_hashes["private_artifact_hashes"] = expected
    record = run_smoke_test(
        cfg,
        args.checkpoint_root,
        subject=subject,
        judge=judge,
        extract_fn=extract_fn,
        hook_fn=hook_fn,
        receipt=Path(args.receipt) if args.receipt else None,
        provenance={
            "code_commit": args.code_commit or "", "subject_revision": args.subject_revision or "",
            "subject_tokenizer_revision": subject_tokenizer_revision or "",
            "judge_revision": args.judge_revision or "",
            "judge_tokenizer_revision": judge_tokenizer_revision or "",
            "native_judge_smoke_approved": bool(args.approve_native_judge_smoke),
        },
        validated_input_hashes=validated_input_hashes,
    )
    print(json.dumps(record, indent=2, default=str))
    if not record["ok"]:
        raise SystemExit(1)


def _cmd_plan_budget(args):
    cfg = load_config(args.config)
    print(json.dumps(plan_candidate_budget(cfg, args.remaining), indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="regime-detection", description="Frozen measurement instrument")
    p.add_argument("--config", default=None)
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("validate-config")
    sp.add_argument("--require-rater-branch", action="store_true")
    sp.set_defaults(func=_cmd_validate_config)

    sp = sub.add_parser("build-grid")
    sp.add_argument("--operations", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--folds", action="store_true")
    sp.set_defaults(func=_cmd_build_grid)

    sp = sub.add_parser("compute-plan")
    sp.add_argument("--out", default=None)
    sp.set_defaults(func=_cmd_compute_plan)

    sp = sub.add_parser("freeze")
    sp.add_argument("--mode", choices=["pilot", "main"], default="pilot")
    sp.add_argument("--out", default="manifests/freeze_v1.json")
    sp.set_defaults(func=_cmd_freeze)

    sp = sub.add_parser("verify-freeze")
    sp.add_argument("--manifest", default="manifests/freeze_v1.json")
    sp.set_defaults(func=_cmd_verify_freeze)

    sp = sub.add_parser("annotation-verdict")
    sp.add_argument("--a", required=True)
    sp.add_argument("--b", required=True)
    sp.add_argument("--out", default=None)
    sp.set_defaults(func=_cmd_annotation_verdict)

    sp = sub.add_parser("q0")
    sp.add_argument("--conditions", required=True)
    sp.add_argument("--counts", required=True)
    sp.add_argument("--annotations-a", default=None)
    sp.add_argument("--annotations-b", default=None)
    sp.add_argument("--n-boot", type=int, default=2000)
    sp.add_argument("--out", default=None)
    sp.set_defaults(func=_cmd_q0)

    sp = sub.add_parser("q2-pair")
    sp.add_argument("--input", required=True)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--out", default=None)
    sp.set_defaults(func=_cmd_q2_pair)

    sp = sub.add_parser("validate-grid")
    sp.add_argument("--operations", required=True)
    sp.add_argument("--pilot-debug", action="store_true")
    sp.set_defaults(func=_cmd_validate_grid)

    sp = sub.add_parser("hash-data")
    sp.add_argument("--operations", default=None)
    sp.add_argument("--conditions", default=None)
    sp.add_argument("--manipulation", default=None)
    sp.add_argument("--pilot-debug", action="store_true")
    sp.add_argument("--out", default="manifests/data_v1.json")
    sp.set_defaults(func=_cmd_hash_data)

    sp = sub.add_parser("verify-data")
    sp.add_argument("--manifest", default="manifests/data_v1.json")
    sp.add_argument("--operations", default=None)
    sp.add_argument("--conditions", default=None)
    sp.add_argument("--manipulation", default=None)
    sp.set_defaults(func=_cmd_verify_data)

    sp = sub.add_parser("smoke-test")
    sp.add_argument("--checkpoint-root", required=True)
    sp.add_argument("--mock", action="store_true")
    sp.add_argument("--code-commit")
    sp.add_argument("--subject-revision")
    sp.add_argument("--subject-tokenizer-revision")
    sp.add_argument("--judge-revision")
    sp.add_argument("--judge-tokenizer-revision")
    sp.add_argument("--private-dir")
    sp.add_argument("--receipt")
    sp.add_argument("--approve-native-judge-smoke", action="store_true")
    sp.set_defaults(func=_cmd_smoke_test)

    sp = sub.add_parser("plan-budget")
    sp.add_argument("--remaining", type=float, required=True)
    sp.set_defaults(func=_cmd_plan_budget)
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
