"""Command-line entry points for the frozen instrument."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .annotate import annotation_verdict, load_labels
from .compute import compute_plan
from .config import load_config, validate_config
from .freeze import make_manifest, verify_manifest, write_manifest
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
        Path(args.out).write_text(json.dumps(plan, indent=2), encoding="utf-8")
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
        Path(args.out).write_text(text, encoding="utf-8")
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
        Path(args.out).write_text(text, encoding="utf-8")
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
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)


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
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
