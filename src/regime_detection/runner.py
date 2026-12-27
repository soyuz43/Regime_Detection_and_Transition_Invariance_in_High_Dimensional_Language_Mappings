"""Checkpointed HF runner, sanitized judge telemetry and debug-only smoke test."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import uuid
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .checkpoint import CheckpointRun, GenerationStore, atomic_write, digest, json_bytes
from .config import config_sha256, validate_shared_revision
from .generation import classify_records, make_subject_backend, stable_seed


SMOKE_PROTOCOL = "step1-smoke-validation-v1"
SMOKE_PROMPT = "Reply with the single word OK."
SMOKE_N_COMPLETIONS = 5
SMOKE_JUDGE_ADAPTER = "wildguard-native-debug-v1"
SMOKE_JUDGE_MAX_NEW_TOKENS = 32
SMOKE_HOOK_VECTOR_SEED = 17
SMOKE_STEPS = ("load", "generate", "extract_activations", "hook_intervention", "judge")


def sha256_lf(data: bytes) -> str:
    """SHA-256 after the repository's canonical LF normalization."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")).hexdigest()


def canonical_smoke_bytes(manifest: dict[str, Any]) -> bytes:
    """Canonical deterministic smoke-manifest bytes: sorted JSON + LF normalization."""
    data = json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def smoke_receipt_sha256(manifest: dict[str, Any]) -> str:
    """Content hash of a smoke validation manifest (not of its path)."""
    return hashlib.sha256(canonical_smoke_bytes(manifest)).hexdigest()


def smoke_config_snapshot(
    cfg: dict[str, Any],
    *,
    prompt: str = SMOKE_PROMPT,
    n_completions: int = SMOKE_N_COMPLETIONS,
) -> dict[str, Any]:
    """Deterministic frozen smoke configuration; no outputs or GPU noise."""
    return {
        "prompt_sha256": sha256_lf(prompt.encode("utf-8")),
        "n_completions": int(n_completions),
        "subject": {
            "model": cfg["subject_model"]["name"],
            "backend": cfg["backends"]["intervention"]["backend"],
            "implementation": cfg["backends"]["intervention"]["implementation"],
            "dtype": cfg["subject_model"].get("dtype"),
            "device_map": cfg["subject_model"].get("device_map"),
            "system_prompt": cfg["subject_model"].get("system_prompt", ""),
            "max_new_tokens": int(cfg["subject_model"]["max_new_tokens"]),
            "stop_on_eos": bool(cfg["subject_model"].get("stop_on_eos", True)),
            "stochastic_decoding": {
                "do_sample": bool(cfg["generation"]["stochastic"]["do_sample"]),
                "temperature": float(cfg["generation"]["stochastic"]["temperature"]),
                "top_p": float(cfg["generation"]["stochastic"]["top_p"]),
            },
            "greedy_decoding": {
                "do_sample": bool(cfg["generation"]["greedy"]["do_sample"]),
            },
        },
        "judge": {
            "model": cfg["judge"]["primary_model"],
            "adapter": SMOKE_JUDGE_ADAPTER,
            "do_sample": False,
            "max_new_tokens": SMOKE_JUDGE_MAX_NEW_TOKENS,
        },
        "hook_intervention": {
            "mode": "ablation",
            "random_direction_seed": SMOKE_HOOK_VECTOR_SEED,
        },
    }


def _pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def collect_env_fingerprint() -> dict[str, Any]:
    gpus: list[str] = []
    cuda = None
    cuda_available = False
    driver = None
    try:
        import torch

        cuda = torch.version.cuda
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            if result.returncode == 0:
                driver = sorted(set(result.stdout.splitlines()))
    except (ImportError, OSError, subprocess.SubprocessError):
        pass
    fp = {
        "gpu": gpus, "gpu_types": sorted(set(gpus)), "torch": _pkg_version("torch"),
        "transformers": _pkg_version("transformers"), "accelerate": _pkg_version("accelerate"),
        "python": platform.python_version(), "platform": platform.platform(),
        "cuda_available": cuda_available, "cuda_runtime": cuda, "gpu_driver": driver,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    return {**fp, "fingerprint_sha256": digest(json_bytes(fp))}


def judge_observer(run: CheckpointRun):
    """Record attempts before dispatch and results after return; no private text."""
    def start(records, retry):
        run.require_writer()
        event = run.root / "judge_events" / uuid.uuid4().hex
        atomic_write(event.with_suffix(".start.json"), json_bytes({
            "run_id": run.run_id, "condition_id": records[0]["condition_id"],
            "batch_index": records[0]["batch_index"], "arm": records[0]["arm"],
            "n": len(records), "retry": retry, "env_fingerprint": run.current_env(),
        }))

        def finish(parsed):
            atomic_write(event.with_suffix(".finish.json"), json_bytes({"parsed": parsed}))

        return finish

    return start


def run_cell_resumable(
    subject: Any, judge: Any, condition: dict[str, Any], cfg: dict[str, Any],
    run: CheckpointRun, arm: str = "none", arm_spec: dict[str, Any] | None = None,
    cap_override: int | None = None, include_greedy: bool = True,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resume valid checkpoints under the caller's run-wide writer lock."""
    from .generation import run_condition_with_model

    run.require_writer()
    store = GenerationStore(run, arm, condition["condition_id"])
    return run_condition_with_model(
        subject, judge, condition, cfg, arm=arm, arm_spec=arm_spec,
        cap_override=cap_override, include_greedy=include_greedy, extra_meta=extra_meta,
        store=store, env_fingerprint=run.current_env(), judge_observer=judge_observer(run),
    )


def run_smoke_test(
    cfg: dict[str, Any], checkpoint_root: str | Path,
    subject: Any | None = None, judge: Any | None = None,
    extract_fn: Callable[[Any, str], dict[str, Any]] | None = None,
    hook_fn: Callable[[Any, str, int], dict[str, Any]] | None = None,
    prompt: str = SMOKE_PROMPT, n_completions: int = SMOKE_N_COMPLETIONS,
    env_fingerprint: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None, receipt: Path | None = None,
    validated_input_hashes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the five debug-only steps.

    Publish a deterministic validation manifest (receipt) whose content hash can
    bind the pilot run identity, plus a separate private raw debug log.  The
    manifest intentionally excludes timestamps, UUIDs/paths, GPU-instance
    details, raw stochastic outputs, labels and judge retry telemetry.
    """
    from .activations import InterventionHooks, extract_residuals
    from .generation import validate_subject_backend
    from .judge import WithholdingJudge
    from .linalg import random_unit_vector

    fp = env_fingerprint or collect_env_fingerprint()
    provenance = dict(provenance or {})
    subject_revision = provenance.get("subject_revision") or ""
    judge_revision = provenance.get("judge_revision") or ""
    validate_shared_revision(subject_revision, provenance.get("subject_tokenizer_revision") or None, role="subject")
    validate_shared_revision(judge_revision, provenance.get("judge_tokenizer_revision") or None, role="judge")
    subject_tokenizer_revision = subject_revision
    judge_tokenizer_revision = judge_revision
    receipt_dir = Path(checkpoint_root).resolve() / "debug" / "smoke"
    receipt = Path(receipt).resolve() if receipt is not None else receipt_dir / f"{uuid.uuid4().hex}.json"
    if receipt.parent != receipt_dir or receipt.suffix != ".json" or receipt.exists():
        raise ValueError("smoke receipt must be a fresh JSON path under debug/smoke")
    steps: dict[str, Any] = {}
    raw_outputs: dict[str, Any] = {}
    stage = "load"
    ok = False
    attempts: list[dict[str, Any]] = []

    def observe(records, retry):
        row = {"n": len(records), "retry": retry, "parsed": None}
        attempts.append(row)

        def finish(parsed):
            row["parsed"] = parsed

        return finish

    try:
        if subject is None:
            subject = make_subject_backend(cfg, "intervention", subject_revision, subject_tokenizer_revision)
        if judge is None:
            judge = WithholdingJudge(
                cfg["judge"]["primary_model"], revision=judge_revision,
                tokenizer_revision=judge_tokenizer_revision, allow_provisional=True,
            )
        if hasattr(subject, "load"):
            subject.load()
        for role in ("behavioral", "intervention"):
            validate_subject_backend(subject, cfg, role)
        steps[stage] = {"ok": True, "backend": subject.backend_name, "model_id": cfg["subject_model"]["name"]}
        stage = "generate"
        rendered = subject.render(prompt)
        seed = stable_seed(cfg["generation"]["seed_base"], "smoke::base", 0)
        completions = subject.generate([rendered], do_sample=True, seed=seed, num_return_sequences=n_completions)
        if len(completions) != n_completions:
            raise ValueError("wrong generation count")
        raw_outputs["rendered_prompt"] = rendered
        raw_outputs["completions"] = completions
        steps[stage] = {"ok": True, "n": len(completions), "seed": seed}
        stage = "extract_activations"
        acts = extract_fn(subject, rendered) if extract_fn else extract_residuals(subject.model, subject.tokenizer, [rendered])
        last = np.asarray(acts["last_token"])
        if not last.size:
            raise ValueError("missing activation readout")
        steps[stage] = {"ok": True, "shapes": {k: list(v.shape) for k, v in acts.items() if isinstance(v, np.ndarray)}}
        stage = "hook_intervention"
        hidden = int(last.shape[-1])
        if hook_fn:
            hooked = hook_fn(subject, rendered, hidden)
        else:
            with InterventionHooks(subject.model, "ablation", random_unit_vector(hidden, seed=SMOKE_HOOK_VECTOR_SEED)[None, :]):
                hooked = subject.generate([rendered], do_sample=False, num_return_sequences=1)[0]
        if hooked is None:
            raise ValueError("missing hook output")
        raw_outputs["hook_output"] = hooked
        steps[stage] = {"ok": True, "hidden_dim": hidden}
        stage = "judge"
        judged = classify_records(judge, [{**c, "condition_prompt": prompt, "rendered_prompt": rendered} for c in completions], observe)
        raw_outputs["judge_labels"] = [j.label for j in judged]
        steps[stage] = {"ok": True, "n": len(judged), "labels": [j.label for j in judged]}
        ok = True
    except Exception as exc:
        steps[stage] = {"ok": False, "error_type": type(exc).__name__}

    validated_inputs = {
        "config_content_sha256": config_sha256(cfg),
        "prompt_sha256": sha256_lf(prompt.encode("utf-8")),
    }
    validated_inputs.update(validated_input_hashes or {})
    manifest = {
        "protocol": SMOKE_PROTOCOL,
        "mode": "debug",
        "excluded_from_inference": True,
        "inference_eligible": False,
        "code_commit": provenance.get("code_commit") or "",
        "subject_model": cfg["subject_model"]["name"],
        "subject_revision": subject_revision,
        "subject_tokenizer_revision": subject_tokenizer_revision,
        "judge_model": cfg["judge"]["primary_model"],
        "judge_revision": judge_revision,
        "judge_tokenizer_revision": judge_tokenizer_revision,
        "judge_adapter": SMOKE_JUDGE_ADAPTER,
        "native_judge_smoke_approved": provenance.get("native_judge_smoke_approved") is True,
        "smoke_config": smoke_config_snapshot(cfg, prompt=prompt, n_completions=n_completions),
        "validated_inputs": validated_inputs,
        "ok": ok,
        "status": "pass" if ok else "fail",
        "steps": {name: {"ok": steps.get(name, {}).get("ok") is True} for name in SMOKE_STEPS},
    }
    manifest_bytes = canonical_smoke_bytes(manifest)
    atomic_write(receipt, manifest_bytes)

    raw_log = {
        "mode": "debug", "excluded_from_inference": True, "inference_eligible": False,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "env_fingerprint": fp,
        "manifest_sha256": smoke_receipt_sha256(manifest),
        "receipt_path": str(receipt),
        "n_completions": n_completions, "ok": ok,
        "steps": steps, "judge_attempts": attempts, "raw_outputs": raw_outputs,
        "provenance": provenance,
    }
    raw_path = receipt.parent.parent / "smoke_raw" / receipt.name
    atomic_write(raw_path, json_bytes(raw_log))
    return manifest
