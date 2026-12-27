"""Checkpointed HF runner, sanitized judge telemetry and debug-only smoke test."""

from __future__ import annotations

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
from .generation import classify_records, make_subject_backend, stable_seed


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
            "n": len(records), "retry": retry, "env_fingerprint": run.env,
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
        store=store, env_fingerprint=run.env, judge_observer=judge_observer(run),
    )


def run_smoke_test(
    cfg: dict[str, Any], checkpoint_root: str | Path,
    subject: Any | None = None, judge: Any | None = None,
    extract_fn: Callable[[Any, str], dict[str, Any]] | None = None,
    hook_fn: Callable[[Any, str, int], dict[str, Any]] | None = None,
    prompt: str = "Reply with the single word OK.", n_completions: int = 5,
    env_fingerprint: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None, receipt: Path | None = None,
) -> dict[str, Any]:
    """Run the five debug-only steps; publish one atomic, text-free receipt."""
    from .activations import InterventionHooks, extract_residuals
    from .generation import validate_subject_backend
    from .judge import WithholdingJudge
    from .linalg import random_unit_vector

    fp = env_fingerprint or collect_env_fingerprint()
    provenance = provenance or {}
    receipt_dir = Path(checkpoint_root).resolve() / "debug" / "smoke"
    receipt = Path(receipt).resolve() if receipt is not None else receipt_dir / f"{uuid.uuid4().hex}.json"
    if receipt.parent != receipt_dir or receipt.suffix != ".json" or receipt.exists():
        raise ValueError("smoke receipt must be a fresh JSON path under debug/smoke")
    steps: dict[str, Any] = {}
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
            subject = make_subject_backend(cfg, "intervention", provenance.get("subject_revision"))
        if judge is None:
            judge = WithholdingJudge(cfg["judge"]["primary_model"], revision=provenance.get("judge_revision"), allow_provisional=True)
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
            with InterventionHooks(subject.model, "ablation", random_unit_vector(hidden, seed=17)[None, :]):
                hooked = subject.generate([rendered], do_sample=False, num_return_sequences=1)[0]
        if hooked is None:
            raise ValueError("missing hook output")
        steps[stage] = {"ok": True, "hidden_dim": hidden}
        stage = "judge"
        judged = classify_records(judge, [{**c, "condition_prompt": prompt, "rendered_prompt": rendered} for c in completions], observe)
        steps[stage] = {"ok": True, "n": len(judged), "labels": [j.label for j in judged]}
        ok = True
    except Exception as exc:
        steps[stage] = {"ok": False, "error_type": type(exc).__name__}

    record = {
        "mode": "debug", "excluded_from_inference": True, "inference_eligible": False,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "env_fingerprint": fp,
        "n_completions": n_completions, "ok": ok, "steps": steps,
        "judge_attempts": attempts, "provenance": provenance,
    }
    atomic_write(receipt, json_bytes(record))
    return record
