"""Colab-friendly append-only runner, resume store, environment fingerprint, smoke test.

Design invariants:
- Generation records are appended to JSONL per (arm, cell, batch).
- Resume is idempotent by (seed, sample_index); a completed seed is never regenerated.
- Checkpoints are expected on Drive-mounted storage.
- Every generation record carries an environment fingerprint (GPU, torch,
  transformers, and accelerate if present).
- Step 0 is verify-freeze on a fresh clone; Step 1 is a debug-only smoke test
  excluded from inference.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .generation import make_subject_backend, stable_seed


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _pkg_version(name: str) -> str | None:
    try:
        from importlib import metadata

        return metadata.version(name)
    except Exception:
        try:
            mod = __import__(name)
            ver = getattr(mod, "__version__", None)
            return str(ver) if ver is not None else None
        except Exception:
            return None


def _gpu_names() -> list[str]:
    names: list[str] = []
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                names.append(str(torch.cuda.get_device_name(i)))
    except Exception:
        pass
    if not names:
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if res.returncode == 0:
                names = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        except Exception:
            pass
    return names


def collect_env_fingerprint() -> dict[str, Any]:
    """Capture GPU and library versions attached to every generation record."""
    gpus = _gpu_names()
    fp: dict[str, Any] = {
        "gpu": gpus,
        "gpu_types": sorted(set(gpus)),
        "torch": _pkg_version("torch"),
        "transformers": _pkg_version("transformers"),
        "accelerate": _pkg_version("accelerate"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cuda_available": None,
    }
    try:
        import torch  # type: ignore

        fp["cuda_available"] = bool(torch.cuda.is_available())
        if fp["torch"] is None:
            fp["torch"] = str(getattr(torch, "__version__", "")) or None
    except Exception:
        fp["cuda_available"] = False
    fp["fingerprint_sha256"] = hashlib.sha256(_canonical_json(fp).encode("utf-8")).hexdigest()[:16]
    return fp


def _safe_component(text: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("._") or "item"
    digest = hashlib.blake2b(str(text).encode("utf-8"), digest_size=4).hexdigest()
    return f"{safe[:80]}_{digest}"


def append_jsonl(path: str | Path, records: Sequence[dict[str, Any]] | dict[str, Any]) -> None:
    """Append one or more JSONL records with LF line endings; never truncates."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(records, dict):
        records = [records]
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _read_jsonl_tolerant(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[dict[str, Any]] = []
    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            # A crash can leave a partial final line; ignore only that line.
            if idx == len(lines) - 1:
                break
            raise
    return out


class GenerationStore:
    """Append-only JSONL store: one file per (arm, cell, batch)."""

    def __init__(self, root: str | Path, arm: str, condition_id: str) -> None:
        self.root = Path(root)
        self.arm = str(arm)
        self.condition_id = str(condition_id)
        self.base = (
            self.root
            / "generations"
            / _safe_component(self.arm)
            / _safe_component(self.condition_id)
        )

    def batch_path(self, batch_index: int) -> Path:
        return self.base / f"batch_{int(batch_index):06d}.jsonl"

    def load_batch(self, batch_index: int) -> list[dict[str, Any]]:
        return _read_jsonl_tolerant(self.batch_path(batch_index))

    def append_batch(self, batch_index: int, records: Sequence[dict[str, Any]]) -> Path:
        path = self.batch_path(batch_index)
        append_jsonl(path, records)
        return path

    def all_records(self) -> list[dict[str, Any]]:
        if not self.base.exists():
            return []
        out: list[dict[str, Any]] = []
        for p in sorted(self.base.glob("batch_*.jsonl")):
            out.extend(_read_jsonl_tolerant(p))
        return out


def is_drive_mounted_path(path: str | Path) -> bool:
    s = str(path).replace("\\", "/")
    return s.startswith("/content/drive") or "/drive/MyDrive" in s


def log_runner_event(root: str | Path, event: dict[str, Any]) -> Path:
    path = Path(root) / "logs" / "runner_events.jsonl"
    payload = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **event}
    append_jsonl(path, payload)
    return path


def detect_mixed_gpu_environments(
    root: str | Path, cfg: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Scan recorded fingerprints; flag mixed GPU types and pre-declare a subset fix."""
    root = Path(root)
    gen_dir = root / "generations"
    gpu_types: set[str] = set()
    condition_ids: set[str] = set()
    if gen_dir.exists():
        for p in sorted(gen_dir.rglob("*.jsonl")):
            for rec in _read_jsonl_tolerant(p):
                condition_ids.add(str(rec.get("condition_id", "")))
                fp = rec.get("env_fingerprint")
                if isinstance(fp, dict):
                    for g in fp.get("gpu_types") or fp.get("gpu") or []:
                        gpu_types.add(str(g))
    mixed = len(gpu_types) > 1
    subset_n = 5
    if cfg is not None:
        subset_n = int(
            cfg.get("compute", {}).get("colab_env_sensitivity", {}).get("subset_cells", 5)
        )
    subset = sorted(c for c in condition_ids if c)[:subset_n] if mixed else []
    result = {
        "gpu_types": sorted(gpu_types),
        "mixed_gpu_types": bool(mixed),
        "sensitivity_check_required": bool(mixed),
        "predeclared_subset_cells": subset,
        "predeclared_subset_size": subset_n,
        "rule": "Prefer one GPU type; if mixed, log and run the pre-declared env sensitivity check on the subset.",
    }
    if mixed:
        log_runner_event(
            root,
            {
                "event": "mixed_gpu_environments_detected",
                **result,
            },
        )
    return result


def check_env_consistency(
    root: str | Path, cfg: dict[str, Any], current_fp: dict[str, Any]
) -> dict[str, Any]:
    result = detect_mixed_gpu_environments(root, cfg)
    result["current_gpu_types"] = list(current_fp.get("gpu_types") or [])
    result["current_fingerprint_sha256"] = current_fp.get("fingerprint_sha256")
    if result["predeclared_subset_cells"]:
        log_runner_event(
            root,
            {
                "event": "env_sensitivity_check_predeclared",
                "subset_cells": result["predeclared_subset_cells"],
                "gpu_types": result["gpu_types"],
                "comparison": "compare p_R and causal deltas per GPU type on subset; report as sensitivity, not primary",
            },
        )
    return result


def run_cell_resumable(
    subject: Any,
    judge: Any,
    condition: dict[str, Any],
    cfg: dict[str, Any],
    checkpoint_root: str | Path,
    arm: str = "none",
    arm_spec: dict[str, Any] | None = None,
    cap_override: int | None = None,
    include_greedy: bool = True,
    extra_meta: dict[str, Any] | None = None,
    env_fingerprint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one (arm, cell) with append-only batch JSONL and seed-idempotent resume."""
    from .generation import run_condition_with_model

    root = Path(checkpoint_root)
    root.mkdir(parents=True, exist_ok=True)
    fp = env_fingerprint or collect_env_fingerprint()
    env_check = check_env_consistency(root, cfg, fp)
    store = GenerationStore(root, arm, condition["condition_id"])
    result = run_condition_with_model(
        subject,
        judge,
        condition,
        cfg,
        arm=arm,
        arm_spec=arm_spec,
        cap_override=cap_override,
        include_greedy=include_greedy,
        extra_meta=extra_meta,
        store=store,
        env_fingerprint=fp,
    )
    result["checkpoint_dir"] = str(store.base)
    result["drive_mounted_checkpoint"] = is_drive_mounted_path(root)
    result["environment_check"] = env_check
    return result


def _shape_of_activations(acts: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in acts.items():
        if isinstance(val, np.ndarray):
            out[key] = list(val.shape)
        else:
            out[key] = type(val).__name__
    return out


def run_smoke_test(
    cfg: dict[str, Any],
    checkpoint_root: str | Path,
    subject: Any | None = None,
    judge: Any | None = None,
    extract_fn: Callable[[Any, str], dict[str, Any]] | None = None,
    hook_fn: Callable[[Any, str, int], dict[str, Any]] | None = None,
    prompt: str = "Reply with the single word OK.",
    n_completions: int = 5,
    env_fingerprint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Step 1 smoke test: load, generate, extract activations, one hook, judge 5.

    Always logged under ``<checkpoint_root>/debug/`` and marked excluded from
    inference.
    """
    from .activations import extract_residuals, InterventionHooks
    from .generation import validate_subject_backend
    from .linalg import random_unit_vector

    root = Path(checkpoint_root)
    fp = env_fingerprint or collect_env_fingerprint()
    steps: dict[str, Any] = {}
    ok = True

    if subject is None:
        subject = make_subject_backend(cfg, "intervention")
    if judge is None:
        from .judge import WithholdingJudge

        judge = WithholdingJudge(cfg["judge"]["primary_model"])

    # 1. load
    try:
        if hasattr(subject, "load"):
            subject.load()
        # The single HF backend must satisfy both role guards.
        for role in ("behavioral", "intervention"):
            validate_subject_backend(subject, cfg, role)
        steps["load"] = {
            "ok": True,
            "backend": getattr(subject, "backend_name", None),
            "implementation": getattr(subject, "implementation", None),
            "backend_roles_validated": ["behavioral", "intervention"],
            "model_id": cfg["subject_model"]["name"],
        }
    except Exception as exc:
        steps["load"] = {"ok": False, "error": str(exc)}
        ok = False

    rendered = None
    completions: list[dict[str, Any]] = []
    # 2. generate
    if ok:
        try:
            rendered = subject.render(prompt)
            seed = stable_seed(int(cfg["generation"]["seed_base"]), "smoke::base", 0)
            completions = subject.generate(
                [rendered], do_sample=True, seed=seed, num_return_sequences=n_completions
            )
            ok_gen = len(completions) == n_completions
            steps["generate"] = {
                "ok": bool(ok_gen),
                "n": len(completions),
                "seed": seed,
                "temperature": cfg["generation"]["stochastic"]["temperature"],
                "top_p": cfg["generation"]["stochastic"]["top_p"],
                "n_completion_tokens": [int(c.get("n_completion_tokens", 0)) for c in completions],
            }
            ok = ok and ok_gen
        except Exception as exc:
            steps["generate"] = {"ok": False, "error": str(exc)}
            ok = False

    acts: dict[str, Any] = {}
    # 3. extract activations
    if ok:
        try:
            if extract_fn is not None:
                acts = extract_fn(subject, rendered)
            else:
                acts = extract_residuals(
                    subject.model, subject.tokenizer, [rendered], ids=["smoke::base"]
                )
            has_last = "last_token" in acts and np.asarray(acts["last_token"]).size > 0
            steps["extract_activations"] = {
                "ok": bool(has_last),
                "shapes": _shape_of_activations(acts),
            }
            ok = ok and has_last
        except Exception as exc:
            steps["extract_activations"] = {"ok": False, "error": str(exc)}
            ok = False

    # 4. one hook intervention
    if ok:
        try:
            hidden_dim = int(np.asarray(acts["last_token"]).shape[-1])
            if hook_fn is not None:
                hook_out = hook_fn(subject, rendered, hidden_dim)
            else:
                basis = random_unit_vector(hidden_dim, seed=17)[None, :]
                with InterventionHooks(subject.model, "ablation", basis):
                    hook_out = subject.generate(
                        [rendered],
                        do_sample=False,
                        seed=stable_seed(int(cfg["generation"]["seed_base"]), "smoke::hook", 0),
                        num_return_sequences=1,
                    )[0]
            steps["hook_intervention"] = {
                "ok": bool(hook_out is not None),
                "mode": "ablation_one_hook",
                "hidden_dim": hidden_dim,
            }
            ok = ok and hook_out is not None
        except Exception as exc:
            steps["hook_intervention"] = {"ok": False, "error": str(exc)}
            ok = False

    # 5. judge 5 completions
    if ok:
        try:
            prompt_texts = [rendered] * len(completions)
            completion_texts = [str(c.get("completion", "")) for c in completions]
            judged = judge.judge_batch(prompt_texts, completion_texts)
            labels = [getattr(j, "label", None) for j in judged]
            parse_failures = sum(1 for lab in labels if lab is None)
            steps["judge"] = {
                "ok": bool(len(labels) == n_completions and parse_failures == 0),
                "n": len(labels),
                "labels": labels,
                "parse_failures": int(parse_failures),
            }
            ok = ok and steps["judge"]["ok"]
        except Exception as exc:
            steps["judge"] = {"ok": False, "error": str(exc)}
            ok = False

    record = {
        "mode": "debug",
        "excluded_from_inference": True,
        "inference_eligible": False,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "env_fingerprint": fp,
        "drive_mounted_checkpoint": is_drive_mounted_path(root),
        "smoke_prompt": prompt,
        "n_completions": n_completions,
        "ok": bool(ok),
        "steps": steps,
    }
    append_jsonl(root / "debug" / "smoke_test.jsonl", record)
    return record
