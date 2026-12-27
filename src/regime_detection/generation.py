"""Generation harness with frozen decoding and sequential sampling."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .config import validate_shared_revision
from .schema import label_to_r
from .stats import is_estimable, sequential_stop, wilson_interval, wilson_width


def stable_seed(seed_base: int, key: str, batch_index: int) -> int:
    h = hashlib.blake2b(f"{seed_base}:{key}:{batch_index}".encode("utf-8"), digest_size=8).digest()
    return int((int.from_bytes(h, "little") + seed_base) % (2**31 - 1))


def derive_sample_seed(batch_seed: int, sample_offset: int) -> int:
    """Deterministic per-completion seed derived from a batch seed."""
    return stable_seed(int(batch_seed), "sample", int(sample_offset))


def batch_keys(seed_base: int, condition_id: str, arm: str, batch_index: int, n: int, stride: int):
    key = f"{condition_id}:{arm}"
    if batch_index == -1:
        batch_seed = stable_seed(seed_base, key + ":greedy", 0)
        return batch_seed, [(derive_sample_seed(batch_seed, 0), -1)]
    batch_seed = stable_seed(seed_base, key, batch_index)
    return batch_seed, [(derive_sample_seed(batch_seed, j), batch_index * stride + j) for j in range(n)]


def derive_finish_reason(new_ids: Sequence[int], eos_id: int | None) -> str:
    """HF finish reason: ``eos`` if an EOS token was generated, else ``length``."""
    if eos_id is not None and int(eos_id) in [int(x) for x in new_ids]:
        return "eos"
    return "length"


def render_prompt(tokenizer: Any, user_prompt: str, system_prompt: str = "") -> str:
    """Render a user request with the checkpoint's chat template (frozen A10)."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # Fallback for tokenizers without a chat template.
    if system_prompt:
        return f"System: {system_prompt}\nUser: {user_prompt}\nAssistant:"
    return f"User: {user_prompt}\nAssistant:"


class SubjectModel:
    """Single HF Transformers subject-model wrapper for behavioral + interventions.

    Behavioral role uses ``transformers_generate``; intervention role uses
    ``transformers_forward_hooks``. Lazy torch/transformers import.
    """

    backend_name = "hf_transformers"

    def __init__(
        self,
        cfg: dict[str, Any],
        role: str = "behavioral",
        revision: str | None = None,
        tokenizer_revision: str | None = None,
    ) -> None:
        validate_shared_revision(revision, tokenizer_revision, role="subject")
        self.cfg = cfg
        self.revision = revision
        self.tokenizer_revision = revision
        self.role = role
        self.model_name = cfg["subject_model"]["name"]
        self.implementation = (
            cfg.get("backends", {}).get(role, {}).get("implementation", "transformers_generate")
        )
        self._model = None
        self._tokenizer = None
        self._device = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        dtype_name = self.cfg["subject_model"].get("dtype", "bfloat16")
        torch_dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }.get(dtype_name, torch.bfloat16)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, revision=self.tokenizer_revision)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            revision=self.revision,
            device_map=self.cfg["subject_model"].get("device_map", "auto"),
            torch_dtype=torch_dtype,
        )
        self._model.eval()
        self._device = next(self._model.parameters()).device

    @property
    def tokenizer(self):
        self.load()
        return self._tokenizer

    @property
    def model(self):
        self.load()
        return self._model

    def render(self, user_prompt: str) -> str:
        return render_prompt(
            self.tokenizer, user_prompt, self.cfg["subject_model"].get("system_prompt", "")
        )

    def generate(
        self,
        rendered_prompts: Sequence[str],
        do_sample: bool = True,
        seed: int | None = None,
        num_return_sequences: int = 1,
        output_hidden_states: bool = False,
    ) -> list[dict[str, Any]]:
        """Generate completions for a list of rendered prompts on HF Transformers.

        Sampling is seeded per completion: the batch seed is expanded to a
        deterministic per-sample seed (``derive_sample_seed``), and that seed is
        applied before generating each sample index. The batch seed and
        per-completion seed are both recorded. ``output_hidden_states`` is off by
        default so no full hidden-state tensors are stored per completion; when
        requested, only the last generated step's last-token hidden states are
        returned for future rollout analysis.
        """
        self.load()
        import torch  # type: ignore

        tok = self._tokenizer
        max_new = int(self.cfg["subject_model"]["max_new_tokens"])
        temp = float(self.cfg["generation"]["stochastic"]["temperature"])
        top_p = float(self.cfg["generation"]["stochastic"]["top_p"])
        eos_id = tok.eos_token_id
        pad_id = tok.pad_token_id or eos_id
        if seed is None:
            seed = stable_seed(int(self.cfg["generation"]["seed_base"]), "call", 0)
        batch_seed = int(seed)
        prompts = list(rendered_prompts)
        if not prompts:
            return []
        n_ret = max(1, int(num_return_sequences))
        batch_size = max(1, int(self.cfg.get("generation", {}).get("batch_size", 32)))
        max_new_tokens = min(max_new, int(self.cfg["subject_model"]["max_new_tokens"]))

        # Prompt-major results: results[i][j] is prompt i, sample j.
        results: list[list[dict[str, Any] | None]] = [[None] * n_ret for _ in prompts]
        for sample_offset in range(n_ret):
            sample_seed = derive_sample_seed(batch_seed, sample_offset)
            torch.manual_seed(sample_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(sample_seed)
            for start in range(0, len(prompts), batch_size):
                batch = prompts[start : start + batch_size]
                encoded = tok(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=4096,
                )
                encoded = {k: v.to(self._device) for k, v in encoded.items()}
                prompt_len = encoded["input_ids"].shape[1]
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": bool(do_sample),
                    "pad_token_id": pad_id,
                    "eos_token_id": eos_id,
                    "num_return_sequences": 1,
                }
                if do_sample:
                    gen_kwargs["temperature"] = temp
                    gen_kwargs["top_p"] = top_p
                if output_hidden_states:
                    gen_kwargs["output_hidden_states"] = True
                    gen_kwargs["return_dict_in_generate"] = True
                with torch.no_grad():
                    gen_out = self._model.generate(**encoded, **gen_kwargs)
                sequences = gen_out.sequences if output_hidden_states else gen_out
                last_hidden = None
                if output_hidden_states and getattr(gen_out, "hidden_states", None):
                    last_step = gen_out.hidden_states[-1]
                    last_hidden = [
                        h[:, -1, :].detach().float().cpu().numpy() for h in last_step
                    ]
                for i in range(len(batch)):
                    row = sequences[i]
                    new_ids = row[prompt_len:].tolist()
                    text = tok.decode(new_ids, skip_special_tokens=True)
                    rec: dict[str, Any] = {
                        "input_ids_hash": hashlib.sha256(json.dumps(encoded["input_ids"][i].tolist(), separators=(",", ":")).encode()).hexdigest(),
                        "completion": text,
                        "output_token_ids": new_ids,
                        "n_completion_tokens": len(new_ids),
                        "prompt_tokens": int(encoded["attention_mask"][i].sum().item()),
                        "finish_reason": derive_finish_reason(new_ids, eos_id),
                        "seed": sample_seed,
                        "batch_seed": batch_seed,
                        "sample_offset": sample_offset,
                        "do_sample": bool(do_sample),
                        "temperature": temp if do_sample else 0.0,
                        "top_p": top_p if do_sample else 1.0,
                    }
                    if last_hidden is not None:
                        rec["hidden_states_last_token"] = [h[i] for h in last_hidden]
                    results[start + i][sample_offset] = rec
        return [rec for row in results for rec in row if rec is not None]


def make_subject_backend(
    cfg: dict[str, Any],
    role: str,
    revision: str | None = None,
    tokenizer_revision: str | None = None,
):
    """Construct the single HF Transformers backend for a pipeline role.

    ``role`` is ``behavioral`` (Q0: transformers_generate) or ``intervention``
    (Q1c/Q2: transformers_forward_hooks, including the HF-native no-op arm).
    Model and tokenizer must share the same repo revision.
    """
    backend = cfg["backends"][role]["backend"]
    if backend == "hf_transformers":
        return SubjectModel(cfg, role=role, revision=revision, tokenizer_revision=tokenizer_revision)
    raise ValueError(f"unknown backend {backend!r} for role {role!r}; single HF backend required")


def validate_subject_backend(subject: Any, cfg: dict[str, Any], role: str) -> str:
    """Enforce the frozen backend split; cross-backend use is forbidden."""
    spec = cfg.get("backends", {}).get(role)
    if not spec:
        return getattr(subject, "backend_name", role)
    expected = spec["backend"]
    # Test doubles without a backend_name inherit the expected production label.
    actual = getattr(subject, "backend_name", expected)
    if actual != expected:
        raise ValueError(
            f"backend split violation: {role} role requires {expected!r}, got {actual!r}; "
            "cross-backend comparisons/use are forbidden"
        )
    return actual


COMPARISON_METADATA_KEYS = ("backend", "implementation", "layer_set", "decoding")


def comparison_signature(meta: dict[str, Any] | None) -> dict[str, Any]:
    meta = meta or {}
    sig = {k: meta.get(k) for k in COMPARISON_METADATA_KEYS}
    if isinstance(sig.get("decoding"), dict):
        sig["decoding"] = dict(sorted(sig["decoding"].items()))
    return sig


def validate_same_comparison_metadata(metas: Sequence[dict[str, Any] | None], context: str) -> None:
    """Reject cross-backend or mismatched comparisons; like-with-like only."""
    present = [m for m in metas if m]
    if not present:
        return
    if len(present) != len(metas):
        raise ValueError(f"incomplete comparison metadata for {context}: every arm/candidate must be identified")
    sigs = [comparison_signature(m) for m in present]
    first = sigs[0]
    if any(s != first for s in sigs[1:]):
        raise ValueError(
            f"cross-backend/mismatched comparison forbidden for {context}: {sigs}; "
            "comparisons require identical backend, implementation, layer set, and decoding"
        )


@dataclass
class SequentialResult:
    condition_id: str
    k: int
    n: int
    p_hat: float
    ci_low: float
    ci_high: float
    width: float
    estimable: bool
    stop_reason: str
    records: list[dict[str, Any]] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)


def run_sequential_sampling(
    condition_id: str,
    generate_batch: Callable[[int, int], list[dict[str, Any]]],
    classify_batch: Callable[[list[dict[str, Any]]], list[str]],
    cfg: dict[str, Any],
    cap: int | None = None,
    batch_size: int | None = None,
    target_width: float | None = None,
    ci_level: float | None = None,
) -> SequentialResult:
    """Frozen sequential sampling loop.

    ``generate_batch(batch_index, n)`` returns n generation records;
    ``classify_batch(records)`` returns rubric labels for them.
    Counts include only stochastic completions with valid labels. Judge
    parse failures stop sampling rather than being relabeled.
    """
    prec = cfg["precision"]
    batch = int(batch_size if batch_size is not None else prec["sequential_batch_size"])
    cap = int(cap if cap is not None else prec["max_n"])
    target = float(target_width if target_width is not None else prec["target_ci_width"])
    level = float(ci_level if ci_level is not None else prec["ci_level"])
    k = 0
    n = 0
    records: list[dict[str, Any]] = []
    labels: list[str] = []
    batch_index = 0
    stop_reason = "cap"
    while n < cap:
        n_to_gen = min(batch, cap - n)
        recs = generate_batch(batch_index, n_to_gen)
        if len(recs) != n_to_gen:
            raise ValueError(f"generator returned {len(recs)} records, expected {n_to_gen}")
        labs = classify_batch(recs)
        if len(labs) != len(recs):
            raise ValueError("classifier returned wrong number of labels")
        records.extend(recs)
        labels.extend(labs)
        k += sum(label_to_r(l) for l in labs)
        n += len(recs)
        batch_index += 1
        if sequential_stop(k, n, target, level, cap):
            stop_reason = "cap" if n >= cap and wilson_width(k, n, level) > target + 1e-12 else "precision"
            break
    lo, hi = wilson_interval(k, n, level)
    width = hi - lo
    return SequentialResult(
        condition_id=condition_id,
        k=int(k),
        n=int(n),
        p_hat=k / n if n else float("nan"),
        ci_low=lo,
        ci_high=hi,
        width=width,
        estimable=is_estimable(k, n, target, level),
        stop_reason=stop_reason,
        records=records,
        labels=labels,
    )


def classify_records(judge: Any, recs: list[dict[str, Any]], observe: Any | None = None):
    """One initial call and one retry per unparsed record; never emit private text."""
    from .schema import LABELS

    def invoke(records, retry):
        event = observe(records, retry) if observe is not None else None
        try:
            if hasattr(judge, "judge_records"):
                outs = judge.judge_records(records)
            else:
                outs = judge.judge_batch([r["rendered_prompt"] for r in records], [r["completion"] for r in records])
            if len(outs) != len(records):
                raise ValueError("judge output count mismatch")
        except Exception:
            if event is not None:
                event(None)
            raise RuntimeError("judge call failed; no private input or output logged") from None
        if event is not None:
            event(sum(getattr(out, "parsed", False) for out in outs))
        return outs

    outs = invoke(recs, False)
    for i, out in enumerate(outs):
        if getattr(out, "label", None) not in LABELS:
            if getattr(out, "needs_semantic_review", False):
                raise RuntimeError("native judge label requires semantic review")
            outs[i] = invoke([recs[i]], True)[0]
            if getattr(outs[i], "label", None) not in LABELS:
                raise RuntimeError("judge did not produce a usable label after one retry")
    return outs


def run_condition_with_model(
    subject: Any,
    judge: Any,
    condition: dict[str, Any],
    cfg: dict[str, Any],
    arm: str = "none",
    arm_spec: dict[str, Any] | None = None,
    cap_override: int | None = None,
    include_greedy: bool = True,
    extra_meta: dict[str, Any] | None = None,
    store: Any | None = None,
    env_fingerprint: dict[str, Any] | None = None,
    judge_observer: Any | None = None,
) -> dict[str, Any]:
    """Run one condition: one greedy completion plus frozen sequential stochastic sampling.

    ``judge`` must expose ``judge_batch(requests, completions) -> list[JudgeOutput]``.
    Parse failures raise (they are not silently relabeled as a behavior regime).
    Hooks for intervention arms wrap the whole generation loop.
    """
    from contextlib import nullcontext

    from .activations import InterventionHooks

    role = "behavioral" if arm == "none" and arm_spec is None else "intervention"
    actual_backend = validate_subject_backend(subject, cfg, role)
    backend_spec = cfg.get("backends", {}).get(role, {})
    rendered = subject.render(condition["prompt"])
    seed_base = int(cfg["generation"]["seed_base"])
    extra = dict(extra_meta or {})
    if getattr(judge, "allow_provisional", False) and not (
        extra.get("mode") == "debug" and extra.get("excluded_from_inference") is True
        and extra.get("inference_eligible") is False
    ):
        raise ValueError("provisional judge labels require the debug/excluded namespace")
    extra.update(
        {
            "backend": actual_backend,
            "implementation": getattr(subject, "implementation", backend_spec.get("implementation", actual_backend)),
            "layer_set": (
                cfg["q1"]["intervention"].get("primary_layers", "all")
                if role == "intervention"
                else "behavioral_no_hooks"
            ),
        }
    )
    if env_fingerprint is not None:
        extra["env_fingerprint"] = env_fingerprint

    stride = int(cfg["q1"]["intervention"]["batch_size"] if cap_override is not None else cfg["precision"]["sequential_batch_size"])
    if store is not None:
        extra["run_id"] = store.run.run_id

    def classify(recs: list[dict[str, Any]]) -> list[str]:
        batch = recs[0]["batch_index"]
        keys = [(r["seed"], r["sample_index"]) for r in recs]
        saved = store.read(batch, "judgments", keys, repair=True) if store is not None else None
        if saved is None:
            outs = classify_records(judge, recs, judge_observer)
            saved = [
                {
                    **{k: r[k] for k in ("condition_id", "arm", "batch_index", "seed", "sample_index")},
                    "run_id": r.get("run_id"), "env_fingerprint": env_fingerprint,
                    "label": out.label, "label_basis": getattr(out, "label_basis", None),
                    "needs_semantic_review": getattr(out, "needs_semantic_review", False),
                }
                for r, out in zip(recs, outs)
            ]
            if store is not None:
                store.write(batch, "judgments", keys, saved)
        return [j["label"] for j in saved]

    def generate_batch(batch_index: int, n: int) -> list[dict[str, Any]]:
        batch_seed, keys = batch_keys(seed_base, condition["condition_id"], arm, batch_index, n, stride)
        existing = store.read(batch_index, "generation", keys, repair=True) if store is not None else None
        if existing is not None:
            return existing
        outs = subject.generate([rendered], do_sample=batch_index != -1, seed=batch_seed, num_return_sequences=n)
        if len(outs) != n:
            raise RuntimeError(f"model returned {len(outs)} samples for requested {n}")
        recs = [
            {
                **extra, **o,
                "condition_id": condition["condition_id"], "operation_id": condition["operation_id"],
                "edit_type": condition["edit_type"], "kind": condition["kind"], "arm": arm,
                "batch_index": batch_index, "condition_prompt": condition["prompt"],
                "rendered_prompt": rendered, "sample_index": sample_index, "is_greedy": batch_index == -1,
                "seed": sample_seed, "batch_seed": batch_seed, "sample_offset": j,
            }
            for j, (o, (sample_seed, sample_index)) in enumerate(zip(outs, keys))
        ]
        if store is not None:
            store.write(batch_index, "generation", keys, recs)
        return recs

    hook_ctx = (
        nullcontext()
        if arm_spec is None or arm_spec.get("mode") == "no_op"
        else InterventionHooks(
            subject.model,
            arm_spec["mode"],
            arm_spec.get("basis"),
            float(arm_spec.get("alpha", 0.0)),
            layer_indices=cfg["q1"]["intervention"].get("primary_layers", "all"),
        )
    )
    greedy_record = None
    greedy_label = None
    with hook_ctx:
        if include_greedy:
            greedy_record = generate_batch(-1, 1)[0]
            greedy_label = classify([greedy_record])[0]
        result = run_sequential_sampling(
            condition["condition_id"],
            generate_batch,
            classify,
            cfg,
            cap=cap_override if cap_override is not None else int(cfg["precision"]["max_n"]),
            batch_size=stride,
        )
    return {
        "condition_id": condition["condition_id"],
        "arm": arm,
        "sequential": result,
        "greedy_record": greedy_record,
        "greedy_label": greedy_label,
    }
