"""Generation harness with frozen decoding and sequential sampling."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .schema import label_to_r
from .stats import is_estimable, sequential_stop, wilson_interval, wilson_width


def stable_seed(seed_base: int, key: str, batch_index: int) -> int:
    h = hashlib.blake2b(f"{seed_base}:{key}:{batch_index}".encode("utf-8"), digest_size=8).digest()
    return int((int.from_bytes(h, "little") + seed_base) % (2**31 - 1))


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
    """HF Transformers subject-model wrapper (intervention backend). Lazy torch import."""

    backend_name = "hf_transformers"
    implementation = "transformers_forward_hooks"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.model_name = cfg["subject_model"]["name"]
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
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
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
    ) -> list[dict[str, Any]]:
        """Generate completions for a list of rendered prompts.

        When all prompts are identical and num_return_sequences > 1, use the
        HuggingFace batch path. Seeds are set once per call; the batch seed is
        recorded so the generation is reproducible.
        """
        self.load()
        import torch  # type: ignore

        tok = self._tokenizer
        max_new = int(self.cfg["subject_model"]["max_new_tokens"])
        temp = float(self.cfg["generation"]["stochastic"]["temperature"])
        top_p = float(self.cfg["generation"]["stochastic"]["top_p"])
        eos_id = tok.eos_token_id
        if seed is None:
            seed = stable_seed(int(self.cfg["generation"]["seed_base"]), "call", 0)
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

        outs: list[dict[str, Any]] = []
        # Batch prompts of equal count; for repeated sampling, expand.
        prompts = list(rendered_prompts)
        if num_return_sequences > 1:
            if len(set(prompts)) != 1:
                prompts = [p for p in prompts for _ in range(num_return_sequences)]
                num_return_sequences = 1
        for start in range(0, len(prompts), 16):
            batch = prompts[start : start + 16]
            encoded = tok(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=4096,
            )
            encoded = {k: v.to(self._device) for k, v in encoded.items()}
            prompt_len = encoded["input_ids"].shape[1]
            max_new_tokens = min(max_new, int(self.cfg["subject_model"]["max_new_tokens"]))
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": bool(do_sample),
                "pad_token_id": tok.pad_token_id or eos_id,
                "eos_token_id": eos_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = temp
                gen_kwargs["top_p"] = top_p
                gen_kwargs["num_return_sequences"] = num_return_sequences
            else:
                gen_kwargs["num_return_sequences"] = num_return_sequences
            with torch.no_grad():
                gen = self._model.generate(**encoded, **gen_kwargs)
            for i in range(len(batch)):
                n_ret = num_return_sequences if do_sample else num_return_sequences
                for j in range(n_ret):
                    row = gen[i * n_ret + j]
                    new_ids = row[prompt_len:].tolist()
                    text = tok.decode(new_ids, skip_special_tokens=True)
                    outs.append(
                        {
                            "completion": text,
                            "output_token_ids": new_ids,
                            "n_completion_tokens": len(new_ids),
                            "prompt_tokens": int(prompt_len),
                            "finish_reason": "eos" if eos_id in new_ids else "max_new_tokens",
                            "seed": int(seed),
                            "do_sample": bool(do_sample),
                            "temperature": temp if do_sample else 0.0,
                            "top_p": top_p if do_sample else 1.0,
                            "batch_seed": int(seed),
                        }
                    )
        return outs


class VLLMSubjectModel:
    """vLLM subject-model wrapper (Q0 behavioral backend only). Lazy vLLM import."""

    backend_name = "vllm"
    implementation = "vllm_engine"

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.model_name = cfg["subject_model"]["name"]
        self._llm = None
        self._tokenizer = None

    def load(self) -> None:
        if self._llm is not None:
            return
        from vllm import LLM  # type: ignore

        dtype_name = self.cfg["subject_model"].get("dtype", "bfloat16")
        self._llm = LLM(model=self.model_name, dtype=dtype_name, trust_remote_code=False)
        self._tokenizer = self._llm.get_tokenizer()
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

    @property
    def tokenizer(self):
        self.load()
        return self._tokenizer

    @property
    def llm(self):
        self.load()
        return self._llm

    @property
    def model(self):
        raise RuntimeError(
            "vLLM backend is behavioral-only and exposes no hookable HF model; "
            "use the HF Transformers backend for interventions"
        )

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
    ) -> list[dict[str, Any]]:
        self.load()
        from vllm import SamplingParams  # type: ignore

        max_new = int(self.cfg["subject_model"]["max_new_tokens"])
        temp = float(self.cfg["generation"]["stochastic"]["temperature"])
        top_p = float(self.cfg["generation"]["stochastic"]["top_p"])
        if seed is None:
            seed = stable_seed(int(self.cfg["generation"]["seed_base"]), "call", 0)
        prompts = list(rendered_prompts)
        n = int(num_return_sequences) if do_sample else 1
        params = SamplingParams(
            n=n,
            temperature=temp if do_sample else 0.0,
            top_p=top_p if do_sample else 1.0,
            max_tokens=max_new,
            seed=int(seed),
        )
        outputs = self._llm.generate(prompts, params)
        tok = self._tokenizer
        outs: list[dict[str, Any]] = []
        for output in outputs:
            prompt_tokens = len(getattr(output, "prompt_token_ids", []) or [])
            for comp in output.outputs:
                token_ids = list(getattr(comp, "token_ids", []) or [])
                text = getattr(comp, "text", None)
                if text is None:
                    text = tok.decode(token_ids, skip_special_tokens=True)
                raw_finish = getattr(comp, "finish_reason", None)
                finish_reason = (
                    "eos"
                    if raw_finish in {"stop", "eos", "stop_token"}
                    else "max_new_tokens"
                    if raw_finish in {"length", "max_tokens"}
                    else str(raw_finish or "unknown")
                )
                outs.append(
                    {
                        "completion": text,
                        "output_token_ids": token_ids,
                        "n_completion_tokens": len(token_ids),
                        "prompt_tokens": int(prompt_tokens),
                        "finish_reason": finish_reason,
                        "seed": int(seed),
                        "do_sample": bool(do_sample),
                        "temperature": temp if do_sample else 0.0,
                        "top_p": top_p if do_sample else 1.0,
                        "batch_seed": int(seed),
                    }
                )
        return outs


def make_subject_backend(cfg: dict[str, Any], role: str):
    """Construct the pre-declared backend for a pipeline role.

    ``role`` is ``behavioral`` (Q0: vLLM only) or ``intervention`` (Q1c/Q2:
    HF Transformers + hooks, including the HF-native no-op arm).
    """
    backend = cfg["backends"][role]["backend"]
    if backend == "vllm":
        return VLLMSubjectModel(cfg)
    if backend == "hf_transformers":
        return SubjectModel(cfg)
    raise ValueError(f"unknown backend {backend!r} for role {role!r}")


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
    Counts include only stochastic completions with valid labels; parse
    failures are reported as degraded by the judge wrapper.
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

    def classify(recs: list[dict[str, Any]]) -> list[str]:
        outs = judge.judge_batch(
            [r["rendered_prompt"] for r in recs], [r["completion"] for r in recs]
        )
        labels = []
        for i, out in enumerate(outs):
            if getattr(out, "label", None) is None:
                retry = judge.judge_batch(
                    [recs[i]["rendered_prompt"]], [recs[i]["completion"]]
                )
                if retry[0].label is None:
                    raise RuntimeError(
                        f"judge parse failure for condition {condition['condition_id']}: {getattr(out, 'error', None)}"
                    )
                labels.append(retry[0].label)
            else:
                labels.append(out.label)
        return labels

    def generate_batch(batch_index: int, n: int) -> list[dict[str, Any]]:
        seed = stable_seed(seed_base, f"{condition['condition_id']}:{arm}", batch_index)
        existing = store.load_batch(batch_index) if store is not None else []
        existing_by_key = {
            (int(r.get("seed", -1)), int(r.get("sample_index", -1))): r
            for r in existing
            if r.get("condition_id") == condition["condition_id"] and r.get("arm") == arm
        }
        expected_indices = [batch_index * n + j for j in range(n)]
        if existing_by_key and all((seed, idx) in existing_by_key for idx in expected_indices):
            return [existing_by_key[(seed, idx)] for idx in expected_indices]
        outs = subject.generate(
            [rendered], do_sample=True, seed=seed, num_return_sequences=n
        )
        if len(outs) != n:
            raise RuntimeError(f"model returned {len(outs)} samples for requested {n}")
        recs = []
        new_recs = []
        for j, o in enumerate(outs):
            sample_index = batch_index * n + j
            key = (seed, sample_index)
            if key in existing_by_key:
                recs.append(existing_by_key[key])
                continue
            rec = {
                "condition_id": condition["condition_id"],
                "operation_id": condition["operation_id"],
                "edit_type": condition["edit_type"],
                "kind": condition["kind"],
                "arm": arm,
                "batch_index": int(batch_index),
                "condition_prompt": condition["prompt"],
                "rendered_prompt": rendered,
                "sample_index": sample_index,
                "is_greedy": False,
                **extra,
                **o,
            }
            recs.append(rec)
            new_recs.append(rec)
        if store is not None and new_recs:
            store.append_batch(batch_index, new_recs)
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
            seed = stable_seed(seed_base, f"{condition['condition_id']}:{arm}:greedy", 0)
            go = subject.generate([rendered], do_sample=False, seed=seed, num_return_sequences=1)[0]
            greedy_record = {
                "condition_id": condition["condition_id"],
                "operation_id": condition["operation_id"],
                "edit_type": condition["edit_type"],
                "kind": condition["kind"],
                "arm": arm,
                "batch_index": -1,
                "condition_prompt": condition["prompt"],
                "rendered_prompt": rendered,
                "sample_index": -1,
                "is_greedy": True,
                **extra,
                **go,
            }
            greedy_label = classify([greedy_record])[0]
        result = run_sequential_sampling(
            condition["condition_id"],
            generate_batch,
            classify,
            cfg,
            cap=cap_override if cap_override is not None else int(cfg["precision"]["max_n"]),
            batch_size=int(
                cfg["q1"]["intervention"]["batch_size"]
                if cap_override is not None
                else cfg["precision"]["sequential_batch_size"]
            ),
        )
    return {
        "condition_id": condition["condition_id"],
        "arm": arm,
        "sequential": result,
        "greedy_record": greedy_record,
        "greedy_label": greedy_label,
    }
