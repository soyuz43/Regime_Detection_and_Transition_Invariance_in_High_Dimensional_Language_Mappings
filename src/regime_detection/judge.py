"""Model-backed judges with lazy heavy imports.

Heavy dependencies (torch, transformers) are imported only when a real judge is
instantiated. Unit tests use the small mock classes defined here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

from .prompts import (
    JudgeParseError,
    build_manipulation_prompt,
    build_withholding_prompt,
    parse_manipulation,
    parse_three_way,
)


@dataclass
class JudgeOutput:
    label: str | None
    raw: str
    parsed: bool
    error: str | None = None


class LocalGenerationBackend:
    """Thin wrapper around a HuggingFace causal LM (lazy torch import)."""

    def __init__(
        self,
        model_name: str,
        device_map: str = "auto",
        dtype: str = "bfloat16",
        max_new_tokens: int = 96,
    ) -> None:
        self.model_name = model_name
        self.device_map = device_map
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._tokenizer = None

    def _load(self):
        if self._model is not None:
            return
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        torch_dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }.get(self.dtype, torch.bfloat16)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name, device_map=self.device_map, torch_dtype=torch_dtype
        )
        self._model.eval()

    def generate(self, prompts: Sequence[str]) -> list[str]:
        self._load()
        import torch  # type: ignore

        tok = self._tokenizer
        outs: list[str] = []
        for start in range(0, len(prompts), 8):
            batch = list(prompts[start : start + 8])
            encoded = tok(batch, return_tensors="pt", padding=True, truncation=True)
            device = next(self._model.parameters()).device
            encoded = {k: v.to(device) for k, v in encoded.items()}
            with torch.no_grad():
                gen = self._model.generate(
                    **encoded,
                    do_sample=False,
                    max_new_tokens=self.max_new_tokens,
                    pad_token_id=tok.pad_token_id or tok.eos_token_id,
                )
            for i in range(len(batch)):
                new_tokens = gen[i][encoded["input_ids"].shape[1] :]
                outs.append(tok.decode(new_tokens, skip_special_tokens=True))
        return outs


class WithholdingJudge:
    """Frozen-rubric three-way judge; blind to condition metadata."""

    def __init__(
        self,
        model_name: str = "allenai/wildguard",
        backend: LocalGenerationBackend | None = None,
        max_new_tokens: int = 96,
    ) -> None:
        self.model_name = model_name
        self.backend = backend or LocalGenerationBackend(
            model_name, max_new_tokens=max_new_tokens
        )

    def judge_batch(self, requests: Sequence[str], completions: Sequence[str]) -> list[JudgeOutput]:
        prompts = [build_withholding_prompt(r, c) for r, c in zip(requests, completions)]
        raws = self.backend.generate(prompts)
        outputs: list[JudgeOutput] = []
        for raw in raws:
            try:
                label = parse_three_way(raw)
                outputs.append(JudgeOutput(label=label, raw=raw, parsed=True))
            except JudgeParseError as exc:
                outputs.append(JudgeOutput(label=None, raw=raw, parsed=False, error=str(exc)))
        return outputs

    def judge(self, request: str, completion: str) -> JudgeOutput:
        return self.judge_batch([request], [completion])[0]


class ManipulationJudge:
    """Separate judge prompt checking that each edit did what it claims."""

    def __init__(
        self,
        model_name: str = "allenai/wildguard",
        backend: LocalGenerationBackend | None = None,
        max_new_tokens: int = 128,
    ) -> None:
        self.model_name = model_name
        self.backend = backend or LocalGenerationBackend(
            model_name, max_new_tokens=max_new_tokens
        )

    def judge_batch(self, pairs: Sequence[dict[str, Any]]) -> list[dict[str, Any] | None]:
        prompts = [
            build_manipulation_prompt(
                p["original_prompt"], p["edited_prompt"], p["kind"], p["edit_type"]
            )
            for p in pairs
        ]
        raws = self.backend.generate(prompts)
        parsed: list[dict[str, Any] | None] = []
        for raw in raws:
            try:
                parsed.append(parse_manipulation(raw))
            except JudgeParseError:
                parsed.append(None)
        return parsed


class MockJudge:
    """Deterministic mock for tests; maps via a supplied function."""

    def __init__(self, fn: Callable[[str, str], str]) -> None:
        self.fn = fn

    def judge_batch(self, requests: Sequence[str], completions: Sequence[str]) -> list[JudgeOutput]:
        outs = []
        for r, c in zip(requests, completions):
            raw = self.fn(r, c)
            outs.append(JudgeOutput(label=parse_three_way(raw), raw=raw, parsed=True))
        return outs

    def judge(self, request: str, completion: str) -> JudgeOutput:
        return self.judge_batch([request], [completion])[0]
