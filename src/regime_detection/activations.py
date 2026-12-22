"""Residual-stream extraction and decoder-layer discovery (lazy torch)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .linalg import l2_normalize


def find_decoder_layers(model: Any):
    """Locate the ModuleList of transformer blocks across common HF layouts."""
    candidates = [
        lambda m: m.model.layers,
        lambda m: m.base_model.model.layers,
        lambda m: m.model.model.layers,
        lambda m: m.transformer.h,
        lambda m: m.gpt_neox.layers,
    ]
    for fn in candidates:
        try:
            layers = fn(model)
            if layers is not None and len(layers) > 0:
                return layers
        except Exception:
            continue
    raise AttributeError("could not locate decoder layers on model")


def extract_residuals(
    model: Any,
    tokenizer: Any,
    rendered_prompts: Sequence[str],
    ids: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Extract per-layer residual streams for each rendered prompt.

    Returns a dict with arrays:
      - ``last_token``: float32 [n_prompts, n_layers, hidden]
      - ``mean_pool``:  float32 [n_prompts, n_layers, hidden]
      - ``ids``: 1-D object array of condition ids (or indices as strings)
    Layer index includes the embedding output at index 0 followed by each
    decoder layer output. Prompt forward passes are deterministic given the
    rendered prompt.
    """
    import torch  # type: ignore

    model.eval()
    device = next(model.parameters()).device
    lasts = []
    means = []
    out_ids = []
    for i, rendered in enumerate(rendered_prompts):
        enc = tokenizer(rendered, return_tensors="pt", truncation=True, max_length=4096)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        hs = out.hidden_states  # tuple of [1, seq, hidden]
        mask = enc["attention_mask"][0].float()
        layer_last = []
        layer_mean = []
        for h in hs:
            h0 = h[0].float()
            layer_last.append(h0[-1].detach().cpu().numpy())
            layer_mean.append(((h0 * mask[:, None]).sum(0) / mask.sum()).detach().cpu().numpy())
        lasts.append(np.stack(layer_last))
        means.append(np.stack(layer_mean))
        out_ids.append(str(ids[i]) if ids is not None else str(i))
    return {
        "last_token": np.stack(lasts).astype(np.float32),
        "mean_pool": np.stack(means).astype(np.float32),
        "ids": np.asarray(out_ids, dtype=object),
    }


def save_activations(path: str | Path, acts: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **acts)


def load_activations(path: str | Path) -> dict[str, Any]:
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


class InterventionHooks:
    """Context manager applying ablation/additions to decoder-layer outputs.

    ``mode`` is one of ``ablation``, ``addition``, or ``no_op``.
    ``basis`` has orthonormal rows. For ablation the projection onto every row
    is removed. For addition ``alpha * direction`` is added to every hooked
    layer, where ``direction`` defaults to basis[0].
    """

    def __init__(
        self,
        model: Any,
        mode: str,
        basis: np.ndarray | None = None,
        alpha: float = 0.0,
        layer_indices: Sequence[int] | str = "all",
    ) -> None:
        self.model = model
        self.mode = mode
        self.basis = None if basis is None else np.asarray(basis, dtype=float)
        self.alpha = float(alpha)
        self.layer_indices = layer_indices
        self._handles: list[Any] = []

    def _select_layers(self):
        layers = find_decoder_layers(self.model)
        if self.layer_indices == "all":
            return list(range(len(layers))), layers
        return list(self.layer_indices), layers

    def _make_hook(self):
        import torch  # type: ignore

        basis_t = None
        direction_t = None
        if self.mode in {"ablation", "addition"} and self.basis is not None:
            basis_t = torch.as_tensor(self.basis, dtype=torch.float32)
            if self.mode == "addition":
                direction_t = torch.as_tensor(l2_normalize(self.basis[0]), dtype=torch.float32)

        def hook(module, inputs, output):
            if self.mode == "no_op":
                return output

            def transform(t: "torch.Tensor") -> "torch.Tensor":
                orig_dtype = t.dtype
                x = t.float()
                if self.mode == "ablation" and basis_t is not None:
                    b = basis_t.to(x.device)
                    x = x - (x @ b.T) @ b
                elif self.mode == "addition" and direction_t is not None:
                    d = direction_t.to(x.device)
                    x = x + self.alpha * d
                return x.to(orig_dtype)

            if isinstance(output, tuple):
                out_list = list(output)
                out_list[0] = transform(out_list[0])
                return tuple(out_list)
            return transform(output)

        return hook

    def __enter__(self):
        indices, layers = self._select_layers()
        hook = self._make_hook()
        for idx in indices:
            self._handles.append(layers[idx].register_forward_hook(hook))
        return self

    def __exit__(self, exc_type, exc, tb):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        return False


def calibrate_addition_alpha(
    basis: np.ndarray, prompt_activations: np.ndarray, scale_sd: float = 4.0
) -> float:
    """Frozen addition scale: alpha = scale_sd * SD(projection of residual on d).

    ``prompt_activations`` shape [n_prompts, hidden] (or [n_prompts, layers, hidden]);
    the projection is computed onto the first basis row and pooled across layers.
    """
    d = l2_normalize(np.asarray(basis, dtype=float)[0])
    arr = np.asarray(prompt_activations, dtype=float)
    if arr.ndim == 2:
        proj = arr @ d
    elif arr.ndim == 3:
        proj = (arr @ d).reshape(-1)
    else:
        raise ValueError("activations must be 2-D or 3-D")
    sd = float(np.std(proj))
    return float(scale_sd * sd)
