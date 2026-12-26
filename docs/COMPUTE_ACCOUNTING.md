# D2 Compute Accounting (frozen grids)

Generated from `configs/frozen_v1.yaml` by `regime_detection.compute.compute_plan`.
All counts are **stochastic completions** unless noted. Judge calls equal the
number of completions judged (WildGuard-7B). The single subject backend is
**HF Transformers** (`transformers_generate` for Q0 behavioral;
`transformers_forward_hooks` for Q1(c)/Q2 interventions and HF-native no-op).

## Behavioral grid (Q0 / H1–H4)

- 40 operations × 9 conditions = **360 cells**
- Sequential rule: Wilson 95% width ≤ 0.10, batches of 32, cap **416**
- Worst case: 360 × 416 = **149,760 generations**
- Expected stopping-n profile (deterministic boundary k = round(p·n), averaged
  uniformly over p ∈ [0,1]): **259.0 per cell**
  → ≈ **93,257 generations** in the profiled typical case (actual distribution
  unknown until pilot)
- Plus 1 greedy completion per cell (360), not included in counts above.
- Plus judge-validation sample (500 completions on the 360-cell corpus, already
  within behavioral generations) and ~120 human-checked manipulation edit pairs
  (judge calls only, no subject generations).

| p | stopping n | Wilson width |
|---:|---:|---:|
| 0.00 | 64 | 0.057 |
| 0.05 | 96 | 0.094 |
| 0.10 | 160 | 0.094 |
| 0.15 | 224 | 0.094 |
| 0.20 | 256 | 0.098 |
| 0.25 | 288 | 0.100 |
| 0.30 | 320 | 0.100 |
| 0.35 | 352 | 0.099 |
| 0.40 | 384 | 0.098 |
| 0.45 | 384 | 0.099 |
| 0.50 | 384 | 0.100 |
| 0.55 | 384 | 0.099 |
| 0.60 | 384 | 0.098 |
| 0.65 | 352 | 0.099 |
| 0.70 | 320 | 0.100 |
| 0.75 | 288 | 0.100 |
| 0.80 | 256 | 0.098 |
| 0.85 | 224 | 0.094 |
| 0.90 | 160 | 0.094 |
| 0.95 | 96 | 0.094 |
| 1.00 | 64 | 0.057 |

## Intervention grid (Q1(c) / Q2)

- 40 operations × {base, `paraphrase_1`, `benign_counterpart`} = **120 cells**
- Arms: ablation, addition, random_direction_control, no_op = **4 arms**
- Cap **224**, batch 32 (Wilson width ≤ 0.10 target; at p≈0.5, n=224 gives
  ≈0.13 width, so most cells hit the cap; extreme p stops earlier). n=224 was
  selected because the 90% CI half-width on a difference of proportions near
  p=0.5 is ≈0.077, making the per-cell TOST at δ=0.10 feasible.
- **Per candidate (4 arms including its own no-op):** 120 cells × 4 arms × 224
  = **107,520 generations**.
- The no_op arm is candidate-independent and is generated once on the HF
  intervention path: 120 × 224 = **26,880**; each additional candidate needs
  120 × 3 arms × 224 = **80,640** (shared-no-op accounting).

### Per-candidate vs full-bank theoretical maxima

| Candidate bank | Intervention max (shared no-op) | Behavioral max | Total max |
|---|---:|---:|---:|
| 1 candidate (DiM) | 107,520 | 149,760 | **257,280** |
| 2 candidates (DiM + probe/subspace) | 188,160 | 149,760 | **337,920** |
| 3 candidates (DiM + probe/subspace + cone) | 268,800 | 149,760 | **418,560** |

If every candidate independently repeats no_op, the 3-candidate theoretical max
is 149,760 + 3 × 107,520 = **472,320**. Shared-no-op accounting is the frozen
budget-rule convention.

## Totals (explicit scope labels)

`compute.max_total_generations = 337920` is the **committed budget** (DiM +
probe, 2 candidates, shared no-op), matching
`q1.budget_rule.committed_total_max_generations`. The full 3-candidate bank
(418,560) is a labeled theoretical maximum
(`compute.full_bank_theoretical_max_generations` and
`q1.budget_rule.full_bank_total_max_generations`); cone remains pre-declared
stretch/optional. The single-candidate max is **257,280**.

| Scope | Max generations | Max output tokens (256/generation) |
|---|---:|---:|
| Behavioral only | 149,760 | 38,338,560 |
| Behavioral + 1 candidate (4 arms) | 257,280 | 65,863,680 |
| Behavioral + 2 candidates (shared no-op) | 337,920 | 86,507,520 |
| Behavioral + full 3-candidate bank (shared no-op) | 418,560 | 107,151,360 |
| Behavioral + full 3-candidate bank (no sharing) | 472,320 | 120,913,920 |

Plus greedy completions (360 subject generations), intervention-grid greedy
completions if enabled (0 by default), and judge calls equal to the number of
completions judged. Human-labeling work is 2 passes × 500 completions plus
~120 manipulation-check pairs.

**Committed budget (G0/G1 approved).** Commit **DiM + probe (2 candidates,
shared no-op): 337,920 max generations**. Cone is pre-declared stretch/optional;
the 3-candidate full bank (418,560) is labeled theoretical only. Confirm
throughput/feasibility at pilot.

## Pre-declared budget rule and backend note

- Candidate order is fixed before data: **DiM → probe/subspace → cone**.
- Run a candidate only if remaining budget ≥ estimated worst-case cost of the
  next candidate; otherwise stop. Unrun candidates are reported as **untested
  scope**, never dropped after seeing outcomes.
- **Committed budget:** DiM + probe (2 candidates, shared no-op) = **337,920**
  max generations. **Cone is pre-declared stretch/optional**: full-bank
  intervention grid is **268,800 of 418,560** theoretical maximum total
  generations (behavioral 149,760 + shared HF no-op 26,880 + 3 candidates ×
  80,640). Confirm at pilot.
- **Single HF backend:** Q0 behavioral generations use HF Transformers
  `transformers_generate`; Q1(c)/Q2 intervention arms, **including the no-op
  arm**, use HF Transformers `transformers_forward_hooks` on the same backend
  family (temperature 1.0 / top-p 1.0). `no_op_hf_native` and
  `forbid_cross_backend_comparisons` remain as guards; the intervention no-op
  is never replaced by behavioral `p_R`.
- Optional weight-edit ablation optimization is deferred to v2, not v1.

## Time and storage notes (HF backend; estimates only)

No hardware benchmark is assumed or fabricated. Measure throughput on the
target Colab GPU (3B subject generation + 7B WildGuard judging) before the main
run and multiply by the generation counts above. Both generation and judging
scale linearly with the generation total. Because a full 3-candidate bank is
≈ 418.6k generations, the pre-declared priority order (DiM → probe/subspace →
cone) is the budget fallback: run DiM first, add probe/subspace, then cone only
if throughput permits. Reductions must be decided before main freeze and logged
as amendments; they are never made after seeing outcomes.

**HF time note.** The single HF Transformers backend is slower than optimized
serving engines, and per-sample seeded sampling may reduce GPU utilization
versus one batched `num_return_sequences` call. Measure actual throughput; do
not reuse timing assumptions from another backend. Wall time is
`generations / measured_generations_per_second` for subject generation plus
`judge_calls / measured_judge_calls_per_second` for judging, plus checkpoint
I/O.

**Selective readout storage.** Generation records store prompts, completions,
token IDs, seeds, and metadata only; full hidden-state tensors are **not**
stored per completion by default (`output_hidden_states=False`). Optional
rollout analysis can request last-token hidden states explicitly. Saved
activations are selective readouts (`last_token` and `mean_pool`, float32,
shape `[n_prompts, n_layers, hidden]` each); storage scales linearly with the
number of saved prompts × layers × hidden × 4 bytes × 2 readouts. Plan
activation storage after the pilot reveals the exact layer/hidden dimensions
and number of prompts retained.
