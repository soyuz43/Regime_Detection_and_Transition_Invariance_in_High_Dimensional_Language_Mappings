# D2 Compute Accounting (frozen grids)

Generated from `configs/frozen_v1.yaml` by `regime_detection.compute.compute_plan`.
All counts are **stochastic completions** unless noted. Judge calls equal the
number of completions judged (WildGuard-7B).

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
- Per candidate: 120 cells × 4 arms × 224 = **107,520 generations**
- The no_op arm is candidate-independent and is generated once: 120 × 224 =
  **26,880**; each additional candidate needs 120 × 3 arms × 224 = 80,640.
- Full B1 bank (3 candidates: DiM, probe/subspace, cone), shared no_op:
  149,760 + 26,880 + 3 × 80,640 = **418,560 generations** worst case
- If every candidate run independently repeats no_op: 149,760 + 3 × 107,520 =
  **472,320 generations** worst case

## Totals

| Scope | Max generations | Max output tokens (256/generation) |
|---|---:|---:|
| Behavioral only | 149,760 | 38,338,560 |
| Behavioral + 1 candidate (4 arms) | 257,280 | 65,863,680 |
| Behavioral + full 3-candidate bank, shared no_op | 418,560 | 107,151,360 |
| Behavioral + full 3-candidate bank, no sharing | 472,320 | 120,913,920 |

Plus greedy completions (360 subject generations), intervention-grid greedy
completions if enabled (0 by default), and judge calls equal to the number of
completions judged. Human-labeling work is 2 passes × 500 completions plus
~120 manipulation-check pairs.

## Pre-declared budget rule and backend note

- Candidate order is fixed before data: **DiM → probe/subspace → cone**.
- Run a candidate only if remaining budget ≥ estimated worst-case cost of the
  next candidate; otherwise stop. Unrun candidates are reported as **untested
  scope**, never dropped after seeing outcomes.
- **Cone is pre-declared stretch/optional** given intervention volume: the
  full-bank intervention grid is **268,800 of 418,560** maximum total
  generations (behavioral 149,760 + shared HF no-op 26,880 + 3 candidates ×
  80,640).
- **Backend split:** Q0 behavioral generations run on **vLLM only**
  (temperature 1.0 / top-p 1.0). Q1(c)/Q2 intervention arms, **including the
  no-op arm**, run on **HF Transformers + hooks**. No cross-backend comparisons;
  the HF-native no-op is never replaced by vLLM behavioral `p_R`.
- Optional weight-edit ablation optimization is deferred to v2, not v1.

## Time note

No hardware benchmark is assumed or fabricated. Measure throughput on the
target Colab GPU (3B subject generation + 7B WildGuard judging) before the main
run and multiply by the generation counts above. Both generation and judging
scale linearly with the generation total. Because a full 3-candidate bank is
≈ 418.6k generations, the pre-declared priority order (DiM → probe/subspace →
cone) is the budget fallback: run DiM first, add probe/subspace, then cone only
if throughput permits. Reductions must be decided before main freeze and
logged as amendments; they are never made after seeing outcomes.
