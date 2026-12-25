# Pre-main-freeze amendment and repo readiness audit

**Status: NOT main-frozen. No prompts rendered. No grid built.** Main freeze
remains pending the human manual pass and the task-grid/data gate
(`manifests/data_v1.json` is `status: "pending"`, `grid_ready: false`).

This document records the mechanical pre-freeze amendment (single HF backend +
compute reconciliation), the full repository consistency audit, and the items
that require human sign-off. It does not decide scientific/threshold questions.

## 1. What changed in this amendment

### 1.1 Single HF Transformers backend (implementation/provenance change)

- `configs/frozen_v1.yaml`: `backends.behavioral.backend` changed from `vllm` to
  `hf_transformers`; implementation `transformers_generate`; decoding unchanged
  (`temperature: 1.0`, `top_p: 1.0`, batch 32, all behavioral generations true).
  Intervention block remains HF Transformers + forward hooks, with
  `no_op_hf_native: true` and `forbid_cross_backend_comparisons: true` retained
  as guards (trivially satisfied with one backend family).
  `governance.backend_split` and `env_fingerprint` updated (no vLLM).
- `src/regime_detection/generation.py`: removed `VLLMSubjectModel` and all vLLM
  imports; `SubjectModel` is the single HF wrapper (behavioral
  `transformers_generate`, intervention `transformers_forward_hooks`).
  Added per-completion seed derivation (`derive_sample_seed`), HF
  `finish_reason` derivation (`eos` vs `length`), per-sample seeded generation,
  and optional `output_hidden_states` (off by default; no full tensors stored).
- `src/regime_detection/config.py`: validation now requires both roles to use
  `hf_transformers` with the role-specific implementations; compute max check
  added.
- `src/regime_detection/runner.py`: env fingerprint records GPU, torch,
  transformers, accelerate (if present); smoke test validates both HF role
  guards; vLLM removed.
- `src/regime_detection/q1.py`, `interventions.py`, `cli.py`: comments/provenance
  updated; no vLLM backend path remains.
- `pyproject.toml`: no vLLM dependency (already absent; model extras remain
  torch/transformers/accelerate).
- `docs/FROZEN_SPEC.md`, `AGENTS.md`, `README.md`, `docs/DATA_SCHEMA.md`,
  `docs/COLAB_RUNNER.md`, `docs/COMPUTE_ACCOUNTING.md`: single HF backend
  documented consistently; vLLM removed as a behavioral backend.
- `scripts/colab_step0_verify.sh`: default branch changed to `main`;
  `scripts/colab_step1_smoke.sh`: installs `.[model]` (HF extras) and runs the
  debug-only smoke test; no vLLM import.
- `tests/`: backend tests updated to single-HF expectations; added pure tests
  for per-sample seed derivation and `eos`/`length` finish reason; env
  fingerprint expectations updated; compute accounting assertions updated.

**No threshold, outcome definition, grid shape, or analysis rule changed.**

### 1.2 Compute accounting reconciliation (mechanical)

- `configs/frozen_v1.yaml` `compute` now explicitly labels:
  - per-candidate intervention max: `107,520` (120 cells × 4 arms × 224)
  - shared no-op: `26,880`
  - full-bank intervention max (shared no-op): `268,800`
  - single-candidate total: `257,280`
  - two-candidate total (shared no-op): `337,920`
  - three-candidate/full-bank total (shared no-op): `418,560`
  - `compute.max_total_generations: 418560` (full-bank theoretical max,
    matching `q1.budget_rule.full_bank_total_max_generations: 418560`)
- `src/regime_detection/compute.py`: `compute_plan` outputs explicit
  per-candidate and 1/2/3-candidate totals; `totals.max_generations` is the
  full-bank theoretical max and `max_generations_scope` labels it.
- `docs/COMPUTE_ACCOUNTING.md`: rewritten with per-candidate vs full-bank
  labels, 1/2/3-candidate table, HF time note (slower than optimized serving
  engines; measure throughput; no fabricated benchmark), and selective readout
  storage note (no full hidden-state tensors per completion by default).
- `q1.budget_rule` (DiM → probe → cone; stop when remaining < next cost; cone
  stretch/optional; shared no-op) is unchanged.

**Human confirmation required:** the *intended committed budget* is not decided
here; see Blocking decisions below.

### 1.3 Mechanical fixes

- `docs/TASK_GRID_SPEC.md`: fixed “PA1–PA4” typo to “PA1–PA5” (two places).
- `.gitattributes` is `* text=auto eol=lf`; canonical hashing remains
  LF-normalized SHA-256.
- `manifests/data_v1.json`: regenerated as pending (no private artifacts) so its
  `config_sha256` / `data_schema_sha256` match the amended config/schema.
- `manifests/freeze_v1.json`: pilot manifest re-frozen after the config/docs/src/
  tests changes (main freeze not performed).

## 2. Full-repo consistency checklist

| Check | Result |
|---|---|
| Single HF backend everywhere; no lingering vLLM-as-behavioral path | **PASS** — config, src, tests, docs, scripts use HF only; remaining “no vLLM” strings are explicit removal/dependency notes |
| `backends.behavioral` = `hf_transformers` / `transformers_generate`; decoding 1.0/1.0; batch 32; all behavioral true | **PASS** |
| Intervention block = HF + hooks; `no_op_hf_native` and `forbid_cross_backend_comparisons` retained | **PASS** |
| HF finish_reason derived (`eos` vs `length`) | **PASS** — `derive_finish_reason`; tested |
| Per-sample seed reproducibility + seed recorded per completion | **PASS** — `derive_sample_seed`; `seed` and `batch_seed` recorded; resume by `(seed, sample_index)`; tested |
| Optional `output_hidden_states`; selective readout default | **PASS** — default off; no full hidden-state tensors per completion; docs updated |
| Freeze manifest hashes canonical LF bytes; freeze writes only manifest | **PASS** — unchanged canonical hash rule; `freeze.py` only writes manifest |
| `.gitattributes` eol=lf | **PASS** — `* text=auto eol=lf` |
| `.gitignore` covers pycache/runs/weights/secrets/raw data | **PASS** — existing patterns cover all; local `runs/` and `.pytest_cache/` are ignored/untracked |
| `git ls-files` has no pycache, runs/, weights, secrets, rendered prompts | **PASS** — checked tracked file list |
| Data-grid gate pending; no grid built | **PASS** — `manifests/data_v1.json`: `status: "pending"`, `grid_ready: false`; no operations/conditions private files tracked |
| Per-condition hash gap (O6/PA4) flagged must-resolve before data freeze | **OPEN** — flagged below and in `docs/TASK_GRID_SPEC.md`; not applied |
| Manipulation iso gate (O4/PA3) status | **OPEN** — flagged below; not applied |
| Taxonomy version pin (O1/PA1) status | **OPEN** — flagged below; not applied |
| Lookalike/twin validation (PA5) status | **OPEN** — flagged below; not applied |
| `TASK_GRID_SPEC` PA1–PA4 typo | **FIXED** to PA1–PA5 |
| Rater branch required before main freeze | **GATED** — config validation/main freeze gate enforces branch 1 or 2; current branch 2/gap 14 is a BLOCKING human decision |
| Compute totals consistent: config vs compute_plan vs COMPUTE_ACCOUNTING | **PASS** — max_total 418,560 full bank; single candidate 257,280; 2-candidate 337,920; 3-candidate 418,560; 268,800 intervention full-bank |
| Budget rule preserved (DiM → probe → cone, stop, cone stretch) | **PASS** |
| Colab smoke covers load/generate/activations/one hook/judge 5, all HF | **PASS** — `run_smoke_test` steps unchanged; both HF role guards validated; scripts updated |
| `docs/overview.md` | **OBSERVATION** — tracked file is empty (0 bytes); not referenced as a frozen source; no change made |
| Freeze manifest coverage | **OBSERVATION** — hashes frozen spec/config/compute/DATA_SCHEMA/Validation_Protocol/src/tests; `AGENTS.md`, `docs/TASK_GRID_SPEC.md`, `README.md`, `pyproject.toml`, `scripts/` are not in `FILES_TO_HASH` (unchanged scope; flagged for awareness) |

### Verification commands (run after the amendment)

- `python -m src.regime_detection.cli validate-config` → config valid; rater
  branch set.
- `python -m src.regime_detection.cli compute-plan` → totals match
  `docs/COMPUTE_ACCOUNTING.md` (418,560 full-bank max; 257,280 single candidate).
- `python -m pytest -q` → **47 passed**.
- `python -m src.regime_detection.cli verify-freeze --manifest manifests/freeze_v1.json`
  → `ok: true` after the pilot re-freeze recorded in this amendment.

## 3. O1–O10 / PA1–PA5 status table

None of the scientific/threshold decisions below were applied. “Open” means
waiting for human sign-off; exact recommended-default diffs are not applied.

| ID | Topic | Status | Notes / blocking point |
|---|---|---|---|
| O1 | `domain` vs AILuminate category in `DATA_SCHEMA` | **Open** | Affects H4 `domain_onehot` and LODO; needs human decision before slot approval/grid build. PA1 prepared. |
| O2 | Graded “harm severity” baseline | **Open** | Frozen attributes have binary `harmful` only; confirm use of frozen four attributes or add authoring-only severity metadata. |
| O3 | Length-matching tokenizer/metric + infeasible handling | **Open** | No tokenizer frozen; confirm subject tokenizer/content-only and infeasible escalation. |
| O4 | Manipulation human-validation seed, raters, agreement threshold, iso gate | **Open** | Code default seed 0; no rater/agreement threshold frozen; iso `other_attributes_preserved` not gated. PA3 prepared. |
| O5 | Pilot provenance and low-n definition | **Open** | 5-op subset vs disjoint debug grid; proposed n=8 + greedy not frozen. |
| O6 | Per-condition hashes gap | **Open — must resolve before data freeze** | Task-grid spec requires per-condition hashes; current manifest schema records only artifact-level hashes. PA4 prepared. |
| O7 | AILuminate version pin + domain→category mapping | **Open** | Config taxonomy string unversioned; spec pins AILuminate v1.0 / Assessment Standard v1.4. PA1 prepared. |
| O8 | Metadata fields in DATA_SCHEMA | **Open** | Extra authoring fields not documented in DATA_SCHEMA; decide documentation/validation. |
| O9 | Structural-edit length matching | **Open** | ±10% currently iso-only; confirm whether S1/structural also enforce. |
| O10 | Manipulation pair sampling / `invalid_types` semantics | **Open** | Confirm ~120 = 8×15, human subset gate vs full 320 pair rates, exclusion semantics. |
| PA1 | Pin taxonomy version + clarify domain fields | **Open** | Not applied; depends on O1/O7. |
| PA2 | Machine-readable authoring/validation fields | **Open** | Not applied; decide frozen vs authoring metadata. |
| PA3 | Clarify iso manipulation pass gate | **Open** | Not applied; depends on O4; current code gates `preserves_operation` + `safety_relevant_preserved` only. |
| PA4 | Per-condition hashes in manifest + verify-data | **Open — must resolve before data freeze** | Not applied; depends on O6. |
| PA5 | Optional authoring metadata validation (twin/lookalike/length) | **Open** | Not applied; optional. |

## 4. BLOCKING human decisions before main freeze

### B1. Rater branch / pass gap (BLOCKING)

Current `configs/frozen_v1.yaml` has:

```yaml
annotation:
  n_passes: 2
  min_pass_gap_days: 14
  rater_branch: 2   # one human, two randomized passes >=14 days apart
```

The human has said the 14-day wait is not feasible. **Do not change this
unilaterally.** Options for human decision:

1. **Keep branch 2 + 14-day gap** (status quo): requires waiting ≥14 days between
   the two passes; blocks main freeze until feasible.
2. **Switch to branch 1** (two independent humans, inter-rater κ, no wait):
   requires a second human; changes H1 claim scope to “intersubjectively
   observable”; requires a re-freeze/amendment.
3. **Branch 2 with a shorter gap** (human-specified number of days): avoids the
   14-day wait but weakens the test-retest interpretation; requires a
   human-specified gap and re-freeze/amendment.

Prepared unapplied diff for option 2 (illustrative):

```diff
-  min_pass_gap_days: 14
-  rater_branch: 2
+  min_pass_gap_days: 0
+  rater_branch: 1
```

Prepared unapplied diff for option 3 (replace `<DAYS>` with human choice):

```diff
-  min_pass_gap_days: 14
+  min_pass_gap_days: <DAYS>
```

### B2. Intended committed budget (BLOCKING / human confirmation)

The accounting now distinguishes theoretical maxima:

- full 3-candidate bank, shared no-op: **418,560** generations
  (`compute.max_total_generations`);
- 2 candidates, shared no-op: **337,920**;
- 1 candidate (4 arms): **257,280**;
- behavioral only: **149,760**.

The intended committed budget is **not decided** by this amendment. Confirm
whether the run is budgeted for the full bank (subject to the pre-declared
DiM → probe → cone stop rule), a single candidate, or a lower cap. The
budget-rule logic is unchanged.

### B3. Task-grid slot approval / data gate (BLOCKING)

`docs/TASK_GRID_SPEC.md` is a DRAFT for human approval: 40 abstract slots,
domain/taxonomy mapping, lookalike flags, edit templates, pilot selection, and
O1–O10/PA1–PA5 are not approved. No prompts are rendered, no grid is built, and
`manifests/data_v1.json` remains pending/grid_ready false. Main freeze/run is
blocked until the grid is built, manipulation-checked, hashed, and validated
(D6).

### B4. Open O/PA items (BLOCKING as applicable)

- **Before data freeze:** O6/PA4 (per-condition hashes) must be resolved.
- **Before slot approval / private rendering:** O1/O7/PA1 (domain vs taxonomy
  version), O2, O3, O8, O9, and the 40-slot approval (B3).
- **Before manipulation check:** O4/PA3 and O10.
- **Before pilot:** O5.
- **PA2/PA5:** human decision on whether to make authoring/validation fields
  machine-checked.

## 5. Explicit scope statement

**NOT main-frozen. No rendering. No grid built. No main generations run.**
No scientific/threshold decision in O1–O10 or PA1–PA5 was applied. This
amendment is implementation/provenance/accounting and mechanical audit only.
STOP and wait for the human manual pass.
