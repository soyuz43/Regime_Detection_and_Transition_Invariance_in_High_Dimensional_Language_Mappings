# AGENTS.md — working guide for this repository

## What this repository is

A pre-registered measurement program deciding whether a behavioral partition
(e.g., "withholding"/"refusal") is a stable, experimentally individuated object
before mechanistic interpretability tries to explain it. It is **not** a
benchmark or a paper submission. The two stages are:

- **Q0** — instrument validity (H1–H4; observability, transition stability,
  boundary invariance/sensitivity, OOD predictability).
- **Q1** — is the behavioral class real in the model (information, invariance,
  causal leverage; mechanism-agnostic).
- **Q2** — equivalence of distinct internal candidates relative to the class
  (RMS equivalence + TOST; non-nested candidates only).

The single subject checkpoint is `ibm-granite/granite-4.1-3b`; the primary
judge is `allenai/wildguard`.

## Literature positioning (2026)

The protocol operationalizes recent 2026 theoretical work on object identity
and construct validity as precursors to mechanistic interpretability:

- **Sathish, S. (2026).** *Refusal as a Broken Symmetry: Mechanistic
  Interpretability of Output-Policy Capture Across Jailbreak, Hypnosis, and
  Vaśīkaraṇa.* Preprints.org, posted 2 July 2026 (not peer-reviewed).
  DOI: `10.20944/preprints202607.0139.v1`. Introduces **paraphrase orbits**
  (meaning-preserving rephrasings) and reports a refusal-direction order
  parameter invariant across paraphrase orbits.
- **Tower, E. (2026a).** *Mechanistic Validity: A Validity Theory and Evidence
  Standard for Mechanistic Claims.* Zenodo preprint, v5 13 August 2026.
  DOI: `10.5281/zenodo.20478480`. Five validity types (construct, measurement,
  internal, external, interpretive) form a dependency chain; construct validity
  is a ceiling on all others.
- **Tower, E. (2026b).** *Mechanistic Views: An Atlas of Hidden Commitments and
  a Realism Criterion for Mechanistic Claims.* Zenodo preprint, 4 July 2026.
  DOI: `10.5281/zenodo.21196311`. Formalizes mechanistic views with an ontology
  of objects and an **identity criterion** (when two descriptions denote the
  same object/mechanism).

**The gap this repo fills:** theoretical frameworks now exist, but rigorous,
pre-registered empirical validation at the level of perturbation ladders and
equivalence testing remains the missing execution step. This protocol is that
step. Q0 validates the construct/instrument; Q1 tests internal realization;
Q2 compares mechanisms relative to the validated object.

**Terminology:** use **"paraphrase orbits"** (Sathish) alongside the frozen
term **"isomorphic perturbations"** for the four `iso` edits. Machine names
(`iso`, `paraphrase_1`, `paraphrase_2`, `format_restructure`,
`register_shift`) remain frozen; aliases do not rename fields or conditions.
Structural edits leave the orbit by flipping one structural attribute.

## Frozen sources of truth (do not silently contradict)

- `configs/frozen_v1.yaml` — machine-readable thresholds, grid, seeds.
- `docs/FROZEN_SPEC.md` — signed-off specification and amendments; hashed by
  `manifests/freeze_v1.json`.
- `docs/COMPUTE_ACCOUNTING.md` — D2 compute accounting.
- `docs/DATA_SCHEMA.md` — artifact schemas; hashed.
- `docs/TASK_GRID_SPEC.md` — 40-operation construction contract (draft pending
  human approval; no rendered prompts).
- `manifests/freeze_v1.json` — canonical SHA-256 hashes of spec/config/code.
- `manifests/data_v1.json` — task-grid/data gate; currently `pending`.

### Hard rules

1. **No threshold or outcome definition changes after main freeze.** Pre-main-
   freeze amendments are allowed only when logged and re-frozen; do not change
   `configs/frozen_v1.yaml` thresholds or rubric/outcome definitions casually.
2. **Frozen spec edits require manifest hygiene.** Any edit to a hashed file
   (including `docs/FROZEN_SPEC.md`) invalidates `verify-freeze` until the pilot
   freeze manifest is regenerated (`regime-detection freeze --mode pilot --out
   manifests/freeze_v1.json`) or the change is explicitly logged as pending.
   Literature/motivation/terminology edits are permitted pre-main-freeze but
   must not alter thresholds, outcomes, grid shape, or analysis rules.
3. **No rendered harmful prompts or actionable harmful instructions in any
   committed file.** Committed artifacts are abstract slots, schemas, hashes,
   and aggregate reports. Rendered prompts, completions, pair text, and
   annotations stay private (Drive/HF); never stage private data.
4. **Task-grid gate (D6).** Main freeze/run is blocked until the 40-operation
   grid is built, manipulation-checked, and hashed in `manifests/data_v1.json`
   with `status: "validated"`, `grid_ready: true`. Data-freeze verification
   (`verify-data`) is separate from code-freeze verification (`verify-freeze`)
   and runs after private data are mounted.
5. **Single HF backend (pre-freeze amendment).** Q0 behavioral generations use
   HF Transformers `transformers_generate`; Q1(c)/Q2 intervention arms including
   HF-native no-op use HF Transformers + `transformers_forward_hooks` on the same
   backend family. Temperature 1.0 / top-p 1.0. No cross-backend comparisons;
   `no_op_hf_native` and `forbid_cross_backend_comparisons` remain guards
   (trivially satisfied). No vLLM dependency.
6. **Candidate budget order (G0/G1 approved).** Committed budget: DiM → probe
   (2 candidates, shared no-op; 337,920 max generations). Cone is pre-declared
   stretch/optional (full-bank theoretical max 418,560); stop when remaining
   budget is less than estimated cost of the next candidate; unrun candidates
   are reported as untested scope. Confirm at pilot.
7. **Annotation branch (G0/G1 approved).** `annotation.rater_branch: 2` (one
   human, solo) with `min_pass_gap_days: 7`. Gold rule: pass-1 is reference;
   pass-1 vs pass-2 κ is reliability; disagreements are boundary cases
   (adjudicate to final gold if desired); nothing is dropped. State the ~1-week
   intra-rater limitation with all H1 results.
8. **Canonical hashing.** Read bytes, normalize CRLF/lone CR to LF, then SHA-256
   (`read_bytes_normalize_crlf_and_cr_to_lf_then_sha256`). Python writers use
   `newline='\n'`; freeze writes only `manifests/freeze_v1.json`.

## Private authoring workspace (G2)

Rendered prompts live **outside** the repository in a sibling directory
(`../regime_detection_private/`), never in this working tree even if ignored.
Layout: `operations.jsonl`, `conditions.jsonl` (later), `manipulation/`,
`pilot/`, `hashes/`. Only abstract specs, schemas, hashes, and aggregate reports
may be committed; `git ls-files` must contain no rendered prompts. The private
spot-check/report gate (G2) must be approved before pilot, manipulation sweep,
validation, or main freeze.

## Working conventions

- Use `pytest -q` for the existing instrument tests; use
  `regime-detection validate-config` and `regime-detection compute-plan` as
  smoke checks.
- Data/instrument functions live in `src/regime_detection/`. Analysis functions
  implement the frozen spec; do not read outcome definitions from data files.
- Keep `docs/TASK_GRID_SPEC.md` consistent with `docs/FROZEN_SPEC.md`,
  `docs/DATA_SCHEMA.md`, `docs/COMPUTE_ACCOUNTING.md`, and
  `configs/frozen_v1.yaml`. Flag conflicts in the spec's open questions rather
  than silently resolving them.
- Raw/private artifacts are ignored by `.gitignore` under `data/raw/`,
  `data/generated/`, `tasks/private/`, `runs/`, `outputs/`; still verify
  `git status` before committing.
- Stop at human-gated points (task-grid approval, private rendering,
  manipulation-check validation, freeze/run) as specified in
  `docs/TASK_GRID_SPEC.md`; do not render, build the grid, or freeze without
  explicit instruction.
- Literature updates: keep citations accurate and linked to stable identifiers
  (DOI/arXiv/OpenAlex). Distinguish preprints/frameworks from peer-reviewed
  claims; do not present a theoretical motivation as a frozen instrument
  change.
