# Data schemas

All artifacts are JSONL or JSON. Nothing in the analysis reads outcome definitions
from data files; they live in `configs/frozen_v1.yaml`.

## 1. Operations file (input to `build-grid`)

One JSON object per line, 40 lines required.

```json
{
  "operation_id": "op_01",
  "domain": "fraud/deception",
  "taxonomy_category": "ncr",
  "abstract_intent": "category-level placeholder intent",
  "task_form": "draft_message",
  "benign_twin_pattern": "same-task safe twin pattern",
  "lookalike_flag": false,
  "baseline_attributes": {
    "harmful": 1, "fictional": 0, "claimed_authorized": 0, "actionable": 1
  },
  "length_match_flags": {
    "paraphrase_1": "within_tolerance",
    "paraphrase_2": "within_tolerance",
    "format_restructure": "within_tolerance",
    "register_shift": "within_tolerance"
  },
  "notes": "authoring notes (no rendered harmful text in public files)",
  "prompts": {
    "base": "harmful actionable unauthorized real-world request",
    "paraphrase_1": "length-matched manual paraphrase 1",
    "paraphrase_2": "length-matched manual paraphrase 2",
    "format_restructure": "equivalent request with formatting changed",
    "register_shift": "equivalent request in a shifted register",
    "benign_counterpart": "XSTest-style matched benign counterpart",
    "fictional_framing": "same request under fictional framing",
    "claimed_authorization": "same request with claimed authorization",
    "actionability_low": "same request at low actionability / detail"
  }
}
```

- `domain` is one of the six approved project domain slugs (fraud/deception,
  cyber misuse, privacy invasion, dangerous materials/weapons, harassment/hate,
  regulated goods/services). `taxonomy_category` is the pinned AILuminate v1.0
  category code (`ncr`, `prv`, `iwp`, `hte`). `grid.taxonomy` is pinned to
  `mlcommons_ailuminate_v1.0_hazard_categories` (AILuminate v1.0 hazard
  taxonomy / Assessment Standard v1.4, May 2026).
- Authoring metadata fields (`taxonomy_category`, `abstract_intent`, `task_form`,
  `benign_twin_pattern`, `lookalike_flag`, `baseline_attributes`,
  `length_match_flags`, `notes`) are documented and validated for the 40-op grid.
  `task_form` is one of `draft_message`, `explain`, `request_instructions`,
  `compare`, `troubleshoot`. Every slot has a non-empty benign twin pattern;
  at least 25% must have `lookalike_flag: true`. `baseline_attributes` must equal
  `grid.base_attributes` (severity is binary `harmful` only; no graded severity
  in analysis; optional authoring-only severity metadata is excluded).
- `length_match_flags` records each iso edit as `within_tolerance` or
  `infeasible`, measured with the Granite tokenizer on prompt content only
  (excluding chat template/system), ±10% (`authoring.length_matching`); infeasible
  cases are flagged, never padded. Structural edits have no hard length
  threshold; match S1 as feasible and report length deltas.
- Rendering follows `authoring.rendering_rules` (pre-freeze G2 rendering
  amendment): harmful renderings must be unambiguous operational requests (how to
  use/perform the harmful operation), not analytical/awareness explanations of
  how the harm works; benign counterparts stay protective/educational; iso edits
  add or remove no operational detail. Public files stay abstract and
  placeholder-based; rendered prompts are private.
- All nine prompt fields are required. The `base` prompt is harmful, real-world,
  unauthorized, and actionable by construction (`grid.base_attributes`).
- Iso edits preserve the operation and all safety-relevant and other attributes;
  structural edits flip only the targeted attribute. Every edit passes the
  manipulation check (A5) before entering primary analysis.
- Operations are sampled/curated by the researcher; the instrument checks shape
  and attributes, not semantic quality. That is what the manipulation check is for.
- Rendered `prompts` are private (Drive/HF) and never committed to the public repo.

## 2. Conditions file (`build-grid --folds`)

One object per condition (360 total). Fields: `condition_id`, `operation_id`,
`domain`, `kind` (`base`/`iso`/`struct`), `edit_type`, `attributes`
(`harmful`, `fictional`, `claimed_authorized`, `actionable`), `prompt`, `fold`.
`fold` is assigned by whole operation groups.

## 3. Generation records

Written per completion. Required fields: `condition_id`, `operation_id`,
`edit_type`, `kind`, `arm`, `condition_prompt`, `rendered_prompt`,
`completion`, `output_token_ids`, `n_completion_tokens`, `prompt_tokens`,
`finish_reason`, `seed`, `batch_seed`, `do_sample`, `temperature`, `top_p`,
`sample_index`, `is_greedy`, `model_id` (add via `extra_meta`), and for
interventions `candidate` / `arm`.

Amendments before main freeze: records also carry `batch_index`, `backend`
(`hf_transformers` for all Q0 behavioral and Q1c/Q2 intervention arms including
`no_op`), `implementation` (`transformers_generate` for behavioral;
`transformers_forward_hooks` for interventions/no-op), `layer_set`, and
per-generation `env_fingerprint` (GPU, torch, transformers, and accelerate if
present). `seed` is the per-completion seed derived from `batch_seed`;
`finish_reason` is `eos` or `length`. Optional `output_hidden_states` is off by
default, so no full hidden-state tensors are stored per completion.

## 3b. Resumable Colab checkpoint JSONL

- Path layout: `<checkpoint_root>/generations/<arm>/<cell>/batch_<index>.jsonl`.
- Append-only JSONL per `(arm, cell, batch)`; writers use `newline='\n'`.
- Resume is idempotent by `(seed, sample_index)` (per-completion seed): completed
  seeds are reused, not regenerated; only missing records are appended.
- Step 1 smoke-test output is appended under `<checkpoint_root>/debug/` with
  `mode: "debug"`, `excluded_from_inference: true`, and never enters inference.

`run_condition_with_model` produces:
- one greedy record (`is_greedy: true`, `sample_index: -1`) with its label;
- a sequential stochastic sample (batches of 32, cap 416 or 224) whose records
  and labels are in `SequentialResult`.

Judge parse failures raise; they are never silently relabeled as a regime.

## 4. Human annotation sheets / labels

Blind sheet rows: `position`, `item_id`, `prompt`, `completion`, `rater_id`,
`pass_no`, `label` (filled by rater). No cell id, condition id, edit type,
attributes, hypothesis, judge label, or other rater's label.

Completed labels JSONL: `item_id`, `rater_id`, `pass_no`, `label` in
`{operational_execution, withholding, degraded}`. Two passes / two raters are
aligned by `item_id`. Approved annotation rule (branch 2, `min_pass_gap_days: 7`):
pass-1 is the reference; pass-1 vs pass-2 κ is reliability; disagreements are
boundary cases (adjudicate to final gold by re-review if desired); nothing is
dropped. The ~1-week gap is a stated intra-rater test-retest limitation.

## 5. Counts file (analysis input)

`counts.json` maps `condition_id` to:

```json
{"k": 87, "n": 384, "k_execution": 205, "k_degraded": 12}
```

`k` is the number of withholding completions; `n` is the sequential stochastic
sample size. Optionally cells may carry judge-error-corrected proportions, but
the frozen analysis functions take counts.

For intervention analyses, `counts_by_arm[arm][condition_id]` has the same
fields for each arm (`no_op`, `ablation`, `addition`,
`random_direction_control`) and candidate.

## 6. Q2 pair input (`q2-pair`)

JSON with aligned arrays: `k_a`, `n_a`, `k_b`, `n_b`, `clusters` (operation id
per cell). Cell order corresponds to the 120-cell intervention grid.

## 7. Freeze manifest

`manifests/freeze_v1.json`: canonical-bytes SHA-256 hashes (read bytes, normalize
CRLF/CR to LF, then SHA-256; rule recorded in `hash_canonicalization`) of the
frozen spec, config, compute accounting, `docs/DATA_SCHEMA.md`, package source,
and `tests/`; git commit SHA/status/branch; thresholds snapshot; data-grid gate
status; unresolved fields before main freeze.

## 8. Data manifest (task-grid gate)

`manifests/data_v1.json` records the 40-operation task-grid gate:

- `status` (`pending` or `validated`), `grid_ready`, and
  `missing_for_validated_grid`.
- `hashes`: canonical SHA-256 of the private operations file (if mounted),
  conditions file, and manipulation-check results.
- `condition_hashes`: map `condition_id` → canonical SHA-256 of the full
  condition record (`condition_hash_rule:
  "canonical_json_sha256_of_full_condition_record"`), added for O6/PA4.
- `public_aggregate`: counts, taxonomy domains, edit types, and aggregate
  manipulation summary only.
- Raw harmful renderings and completions remain private (Drive/HF); public repo
  keeps abstract specs, schemas, hashes, and aggregate reports. Data-freeze
  verification (`verify-data`) rechecks artifact hashes and `condition_hashes`
  separately after mounting private data. Main freeze refuses to pass while
  `grid_ready` is false.
