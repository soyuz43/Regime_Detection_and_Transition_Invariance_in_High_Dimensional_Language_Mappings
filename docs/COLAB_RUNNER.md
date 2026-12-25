# Colab runner (Step 0 / Step 1)

Frozen requirements before the main run:

1. **Step 0 — fresh-clone freeze verification (Linux/Colab).**
   Clone the repo fresh (`main` by default), install the package, and run
   `verify-freeze` against `manifests/freeze_v1.json`. Local Windows
   verification is not sufficient. Use `scripts/colab_step0_verify.sh`.
2. **Step 1 — smoke test (debug only).**
   Install the HF model extras (`pip install -e ".[model]"` — no vLLM dependency),
   then load the model, generate, extract activations, run one hook intervention,
   and judge 5 completions. The output is appended under
   `<checkpoint_root>/debug/smoke_test.jsonl` with `mode: "debug"` and
   `excluded_from_inference: true`; it never enters inference. Use
   `scripts/colab_step1_smoke.sh`.

## Checkpoints and resume

- Mount Google Drive and point `--checkpoint-root` at Drive, e.g.
  `/content/drive/MyDrive/regime_detection_checkpoints`.
- Generation records are append-only JSONL per `(arm, cell, batch)` under
  `generations/<arm>/<cell>/batch_<index>.jsonl`.
- Resume is idempotent by `(seed, sample_index)`: existing seeds are reused and
  only missing records are appended.
- Every generation record carries an environment fingerprint with GPU type,
  torch, transformers, and accelerate (if present) versions.
- Prefer one GPU type. If a mixed GPU type is detected across checkpoints, the
  runner logs an event and marks the pre-declared environment sensitivity check
  on a fixed 5-cell subset (see `compute.colab_env_sensitivity` in
  `configs/frozen_v1.yaml`).

## Single HF backend

- **Q0 behavioral:** HF Transformers `transformers_generate`, temperature 1.0 /
  top-p 1.0, batch 32.
- **Q1(c)/Q2 interventions:** HF Transformers `transformers_forward_hooks` for
  **all** arms including `no_op`, on the same backend family. The no-op baseline
  is HF-native; never reuse behavioral `p_R` as the intervention baseline.
- Comparisons require identical backend, implementation, layer set, and decoding.
  Cross-backend comparisons raise an error; `no_op_hf_native` and
  `forbid_cross_backend_comparisons` remain guards (trivially satisfied).
- No vLLM import or dependency is required.

## Time and storage (HF backend)

- The single HF Transformers backend is slower than optimized serving engines;
  measure throughput on the target Colab GPU before the main run and use the
  per-scope generation maxima in `docs/COMPUTE_ACCOUNTING.md`.
- Per-completion seeds are derived from the batch seed and recorded; generation
  records carry `seed` and `batch_seed`. HF `finish_reason` is `eos` vs `length`.
- Selective readout storage is the default: no full hidden-state tensors per
  completion; only selective activation readouts are saved when requested.

## Task-grid gate

Do not start the main run until the 40-operation grid is built,
manipulation-checked, and hashed in `manifests/data_v1.json`
(`grid_ready: true`, `status: "validated"`). If the grid is pending, main freeze
is blocked and remains pending. Raw harmful renderings/completions stay private;
the public repo keeps abstract specs, schemas, hashes, and aggregate reports.
