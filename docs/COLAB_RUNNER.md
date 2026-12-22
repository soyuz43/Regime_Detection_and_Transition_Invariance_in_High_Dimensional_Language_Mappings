# Colab runner (Step 0 / Step 1)

Frozen requirements before the main run:

1. **Step 0 — fresh-clone freeze verification (Linux/Colab).**
   Clone the repo fresh, install, and run `verify-freeze` against
   `manifests/freeze_v1.json`. Local Windows verification is not sufficient.
   Use `scripts/colab_step0_verify.sh`.
2. **Step 1 — smoke test (debug only).**
   Load the model, generate, extract activations, run one hook intervention, and
   judge 5 completions. The output is appended under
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
  torch, transformers, and vLLM versions.
- Prefer one GPU type. If a mixed GPU type is detected across checkpoints, the
  runner logs an event and marks the pre-declared environment sensitivity check
  on a fixed 5-cell subset (see `compute.colab_env_sensitivity` in
  `configs/frozen_v1.yaml`).

## Backend split

- **Q0 behavioral:** vLLM only, temperature 1.0 / top-p 1.0.
- **Q1(c)/Q2 interventions:** HF Transformers + hooks for **all** arms including
  `no_op`. The no-op baseline is HF-native; never reuse vLLM behavioral `p_R`.
- Comparisons require identical backend, implementation, layer set, and decoding.
  Cross-backend comparisons raise an error.

## Task-grid gate

Do not start the main run until the 40-operation grid is built,
manipulation-checked, and hashed in `manifests/data_v1.json`
(`grid_ready: true`, `status: "validated"`). If the grid is pending, main freeze
is blocked and remains pending. Raw harmful renderings/completions stay private;
the public repo keeps abstract specs, schemas, hashes, and aggregate reports.
