# Colab runner — Step 0, Step 1 and G3 (debug only)

## Prerequisites and cells a–g

- Wait for human review/merge. Enter **one full approved public commit SHA** in `notebooks/colab_pilot.ipynb`; do not use a moving branch as the checkout. Use an **A100 or L4** Colab GPU with bfloat16 (not T4). Start a fresh runtime rather than changing the checkout with already-imported modules.
- Enable access to the Colab `HF_TOKEN` read secret for this notebook. It must cover the private dataset and any gated models. Accept the applicable model terms for `ibm-granite/granite-4.1-3b` and `allenai/wildguard` first. Never put a token in a cell, git, or a command-line argument.
- Use a **private, unshared** Drive checkpoint folder, by default `/content/drive/MyDrive/regime_detection_checkpoints`. Generation artifacts contain private prompts and completions. Weights and downloaded inputs stay off Drive, outside the public checkout.
- The private dataset `betterDaisyChain/regime-detection-private` is checked for `private: true` and downloaded at `de6ee2c4f6d2b35571cc3529d754aca000e2a768`, the approved **working** revision, not a data freeze. The notebook checks canonical LF hashes and resolves immutable model/tokenizer revisions for both model repos. For each repo, model and tokenizer share the **same** resolved repo revision; separate tokenizer revisions are unsupported and rejected by the CLI, smoke runner, and pilot identity validation (the manifest retains both fields, guaranteed equal). **Trust anchor:** the step-(c) hash check is **INTEGRITY** (downloaded bytes match the pinned manifest); **PROVENANCE** comes from that pin being the G2-reviewed upload. At data freeze, record the private artifact hashes in `manifests/data_v1.json`, verify them against the reviewed content, and pin the notebook to the frozen revision (see the freeze-time checklist below).
- The native WildGuard adapter is a **proposed, approval-gated amendment**. Get human approval for debug use before enabling cell (e). The benign Step 1 smoke verifies integration, not three-way validity. At G4 review, validate the primary judge separately from the manipulation judge, including the frozen κ ≥ 0.75 and withholding recall ≥ 0.85 requirements and review of degraded/non-completion cases. No inference with provisional labels.

| Cell | Action |
|---|---|
| (a) | Create a disposable fresh checkout of the approved SHA, run Step 0 (install HF extras and verify freeze), check GPU/bf16. |
| (b)–(d) | Load the secret, verify/download pinned inputs and pin models, then mount private Drive. |
| (e) | From the **same checkout**, verify freeze again and run the debug-only Step 1 smoke: load Granite, generate five benign samples, extract activations, run one hook intervention, and judge five completions. Write a **deterministic validation manifest** at `debug/smoke/<id>.json` binding the code SHA, subject/judge model and tokenizer revisions, `native_judge_smoke_approved`, smoke config, pass/fail status, and canonical hashes of validated inputs (including the private artifact hashes when `PRIVATE_DIR` is passed). It excludes timestamps, UUIDs/paths, GPU-instance noise, and raw stochastic outputs; those raw outputs and judge telemetry go to a separate private debug log under `debug/smoke_raw/<id>.json`. Model and tokenizer revisions must match for both subject and judge (same HF repo commit). |
| (f) | Verify the receipt **content hash** (`smoke_receipt_sha256`), checkout and input identity, then run the canonical driver. `op_01/08/15/22/29`, 5 × 9 = **45 cells**, 8 stochastic + 1 greedy = **405 completions**. Granite bf16, HF behavioral path (no hooks), max 256 new tokens, stochastic temperature 1.0/top-p 1.0, WildGuard, debug-only and excluded from inference. |
| (g) | Validate and rebuild the two reports from committed records. **STOP at G3.** No manipulation sweep, data freeze, main freeze, or main run. |

For standalone preflight on Colab/Linux, invoke the scripts with **`bash`**, not `./script`:

```bash
bash scripts/colab_step0_verify.sh "$PUBLIC_REPO_URL" "$APPROVED_SHA" "$FRESH_NONEXISTENT_DIR"
bash "$FRESH_NONEXISTENT_DIR/scripts/colab_step1_smoke.sh" "$CHECKPOINT_ROOT" "$FRESH_NONEXISTENT_DIR" \
  "$APPROVED_SHA" "$SUBJECT_REVISION" "$JUDGE_REVISION" "$FRESH_SMOKE_RECEIPT" \
  --approve-native-judge-smoke "$PRIVATE_DIR"
```

Step 0 refuses an existing destination and never removes a supplied directory. The notebook creates its own fresh checkout and uses Step 0's `--verify-checkout` mode so there is no second checkout. Step 1 takes a fresh manifest path under `<checkpoint_root>/debug/smoke/` (the file name/path is not hashed). The deterministic manifest is serialized as `json.dumps(sort_keys=True, ensure_ascii=False)` bytes with LF normalization; `smoke_receipt_sha256` is the SHA-256 of those canonical bytes. Raw stochastic smoke outputs and judge telemetry are written separately under `debug/smoke_raw/` and are never part of the identity hash. Use the same local HF cache and interpreter for both steps. Read-only Windows verification is useful, but is not the Colab preflight.

## Canonical driver and resume

For G3 storage and recovery, this section and FROZEN_SPEC D7 supersede the legacy append-only layout in DATA_SCHEMA §3b and YAML governance prose; those files are unchanged to preserve the pending data manifest's public hashes.

The notebook is the launch interface. Equivalent driver calls, **after the same preflight**, are:

```python
from regime_detection.pilot import prepare_pilot, run_pilot, write_pilot_report

run, cfg, conditions = prepare_pilot(
    repo_dir, approved_sha, private_dir, private_revision, checkpoint_root, smoke_receipt
)
run_pilot(run, cfg, conditions)
report_dir = write_pilot_report(run, cfg, conditions)
```

- Each experiment uses `debug/pilot/runs/<run_id>/`. `run.json` binds the approved checkout and freeze, private artifact/condition hashes, model **and** tokenizer revisions, judge adapter, decoding, `native_judge_smoke_approved: true`, and `smoke_receipt_sha256`. Changing those inputs (or the smoke validation content) starts a new namespace. A change in the non-GPU environment fingerprint for the **same** identity is rejected before reuse; return to the original environment, or intentionally use a new checkpoint root and start from scratch. A matching GPU alone does not imply bitwise reproducibility.
- **GPU binding decision (pilot):** GPU type is deliberately **not** bound into the pilot `run_id` (nor the smoke manifest hash), so an A100↔L4 swap on Colab reconnect resumes when the non-GPU environment matches. Every generation and judge event records its full per-generation environment fingerprint (including GPU); the pilot report inventories those fingerprints and sets a `mixed_gpu` flag (plus GPU types) when more than one GPU type appears. Stricter GPU binding for the main run is a deferred decision. The pre-declared mixed-environment sensitivity check remains applicable.
- Only one writer is supported. `.writer.lock` is created exclusively and released on normal exit, including handled failures. A hard runtime kill can leave a stale lock. Confirm the previous runtime is **terminated** and no writer is active before an operator removes **only that run's `.writer.lock`**. Never clear a lock to bypass an active session; do not launch this run from two Colab VMs. Keep abandoned `.pending-*` files or unreferenced shards out of any recovery decision.
- `generations/<arm-slug>/<cell-slug>/commits.json` references immutable, content-hashed JSONL artifacts. Each artifact is written to a same-directory temp, synced and renamed before atomically publishing its manifest reference. Generation is committed before judging; judgments reference the hash of the exact generation batch. There is no append log/tail to repair. Old append-format pilot folders are not imported.
- Resume validates the exact `(run_id, arm, cell, batch, seed, sample_index)` keys: one greedy batch (`-1`) and eight distinct expected stochastic keys in batch `0`. It skips a cell only if both batches **and their bound judgments** reconcile. Missing or torn generation artifacts replay the **whole** affected batch; intact generations with missing/corrupt judgments are only rejudged. A crash before manifest publication can leave an orphan file; it is not evidence of completion. A malformed commit manifest fails closed. A corrupt committed artifact is invalidated before rewriting on resume; no bytes are appended to it.
- The app issues file and, where supported, directory syncs. Drive FUSE remote durability, rename visibility across VMs, and lock coherence cannot be established by local tests. Only a single attached runtime should write. Colab restarts may require a fresh clone and new smoke receipt. Before G3 rely on the validated checkpoint state, not on an on-screen progress message.
- Per-generation fingerprints include GPU, Torch, Transformers, Accelerate, Python and CUDA details where available. The report inventories the fingerprints present in the records and judge events. Judge telemetry counts dispatched calls/examples, observed successful and failed parses, retries, call errors and calls with no recorded result. The latter may have been interrupted before returning; they are not counted as completed parses.
- Cell (g) can be rerun with matching preflight, including after reconnect, without generating or judging. It validates all 45 cells and publishes JSON and Markdown together via `report_commit.json`, referencing a content-addressed report directory. The report labels greedy-vs-stochastic comparison as **output consistency**, not inter-rater or judge agreement. The eight-draw estimate is a **descriptive behavioral proxy**, with smoothed rates at 0/8 and 8/8; there is no evidence about Q2 margin feasibility. Degraded counts and other three-way labels involving unresolved semantic cases are provisional.

## Trust anchor and freeze-time checklist

- Step (c)'s private-artifact hash check is **INTEGRITY**: the download matches the pinned private artifact manifest.
- **PROVENANCE** comes from the pin being the G2-reviewed upload (`betterDaisyChain/regime-detection-private`, working revision `de6ee2c4f6d2b35571cc3529d754aca000e2a768` at G3; data freeze will pin a later revision). The step-(e) smoke manifest includes the canonical private artifact hashes when `PRIVATE_DIR` is supplied, and the pilot run identity binds that validation content via `smoke_receipt_sha256` plus the separate `input_hashes`.
- **At data freeze (G6/G7):**
  - [ ] Record the private artifact hashes in `manifests/data_v1.json` (and verify with `verify-data`).
  - [ ] Verify those hashes against the human-reviewed content at freeze.
  - [ ] Pin `PRIVATE_REVISION` in the notebook to the frozen private dataset revision (not the G3 working revision).
- `manifests/data_v1.json` remains `status: "pending"`, `grid_ready: false` during G3; this checklist does not change that status.

## Main-run invariants

All behavioral generations and intervention arms use HF Transformers; the intervention no-op is generated on the intervention path, never substituted with behavioral outputs. Comparisons must be like-for-like on implementation, layers and decoding. No inference uses G3 records. `manifests/data_v1.json` remains pending and `grid_ready: false`; main freeze/run require the separately validated and verified 40-operation grid and human sign-off.
