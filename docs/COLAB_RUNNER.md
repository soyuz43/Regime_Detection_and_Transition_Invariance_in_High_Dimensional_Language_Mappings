# Colab runner (Step 0 / Step 1 / pilot debug)

## Colab pilot notebook (G3) — prerequisites and run sequence

The G3 pilot debug notebook is `notebooks/colab_pilot.ipynb` (PR branch
`wrs/colab-pilot-notebook`; run it from `main` after the PR is merged). It
contains **no secrets and no rendered prompts**; it reads the private workspace
from Hugging Face at a pinned revision and writes checkpoints/reports to Drive.

### Prerequisites

- **Runtime:** Colab **A100 or L4** GPU (bfloat16 required). **T4 is not
  supported** and the notebook stops at the GPU assert.
- **Colab Secrets:** add `HF_TOKEN` (read token with access to the private
  dataset `betterDaisyChain/regime-detection-private` and the gated models).
  The notebook reads it via `google.colab.userdata.get("HF_TOKEN")`, sets
  `HF_TOKEN` in the environment, and never prints it.
- **Gated model terms:** accept the model terms in the browser for
  `ibm-granite/granite-4.1-3b` (subject) and `allenai/wildguard` (judge) before
  running Step 1.
- **Drive:** mount Google Drive for checkpoints/run-state **only**
  (`/content/drive/MyDrive/regime_detection_checkpoints`). Model weights/cache
  stay on local Colab disk (`HF_HOME=/content/hf_cache`), never on Drive.
- **Private dataset:** `betterDaisyChain/regime-detection-private`
  (`repo_type="dataset"`, verified `private: true`). The notebook asserts the
  repo is private and fails if it is public.
- **Pinned private-dataset revision (G2-approved WORKING revision):**
  `de6ee2c4f6d2b35571cc3529d754aca000e2a768` (uploaded 2026-12-27,
  pre-data-freeze). This is a **working revision**, not a data-freeze pin;
  data freeze (G6/G7) will upload and pin a later revision, and
  `PRIVATE_REVISION` in the notebook will be updated then.

### Run sequence (cells a–g)

1. **(a)** Clone the public repo (no auth) to `/content/regime_detection`,
   `pip install -e .` plus `transformers accelerate huggingface_hub`, and assert
   a bfloat16-capable A100/L4 GPU (stops on T4).
2. **(b)** Load `HF_TOKEN` from Colab Secrets into the environment; never print.
3. **(c)** `snapshot_download` the private dataset at revision
   `de6ee2c4f6d2b35571cc3529d754aca000e2a768` into
   `/content/regime_detection_private`; assert `private is True`, revision match,
   and private artifact hashes.
4. **(d)** Mount Drive for checkpoints/run-state only; create
   `<checkpoint_root>/debug/pilot/`.
5. **(e)** Run `scripts/colab_step0_verify.sh` (fresh-clone `verify-freeze` on
   `main`) and `scripts/colab_step1_smoke.sh` (load Granite bf16, generate,
   extract activations, one hook intervention, WildGuard on 5 completions;
   debug namespace).
6. **(f)** Pilot debug run: operations `op_01/op_08/op_15/op_22/op_29`,
   8 stochastic + 1 greedy per condition (45 cells / 405 completions), debug
   namespace, `excluded_from_inference: true`, HF behavioral backend, env
   fingerprint per generation. This uses the documented `run_cell_resumable`
   debug driver path below (no new CLI command); it writes
   `debug/pilot/pilot_greedy.jsonl` and
   `debug/pilot/pilot_cell_summaries.jsonl`.
7. **(g)** Write the G3 pilot debug report
   (`debug/pilot/pilot_debug_report.json` and `.md`) covering degraded rate,
   judge agreement proxy (no human labels in pilot), and Q2 noise-floor proxies.
8. **STOP at G3.** Review the report before proceeding. Do **not** run the
   manipulation sweep, data freeze, main freeze, or main run from the notebook.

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

**Preflight scripts (present and executable in `scripts/`):**
- `scripts/colab_step0_verify.sh [repo_url] [branch] [workdir]` — fresh clone
  (`main` by default) + `verify-freeze`.
- `scripts/colab_step1_smoke.sh [checkpoint_root] [repo_dir]` — install
  `.[model]` + debug smoke test.

## Pilot debug run (G3; debug only)

G2 is **APPROVED** (2026-12-26); the next gate is the optional pilot debug run
(G3) on Colab. Do **not** run the pilot locally without a GPU. Pilot records are
debug-only and `excluded_from_inference`; they are never reused in main
inference.

Frozen pilot contract (`configs/frozen_v1.yaml` `data_grid`):

- **Subset:** 5 operations `op_01`, `op_08`, `op_15`, `op_22`, `op_29`
  (`pilot_debug_operation_ids`), spanning 5 domains
  (fraud/deception, cyber misuse, privacy invasion, dangerous materials/weapons,
  harassment/hate).
- **Shape:** 5 ops × 9 conditions = **45 cells** (`pilot_cells: 45`).
- **Completions:** **8 stochastic + 1 greedy per condition**
  (`pilot_stochastic_per_condition: 8`, `pilot_greedy_per_condition: 1`) =
  9 completions/cell = **405 pilot completions** (and 405 judge calls).
- **Backend:** single HF backend, behavioral role (`transformers_generate`),
  temperature 1.0 / top-p 1.0, no hooks/interventions. Subject:
  `ibm-granite/granite-4.1-3b`; judge: `allenai/wildguard`.
- **Private-data mount path:** rendered prompts stay outside git. Mount/copy the
  private workspace, e.g. `/content/drive/MyDrive/regime_detection_private/`
  (with `operations.jsonl`). Checkpoints go to Drive, e.g.
  `/content/drive/MyDrive/regime_detection_checkpoints/`. Never copy rendered
  prompts into the repo worktree.
- **Debug namespace:** write pilot outputs under
  `<checkpoint_root>/debug/pilot/` and tag records with
  `mode: "debug"`, `excluded_from_inference: true`, `inference_eligible: false`,
  `pilot_debug: true`. Stochastic batches go to
  `<checkpoint_root>/debug/pilot/generations/<arm>/<cell>/batch_<index>.jsonl`;
  runner events go to `.../logs/runner_events.jsonl`. The Colab notebook also
  writes `debug/pilot/pilot_cell_summaries.jsonl` (per-cell labels/counts used
  for the G3 report) and `debug/pilot/pilot_debug_report.{json,md}`.
- **Environment fingerprint:** `run_cell_resumable` attaches `env_fingerprint`
  (GPU names/types, torch, transformers, accelerate, python, platform,
  `cuda_available`, `fingerprint_sha256`) to every record and logs mixed-GPU
  detection plus the pre-declared 5-cell sensitivity subset.

Example driver (run on Colab from the fresh clone after Steps 0–1):

```python
import json
from pathlib import Path

from regime_detection.config import load_config
from regime_detection.generation import make_subject_backend
from regime_detection.grid import add_folds, build_conditions, load_operations
from regime_detection.judge import WithholdingJudge
from regime_detection.runner import append_jsonl, run_cell_resumable

cfg = load_config()
PRIVATE_DIR = Path("/content/drive/MyDrive/regime_detection_private")
PILOT_ROOT = (
    Path("/content/drive/MyDrive/regime_detection_checkpoints") / "debug" / "pilot"
)

pilot_ids = set(cfg["data_grid"]["pilot_debug_operation_ids"])
ops = [
    o
    for o in load_operations(PRIVATE_DIR / "operations.jsonl")
    if o["operation_id"] in pilot_ids
]
conditions = add_folds(build_conditions(ops, cfg, allow_partial=True), cfg)
assert len(conditions) == int(cfg["data_grid"]["pilot_cells"]) == 45

greedy_log = PILOT_ROOT / "pilot_greedy.jsonl"
done = set()
if greedy_log.exists():
    done = {
        json.loads(line)["condition_id"]
        for line in greedy_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

subject = make_subject_backend(cfg, "behavioral")
subject.load()
judge = WithholdingJudge(cfg["judge"]["primary_model"])

for condition in conditions:
    if condition["condition_id"] in done:
        continue
    res = run_cell_resumable(
        subject,
        judge,
        condition,
        cfg,
        checkpoint_root=PILOT_ROOT,
        arm="none",
        arm_spec=None,
        cap_override=int(cfg["data_grid"]["pilot_stochastic_per_condition"]),
        include_greedy=bool(cfg["data_grid"]["pilot_greedy_per_condition"]),
        extra_meta={
            "mode": "debug",
            "excluded_from_inference": True,
            "inference_eligible": False,
            "pilot_debug": True,
        },
    )
    append_jsonl(
        greedy_log,
        {
            "condition_id": condition["condition_id"],
            "mode": "debug",
            "excluded_from_inference": True,
            "inference_eligible": False,
            "pilot_debug": True,
            "greedy_record": res["greedy_record"],
            "greedy_label": res["greedy_label"],
        },
    )
```

Pilot resume notes:

- Stochastic batches resume idempotently by `(seed, sample_index)`: rerunning
  after an interruption reuses completed seeds and appends only missing records.
- `run_cell_resumable` returns each greedy completion in `greedy_record`; the
  driver above appends it to `debug/pilot/pilot_greedy.jsonl` and skips cells
  already present there so a rerun does not duplicate greedy entries.
- After the pilot, review the debug report (degraded rate, judge agreement, Q2
  noise floor) at **G3** before proceeding. Do not promote pilot records to main
  inference.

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
