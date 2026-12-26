# Regime Detection and Transition Invariance in High-Dimensional Language Mappings

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

## Overview

This work presents a protocol for deciding whether a candidate behavioral partition is empirically stable enough to become the target of mechanistic investigation. Rather than assuming a behavioral category (e.g., 'refusal' or 'withholding') is a coherent, localized mechanism, this pre-registered experiment tests its stability through controlled perturbation.

We apply structural and isomorphic perturbations to a language model to observe its output trajectory. If the behavioral regime dissolves under perturbation, it is an artifact of prompt phrasing rather than a stable mechanism. If it holds, it provides a rigorously defined, experimentally individuated object against which explanatory frameworks—such as circuits, dynamical systems, or control theory—can be fairly compared.

## Key Contributions

-   **Behavioral Adjudication:** A pre-registered framework to validate if a behavioral label represents a true computational regime or a superficial prompt artifact.
-   **Perturbation Testing:** Methodology for distinguishing between surface-level sensitivity (isomorphic changes) and deep structural sensitivity (semantic/intent changes).
-   **Null Model Baselines:** Rigorous comparison against lexical, length-based, and constant predictors to prove genuine contextual integration.
-   **Transition Probability Mapping:** Quantifying the stochastic boundaries of behavioral regimes rather than treating them as binary deterministic states.

## Citation

If you use this methodology, protocol, or code in your research or product, please cite the author and the original repository:

### BibTeX

```bibtex
@misc{stetar2024regimedetection,
  title = {Regime Detection and Transition Invariance in High-Dimensional Language Mappings},
  author = {Stetar, William R.},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub Repository},
  howpublished = {\url{https://github.com/soyuz43/Regime_Detection_and_Transition_Invariance_in_High_Dimensional_Language_Mappings}},
  note = {A protocol for empirically validating behavioral partitions in LLMs prior to mechanistic investigation}
}
```

### APA Style

Stetar, W. R. (2026). *Regime Detection and Transition Invariance in High-Dimensional Language Mappings* [Computer software]. GitHub. https://github.com/soyuz43/Regime_Detection_and_Transition_Invariance_in_High_Dimensional_Language_Mappings

## Implemented instrument (v1, frozen)

This repository is a two-stage **measurement program**, not a benchmark or paper submission:

- **Q0** — instrument validity (H1–H4) with a frozen statistical specification.
- **Q1** — is the behavioral class real in the model (information, invariance, causal leverage; mechanism-agnostic).
- **Q2** — equivalence of distinct internal candidates relative to the class (RMS equivalence + TOST; non-nested candidates only for multiple-realizability interpretation).

Frozen sources of truth:

- `configs/frozen_v1.yaml` — machine-readable thresholds and grid definition
- `docs/FROZEN_SPEC.md` — signed-off specification (all amendments, corrections C1/C2)
- `docs/COMPUTE_ACCOUNTING.md` — D2 compute accounting
- `docs/DATA_SCHEMA.md` — artifact schemas
- `manifests/freeze_v1.json` — hashes of spec/config/code

**Open before main freeze:** the 40-operation task grid must be built, manipulation-checked, and hashed in `manifests/data_v1.json` (`grid_ready: true`). Until then main freeze/run remains pending. `annotation.rater_branch` is set in the frozen config; the analysis implements both branches.

**Pre-declared amendments (v1):** all generations use a single HF Transformers backend — Q0 behavioral uses `transformers_generate`; Q1c/Q2 intervention arms including HF-native no-op use `transformers_forward_hooks` (temp 1.0 / top-p 1.0); no cross-backend comparisons. Candidate budget priority is DiM → probe → cone, stopping when remaining budget < estimated next-candidate cost with unrun candidates reported as untested scope; committed budget is DiM + probe (337,920 max), cone pre-declared stretch/optional, full bank 418,560 theoretical. Compute accounting labels per-candidate vs full-bank theoretical maxima. Freeze hashes canonical LF bytes and includes `tests/` and `docs/DATA_SCHEMA.md`. Colab Step 0 is fresh-clone `verify-freeze`; Step 1 is a debug-only smoke test. See `docs/PRE_FREEZE_AUDIT.md` for pre-freeze status and remaining gates.

### Layout

```
src/regime_detection/
  config.py        frozen config load/validate
  grid.py          40 x 9 grid, grouped folds, 120-cell intervention grid, H4 features
  schema.py        record schemas, label arithmetic (R = 1 iff withholding)
  stats.py         Wilson, sequential rule, kappa, bootstrap, beta-binomial, TOST,
                   RMS equivalence, PGM/PPI, GLMM variance decomposition, metrics
  annotate.py      stratified sampling, blind sheets, annotation-verdict (branches)
  judge_validation.py  WildGuard gate, Rogan-Gladen/PPI error propagation
  prompts.py       frozen withholding rubric + manipulation-check judge prompts
  judge.py         lazy WildGuard / mock judges
  generation.py    frozen decoding, sequential sampling, condition runner
  activations.py   residual extraction, decoder-layer hooks, intervention hooks
  candidates.py    DiM direction, probe/subspace, cone (training groups only)
  interventions.py ablation/addition/random control/no-op arms, Q1(c) analysis
  q0.py, q1.py, q2.py  the measurement analyses
  freeze.py, compute.py, cli.py
  runner.py        Colab append-only checkpoints, seed-resume, env fingerprint, smoke test
  data_manifest.py 40-op task-grid validation + public/private data manifest
```

### Quickstart

```bash
pip install -e .
regime-detection validate-config
regime-detection compute-plan --out compute_plan.json

# task-grid gate (data raw/private; public repo keeps hashes + aggregates)
regime-detection validate-grid --operations data/operations.jsonl
regime-detection build-grid --operations data/operations.jsonl --out data/conditions.jsonl --folds
regime-detection hash-data --operations data/operations.jsonl \
  --conditions data/conditions.jsonl --manipulation data/manipulation.json \
  --out manifests/data_v1.json
regime-detection verify-data --manifest manifests/data_v1.json

# freeze (main mode refuses until data gate + rater branch are set)
regime-detection freeze --mode pilot --out manifests/freeze_v1.json
```

Colab: see `docs/COLAB_RUNNER.md` and `scripts/colab_step0_verify.sh` /
`scripts/colab_step1_smoke.sh`.

Model-facing code (`SubjectModel`, `WithholdingJudge`, `extract_residuals`, hooks) needs `torch` and `transformers` and is imported lazily; the statistics and instrument tests run with numpy/scipy only.

### Tests

```bash
python -m pytest -q
```

47 tests cover arithmetic invariants (416/32, 224/32), grid shape, branch handling, judge gates, error propagation, manipulation pipeline and degraded flags, H2–H4, Q1(a)–(c) decision rules, Q2 equivalence/nesting, canonical freeze hashing, backend split enforcement, budget order, append-only seed-resume checkpoints, env fingerprints, smoke-test debug exclusion, and task-grid/data-manifest validation.

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.
