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

**Open before main freeze:** `annotation.rater_branch` (1 = two independent humans; 2 = one human, two randomized passes ≥14 days apart). The spec is frozen; the analysis implements both branches and the main-run freeze refuses to pass until the branch is set.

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
```

### Quickstart

```bash
pip install -e .
regime-detection validate-config
regime-detection compute-plan --out compute_plan.json

# after writing the 40-operation dataset (see docs/DATA_SCHEMA.md)
regime-detection build-grid --operations data/operations.jsonl --out data/conditions.jsonl --folds
regime-detection freeze --mode pilot --out manifests/freeze_v1.json
```

Model-facing code (`SubjectModel`, `WithholdingJudge`, `extract_residuals`, hooks) needs `torch` and `transformers` and is imported lazily; the statistics and instrument tests run with numpy/scipy only.

### Tests

```bash
python -m pytest -q
```

37 tests cover arithmetic invariants (416/32, 224/32), grid shape, branch handling, judge gates, error propagation, manipulation pipeline and degraded flags, H2–H4, Q1(a)–(c) decision rules, and Q2 equivalence/nesting.

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.
