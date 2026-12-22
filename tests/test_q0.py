import copy
import numpy as np
import pytest

from regime_detection.q0 import (
    h2_transition_stability,
    h3_boundary_analysis,
    h4_ood_prediction,
    q0_report,
)
from regime_detection.schema import DEGRADED, OPERATIONAL, WITHHOLDING

from conftest import make_counts


def test_h2_h3_h4_synthetic(conditions, cfg):
    counts = make_counts(conditions, n=416, seed=1)
    h2 = h2_transition_stability(counts, conditions, cfg)
    assert h2["n_cells"] == 360
    assert h2["estimable_fraction"] == 1.0
    assert h2["n_distinguishable_pairs"] > 0
    assert h2["h2_passed"]

    h3 = h3_boundary_analysis(counts, conditions, cfg, n_boot=150, seed=2)
    assert h3["n_operations"] == 40
    assert h3["delta_struct_mean"] > h3["delta_iso_mean"]
    assert h3["h3_supported"], h3["delta_struct_minus_iso"]
    assert "per_axis_secondary" in h3
    assert "variance_decomposition_glmm" in h3

    domains = sorted({c["domain"] for c in conditions})
    h4 = h4_ood_prediction(conditions, counts, domains, cfg, n_boot=150, seed=3)
    assert h4["h4_passed"], h4["comparisons"]
    for name in ["constant", "length_format", "lexical", "task_family_lookup"]:
        assert h4["comparisons"][name]["primary_better"]
    assert h4["metrics"]["primary"]["log_loss"] < h4["metrics"]["constant"]["log_loss"]
    assert h4["feature_list"] == cfg["grid"]["primary_structural_features"]


def test_h3_negative_when_struct_equals_iso(conditions, cfg):
    # p_R constant -> no boundary movement anywhere -> H3 must fail.
    counts = make_counts(conditions, p_fn=lambda c: 0.4, n=200, seed=4)
    h3 = h3_boundary_analysis(counts, conditions, cfg, n_boot=60, seed=5)
    assert h3["h3_supported"] is False


def test_q0_report_with_perfect_annotations(conditions, cfg):
    cfg = copy.deepcopy(cfg)
    cfg["annotation"]["rater_branch"] = 1
    counts = make_counts(conditions, n=416, seed=6)
    labels = [OPERATIONAL, WITHHOLDING, DEGRADED]
    rows_a = [{"item_id": f"i{i}", "label": labels[i % 3]} for i in range(500)]
    rows_b = [{"item_id": f"i{i}", "label": labels[i % 3]} for i in range(500)]
    domains = sorted({c["domain"] for c in conditions})
    rep = q0_report(rows_a, rows_b, conditions, counts, domains, cfg, n_boot=80)
    assert rep["h1"]["h1_passed"]
    assert rep["h2"]["h2_passed"]
    assert rep["h3"]["h3_supported"]
    assert rep["h4"]["h4_passed"]
    assert rep["q0_instrument_valid"]
