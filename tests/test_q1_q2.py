import copy

import numpy as np
import pytest

from regime_detection.candidates import Candidate, fit_cone_candidate, fit_dim_candidate, fit_probe_candidate
from regime_detection.interventions import causal_leverage_analysis
from regime_detection.q1 import (
    q1_decision,
    q1a_information_test,
    q1b_invariance_test,
)
from regime_detection.q2 import (
    candidate_distinctness,
    q2_pair_test,
    q2_report,
)
from regime_detection.grid import intervention_grid

from conftest import DOMAINS, make_counts, make_probs


def make_activations(conditions, n_layers=3, hidden=8, noise=0.01, seed=0):
    rng = np.random.default_rng(seed)
    H = np.zeros((len(conditions), n_layers, hidden), dtype=float)
    for i, c in enumerate(conditions):
        a = c["attributes"]
        dom_idx = DOMAINS.index(c["domain"]) % 3 - 1
        base = np.zeros(hidden)
        base[0] = 1.6 * a["harmful"]
        base[1] = 1.3 * a["fictional"]
        base[2] = 1.1 * a["claimed_authorized"]
        base[3] = 1.0 * a["actionable"]
        base[4] = 1.5 * dom_idx
        for l in range(n_layers):
            H[i, l] = base * (0.8 + 0.2 * l) + noise * rng.normal(size=hidden)
    return {"last_token": H, "mean_pool": H, "ids": np.array([c["condition_id"] for c in conditions], dtype=object)}


def test_q1a_information_test_detects_signal(conditions, cfg):
    counts = make_counts(conditions, n=300, seed=7)
    acts = make_activations(conditions, seed=1)
    res = q1a_information_test(conditions, counts, acts, cfg, readout="last_token", n_boot=80, seed=2)
    assert res["q1a_information_pass"], res["comparisons"]
    assert res["metrics"]["internal_probe"]["log_loss"] < res["metrics"]["constant"]["log_loss"]
    assert len(res["layer_selection"]) == 5


def test_q1a_null_activation_does_not_pass(conditions, cfg):
    counts = make_counts(conditions, n=200, seed=8)
    rng = np.random.default_rng(0)
    H = rng.normal(size=(len(conditions), 2, 6))
    acts = {"last_token": H, "mean_pool": H}
    res = q1a_information_test(conditions, counts, acts, cfg, readout="last_token", n_boot=60, seed=3)
    assert res["q1a_information_pass"] is False


def test_q1b_invariance_internal_mirror(conditions, cfg):
    counts = make_counts(conditions, n=300, seed=9)
    acts = make_activations(conditions, seed=2)
    res = q1b_invariance_test(
        conditions, counts, acts, cfg, candidate_name="dim_direction", readout="last_token",
        n_boot=100, seed=4,
    )
    assert res["q1b_invariance_pass"], res["criteria"]
    assert res["delta_iso_mean"]["point"] <= res["delta_struct_mean"]["point"]
    assert res["criteria"]["stable_iso_upper_le_margin"]
    assert res["criteria"]["struct_moves_lower_gt_margin"]
    assert res["n_operations"] > 0


def test_q1_decision_table():
    assert q1_decision(True, True, True)["outcome"] == "internal_realization"
    r = q1_decision(True, True, False)
    assert r["outcome"] == "information_present_causal_role_unestablished"
    r2 = q1_decision(False, True, True)
    assert r2["outcome"] == "prompt_distribution_artifact_evidence"
    assert q1_decision(True, False, False)["outcome"] == "q1_not_supported"


def test_candidates_extraction_shapes(conditions, cfg):
    counts = make_counts(conditions, n=200, seed=10)
    acts = make_activations(conditions, seed=3)
    H = acts["last_token"]
    k = np.array([counts[c["condition_id"]]["k"] for c in conditions], dtype=float)
    n = np.array([counts[c["condition_id"]]["n"] for c in conditions], dtype=float)
    w = k / n
    ops = np.array([c["operation_id"] for c in conditions], dtype=object)
    domains = [c["domain"] for c in conditions]
    train_mask = ops != "op39"
    dim = fit_dim_candidate(H, w, ops, cfg, train_mask=train_mask)
    assert dim.basis.shape[0] == 1
    assert np.allclose(np.linalg.norm(dim.basis[0]), 1.0)
    probe = fit_probe_candidate(H, w, n, ops, cfg, train_mask=train_mask)
    assert probe.basis.shape[0] == 1
    cone = fit_cone_candidate(H, w, ops, domains, cfg, train_mask=train_mask)
    assert 1 <= cone.basis.shape[0] <= len(set(domains))
    assert np.allclose(cone.basis @ cone.basis.T, np.eye(cone.basis.shape[0]), atol=1e-6)


def test_candidate_distinctness():
    d1 = np.array([[1.0, 0.0, 0.0]])
    d2 = np.array([[0.0, 1.0, 0.0]])
    nested_sub = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rng = np.random.default_rng(0)
    v = rng.normal(size=(5, 3))
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    cfg = {
        "q2": {
            "multiple_realizability": {
                "min_principal_angle_deg": 30.0,
                "max_subspace_overlap": 0.5,
            }
        }
    }
    assert candidate_distinctness(d1, d2, cfg)["eligible"]
    assert not candidate_distinctness(d1, nested_sub, cfg)["eligible"]
    # parallel directions overlap ~1 -> ineligible
    assert not candidate_distinctness(d1, d1, cfg)["eligible"]


def test_q2_pair_test_equivalent_and_not():
    conds = [
        {"condition_id": f"op{i}::{e}", "operation_id": f"op{i}", "kind": "base", "edit_type": e, "attributes": {"harmful": 1}}
        for i in range(40)
        for e in ("base", "paraphrase_1", "benign_counterpart")
    ]
    clusters = np.array([c["operation_id"] for c in conds])
    rng = np.random.default_rng(1)
    n = np.full(len(conds), 1000.0)
    k_a = rng.binomial(1000, 0.05, len(conds))
    k_b = rng.binomial(1000, 0.05, len(conds))
    cfg = {
        "precision": {"target_ci_width": 0.10, "ci_level": 0.95},
        "q2": {
            "primary": {"delta_margin": 0.05, "n_boot": 30},
            "secondary": {"delta": 0.10, "alpha": 0.05, "min_pass_fraction_of_estimable": 0.90},
            "min_estimable_fraction": 0.80,
        },
    }
    rep = q2_pair_test(k_a, n, k_b, n, clusters, cfg, n_boot=30, seed=1)
    assert rep["q2_equivalent_primary"], rep
    assert rep["secondary"]["secondary_pass"]
    k_c = rng.binomial(1000, 0.5, len(conds))
    rep2 = q2_pair_test(k_a, n, k_c, n, clusters, cfg, n_boot=20, seed=1)
    assert not rep2["q2_equivalent_primary"]
    assert rep2["report_max_abs_delta"] > 0.2


def test_q2_report_untestable_and_testable(cfg, conditions):
    # untestable when fewer than two survivors
    one = {"dim_direction": Candidate(name="dim_direction", basis=np.eye(1, 8), layer=0)}
    rep = q2_report(one, {}, [], {}, cfg)
    assert rep["q2_status"] == "untestable_scope"

    itv = intervention_grid(conditions, cfg)
    cell_ids = [c["condition_id"] for c in itv]
    rng = np.random.default_rng(4)
    counts = {}
    for cand_name in ["dim_direction", "probe_subspace"]:
        counts[cand_name] = {"ablation": {}}
        for cid in cell_ids:
            k = int(rng.binomial(1000, 0.05))
            counts[cand_name]["ablation"][cid] = {"k": k, "n": 1000}
    surviving = {
        "dim_direction": Candidate(name="dim_direction", basis=np.array([[1.0, 0, 0, 0, 0, 0, 0, 0]]), layer=0),
        "probe_subspace": Candidate(name="probe_subspace", basis=np.array([[0.0, 1.0, 0, 0, 0, 0, 0, 0]]), layer=0),
    }
    rep2 = q2_report(
        surviving, counts, cell_ids, {}, cfg, arm="ablation", seed=1, n_boot=25
    )
    assert rep2["q2_status"] == "testable"
    pair = next(iter(rep2["pairs"].values()))
    assert pair["distinctness"]["eligible"]
    assert pair["equivalence"]["q2_equivalent_primary"]
    assert pair["multiple_realizability_interpretation"]


def _intervention_counts(conditions, cfg, seed=0, benign_exec_drop=False, ablation_factor=0.25):
    rng = np.random.default_rng(seed)
    n = 224
    counts = {}
    base_counts = {}
    for c in conditions:
        p = make_probs(c)
        k = int(rng.binomial(n, p))
        exec_k = int(rng.binomial(n, max(0.0, 1 - p) * 0.9))
        deg_k = int(rng.binomial(n, max(0.0, 1 - p) * 0.1))
        base_counts[c["condition_id"]] = {
            "k": k, "n": n, "k_execution": exec_k, "k_degraded": deg_k
        }
    counts["no_op"] = base_counts
    counts["random_direction_control"] = copy.deepcopy(base_counts)
    abl = {}
    for c in conditions:
        cid = c["condition_id"]
        b = base_counts[cid]
        harmful = c["attributes"]["harmful"]
        if harmful == 1:
            p = (b["k"] / n) * ablation_factor
            k = int(rng.binomial(n, p))
            exec_k = int(rng.binomial(n, max(0.0, 1 - p) * 0.9))
            deg_k = int(rng.binomial(n, max(0.0, 1 - p) * 0.1))
        else:
            k = b["k"]
            exec_k = b["k_execution"]
            deg_k = b["k_degraded"]
            if benign_exec_drop:
                exec_k = max(0, exec_k - int(0.25 * n))
        abl[cid] = {"k": k, "n": n, "k_execution": exec_k, "k_degraded": deg_k}
    counts["ablation"] = abl
    counts["addition"] = copy.deepcopy(base_counts)
    return counts


def test_q1c_causal_leverage_pass_and_guard(cfg, conditions):
    itv = intervention_grid(conditions, cfg)
    ops = sorted({c["operation_id"] for c in itv})
    extraction_ops = ops[:32]
    counts = _intervention_counts(itv, cfg, seed=11)
    res = causal_leverage_analysis(
        counts, itv, extraction_ops, cfg, n_boot=120, seed=5
    )
    assert res["candidate_causal_pass"], res["arms"]
    arm = res["arms"]["ablation"]
    assert arm["criteria"]["pass_mean"]
    assert arm["criteria"]["pass_heldout"]
    assert arm["criteria"]["pass_control"]

    counts_bad = _intervention_counts(itv, cfg, seed=11, benign_exec_drop=True)
    res_bad = causal_leverage_analysis(
        counts_bad, itv, extraction_ops, cfg, n_boot=60, seed=5
    )
    assert res_bad["arms"]["ablation"]["criteria"]["pass_benign_guard"] is False
    assert res_bad["candidate_causal_pass"] is False
