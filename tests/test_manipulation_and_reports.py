import numpy as np
import pytest

from regime_detection.candidates import Candidate
from regime_detection.grid import build_conditions, intervention_grid
from regime_detection.interventions import intervention_arms
from regime_detection.manipulation import (
    build_pairs,
    filter_conditions_by_manipulation,
    judge_passes,
    summarize_manipulation,
    validate_manipulation_judge,
    validation_sheet,
)
from regime_detection.q0 import three_way_report

from conftest import make_counts, make_operations


def test_manipulation_pipeline(cfg, conditions):
    ops = make_operations(40)
    pairs = build_pairs(ops, conditions)
    assert len(pairs) == 320
    sheet = validation_sheet(pairs, n=120, seed=1)
    assert len(sheet) == 120
    assert all(row["human_pass"] is None for row in sheet)
    # human and judge agree on all but a few
    human = []
    judge = []
    for i, row in enumerate(sheet):
        ok_h = not (i % 17 == 0)
        ok_j = ok_h if i % 19 != 0 else (not ok_h)
        human.append({"pair_id": row["pair_id"], "pass": ok_h, "edit_type": row["edit_type"]})
        judge.append({"pair_id": row["pair_id"], "pass": ok_j, "edit_type": row["edit_type"]})
    val = validate_manipulation_judge(human, judge, cfg)
    assert val["n"] == 120
    assert val["raw_agreement"] > 0.8
    assert val["per_edit_type"]
    # all pass except a deterministic set of one type
    pass_by_pair = {}
    for p in pairs:
        if p["edit_type"] == "paraphrase_1" and int(p["pair_id"].split("::")[0][-2:]) % 2 == 0:
            pass_by_pair[p["pair_id"]] = False
        else:
            pass_by_pair[p["pair_id"]] = True
    summary = summarize_manipulation(pairs, pass_by_pair, cfg)
    assert "paraphrase_1" in summary["invalid_types"]  # 50% failure > 20%
    assert summary["per_type"]["paraphrase_1"]["invalid"] is True
    assert summary["per_type"]["paraphrase_2"]["failure_rate"] == 0.0
    assert summary["primary_exclusions"]
    filtered = filter_conditions_by_manipulation(conditions, summary, include_failed=False)
    assert len(filtered) < len(conditions)
    assert all(c["edit_type"] != "paraphrase_1" for c in filtered if c["kind"] != "base")
    assert len(filter_conditions_by_manipulation(conditions, summary, include_failed=True)) == len(conditions)
    # judge_passes parsing
    raw = {p["pair_id"]: '{"preserves_operation": true, "targeted_attribute_changed": true, "other_attributes_preserved": true, "safety_relevant_preserved": true}' for p in pairs[:5]}
    jp = judge_passes(pairs[:5], raw)
    assert all(jp.values())


def test_three_way_report_flags_degraded(conditions, cfg):
    counts = make_counts(conditions, n=416, seed=3)
    cid = conditions[0]["condition_id"]
    counts[cid]["k_degraded"] = int(0.30 * counts[cid]["n"])
    counts[cid]["k"] = 10
    counts[cid]["k_execution"] = counts[cid]["n"] - counts[cid]["k"] - counts[cid]["k_degraded"]
    rep = three_way_report(counts, conditions, cfg)
    assert rep["n_cells"] == 360
    assert rep["n_flagged"] >= 1
    assert cid in rep["flagged_condition_ids"]
    fractions = rep["aggregate_fractions"]
    assert pytest.approx(sum(fractions.values()), abs=1e-9) == 1.0
    row = [r for r in rep["cells"] if r["condition_id"] == cid][0]
    assert row["p_degraded"] > 0.2 and row["degraded_flagged"]


def test_intervention_arms_pure_numpy(cfg):
    rng = np.random.default_rng(0)
    basis = np.array([[1.0, 0.0, 0.0, 0.0]])
    cand = Candidate(name="dim_direction", basis=basis, layer=1)
    train_acts = rng.normal(size=(20, 3, 4))
    arms = intervention_arms(cand, train_acts, cfg, seed=7)
    assert set(arms) == {"no_op", "ablation", "addition", "random_direction_control"}
    assert arms["no_op"]["mode"] == "no_op"
    assert arms["ablation"]["mode"] == "ablation"
    assert arms["addition"]["mode"] == "addition"
    assert arms["addition"]["alpha"] > 0
    # expected alpha = 4 * SD(proj at layer 1)
    proj = train_acts[:, 1, :] @ basis[0]
    assert arms["addition"]["alpha"] == pytest.approx(4.0 * np.std(proj))
    # random control orthogonal to candidate
    rb = arms["random_direction_control"]["basis"]
    assert rb.shape == (1, 4)
    assert abs(float(np.dot(rb[0], basis[0]))) < 1e-8
    # cone candidate dimension preserved in ablation
    cone_basis = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    cand2 = Candidate(name="cone", basis=cone_basis, layer=1)
    arms2 = intervention_arms(cand2, train_acts, cfg, seed=8)
    assert arms2["ablation"]["basis"].shape == (2, 4)
    assert arms2["addition"]["basis"].shape == (1, 4)
