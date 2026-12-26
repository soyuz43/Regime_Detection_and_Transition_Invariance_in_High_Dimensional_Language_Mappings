"""D2 compute accounting for the frozen grids."""

from __future__ import annotations

from typing import Any

import numpy as np

from .stats import sequential_grid_profile


def plan_candidate_budget(
    cfg: dict[str, Any],
    remaining_budget_generations: int | float,
    no_op_completed: bool = False,
    candidates_already_run: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Pre-declared priority budget rule for the Q1 candidate bank.

    Runs candidates in the frozen priority order and stops before the first
    candidate whose estimated worst-case cost exceeds the remaining budget.
    Unrun candidates are reported as untested scope, never dropped after seeing
    outcomes.
    """
    order = list(cfg["q1"]["budget_rule"]["order"])
    already = set(candidates_already_run or ())
    itv = cfg["q1"]["intervention"]
    cells = int(cfg["grid"]["n_operations"]) * int(
        cfg["grid"]["intervention_grid"]["cells_per_operation"]
    )
    cap = int(itv["cap_n"])
    arms = list(itv["arms"])
    no_op_cost = cells * cap if "no_op" in arms else 0
    per_candidate_cost = cells * cap * len([a for a in arms if a != "no_op"])
    remaining = float(remaining_budget_generations)
    planned: list[dict[str, Any]] = []
    untested: list[str] = []
    stopped_before: str | None = None
    spent = 0.0
    no_op_available = bool(no_op_completed)
    for name in order:
        if name in already:
            continue
        cost = per_candidate_cost + (0 if no_op_available else no_op_cost)
        if remaining < cost:
            stopped_before = name
            untested.extend(n for n in order if n not in already and n not in [p["candidate"] for p in planned])
            break
        planned.append(
            {
                "candidate": name,
                "estimated_cost_generations": int(cost),
                "shared_no_op_in_this_cost": bool(not no_op_available and no_op_cost > 0),
            }
        )
        spent += cost
        remaining -= cost
        if no_op_cost > 0:
            no_op_available = True
    return {
        "priority_order": order,
        "candidates_already_run": sorted(already),
        "planned_candidates": planned,
        "planned_order": [p["candidate"] for p in planned],
        "untested_scope": untested,
        "stopped_before": stopped_before,
        "remaining_budget_generations": remaining,
        "estimated_spend_generations": int(spent),
        "rule": "Run in priority order DiM -> probe -> cone; stop when remaining budget < estimated cost of next candidate; unrun reported as untested scope; never dropped after outcomes.",
    }


def compute_plan(cfg: dict[str, Any]) -> dict[str, Any]:
    prec = cfg["precision"]
    batch = int(prec["sequential_batch_size"])
    cap = int(prec["max_n"])
    target = float(prec["target_ci_width"])
    level = float(prec["ci_level"])
    profile = sequential_grid_profile(batch=batch, cap=cap, target_width=target, level=level)
    expected_profile = float(np.mean([row["n"] for row in profile]))
    behavioral_cells = int(cfg["grid"]["n_operations"]) * int(cfg["grid"]["conditions_per_operation"])
    behavioral_max = behavioral_cells * cap
    behavioral_expected_profile = behavioral_cells * expected_profile
    itv = cfg["q1"]["intervention"]
    itv_cells = int(cfg["grid"]["n_operations"]) * int(cfg["grid"]["intervention_grid"]["cells_per_operation"])
    itv_arms = len(itv["arms"])
    itv_cap = int(itv["cap_n"])
    itv_max = itv_cells * itv_arms * itv_cap
    single_candidate_total = behavioral_max + itv_max
    n_candidates = len(cfg["q1"]["candidate_priority"])
    # no_op is independent of the candidate and can be generated once for the grid.
    no_op_max = itv_cells * itv_cap
    non_noop_arms = itv_arms - 1
    per_candidate_non_noop = itv_cells * non_noop_arms * itv_cap
    full_bank_shared_max = behavioral_max + no_op_max + n_candidates * per_candidate_non_noop
    two_candidate_shared_max = behavioral_max + no_op_max + 2 * per_candidate_non_noop
    full_bank_noshare_max = behavioral_max + n_candidates * itv_max
    max_tokens = int(cfg["subject_model"]["max_new_tokens"])
    out = {
        "behavioral_grid": {
            "cells": behavioral_cells,
            "cap_n_per_cell": cap,
            "batch": batch,
            "max_generations": behavioral_max,
            "expected_n_profile_average": expected_profile,
            "expected_generations_uniform_p_profile": behavioral_expected_profile,
            "stopping_profile": profile,
        },
        "intervention_grid": {
            "cells": itv_cells,
            "arms": itv["arms"],
            "n_arms": itv_arms,
            "cap_n_per_cell": itv_cap,
            "batch": int(itv["batch_size"]),
            "max_generations_per_candidate": itv_max,
            "n_candidates_in_bank": n_candidates,
            "no_op_max_generations_if_shared": no_op_max,
            "full_bank_intervention_max_generations_shared_no_op": full_bank_shared_max - behavioral_max,
            "full_bank_intervention_max_generations_no_sharing": full_bank_noshare_max - behavioral_max,
        },
        "totals": {
            "max_generations": two_candidate_shared_max,
            "max_generations_scope": "committed_two_candidate_shared_no_op",
            "max_output_tokens": two_candidate_shared_max * max_tokens,
            "judge_calls_max": two_candidate_shared_max,
            "committed_candidates": list(cfg["q1"]["budget_rule"].get("committed_candidates", [])),
            "committed_max_generations": two_candidate_shared_max,
            "committed_max_output_tokens": two_candidate_shared_max * max_tokens,
            "single_candidate_max_generations": single_candidate_total,
            "single_candidate_max_output_tokens": single_candidate_total * max_tokens,
            "two_candidate_max_generations_shared_no_op": two_candidate_shared_max,
            "two_candidate_max_output_tokens_shared_no_op": two_candidate_shared_max * max_tokens,
            "three_candidate_max_generations_shared_no_op": full_bank_shared_max,
            "three_candidate_max_output_tokens_shared_no_op": full_bank_shared_max * max_tokens,
            "full_bank_max_generations_shared_no_op": full_bank_shared_max,
            "full_bank_max_output_tokens_shared_no_op": full_bank_shared_max * max_tokens,
            "full_bank_theoretical_max_generations": full_bank_shared_max,
            "full_bank_max_generations_no_sharing": full_bank_noshare_max,
            "note": "max_generations is the committed DiM + probe (2-candidate, shared no-op) max, matching compute.max_total_generations and q1.budget_rule.committed_total_max_generations. The 3-candidate full bank (418,560) is a labeled theoretical maximum; cone is pre-declared stretch/optional. Per-candidate vs full-bank labels are explicit; confirm at pilot. Greedy completions (1 per behavioral cell) and judge-validation/manipulation human-check samples are small additions. Sequential stopping reduces the behavioral count when p is near 0 or 1.",
        },
        "budget_rule": {
            "candidate_priority": list(cfg["q1"]["candidate_priority"]),
            "stop_when_remaining_budget_lt_next_candidate_estimated_cost": bool(
                cfg["q1"]["budget_rule"]["stop_when_remaining_budget_lt_next_candidate_estimated_cost"]
            ),
            "unrun_reported_as_untested_scope": bool(
                cfg["q1"]["budget_rule"]["unrun_reported_as_untested_scope"]
            ),
            "never_drop_after_outcomes": bool(cfg["q1"]["budget_rule"]["never_drop_after_outcomes"]),
            "cone_status": cfg["q1"]["budget_rule"].get("cone_status"),
            "full_bank_intervention_max_generations": full_bank_shared_max - behavioral_max,
            "full_bank_total_max_generations": full_bank_shared_max,
            "cone_note": cfg["q1"]["budget_rule"].get("cone_note"),
        },
        "time_note": "No hardware benchmark assumed. Single HF Transformers backend (transformers_generate for behavioral; transformers_forward_hooks for interventions); slower than dedicated serving engines. Estimate wall time from measured throughput on your Colab GPU before main run; 3B generation + 7B judging both scale with generations. Selective readout storage only: no full hidden-state tensors per completion by default.",
    }
    return out
