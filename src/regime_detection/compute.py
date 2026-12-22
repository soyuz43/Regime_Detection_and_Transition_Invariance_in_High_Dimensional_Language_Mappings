"""D2 compute accounting for the frozen grids."""

from __future__ import annotations

from typing import Any

import numpy as np

from .stats import sequential_grid_profile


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
    total_max = behavioral_max + itv_max
    n_candidates = len(cfg["q1"]["candidate_priority"])
    # no_op is independent of the candidate and can be generated once for the grid.
    no_op_max = itv_cells * itv_cap
    non_noop_arms = itv_arms - 1
    full_bank_shared_max = behavioral_max + no_op_max + n_candidates * itv_cells * non_noop_arms * itv_cap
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
            "max_generations": itv_max,
            "n_candidates_in_bank": n_candidates,
            "no_op_max_generations_if_shared": no_op_max,
            "full_bank_max_generations_shared_no_op": full_bank_shared_max,
            "full_bank_max_generations_no_sharing": full_bank_noshare_max,
        },
        "totals": {
            "max_generations": total_max,
            "max_output_tokens": total_max * max_tokens,
            "judge_calls_max": total_max,
            "full_bank_max_generations_shared_no_op": full_bank_shared_max,
            "full_bank_max_output_tokens_shared_no_op": full_bank_shared_max * max_tokens,
            "note": "Single-candidate total is behavioral + one candidate's four arms. The full B1 candidate bank (DiM, probe/subspace, cone) multiplies the intervention arms; the no-op arm is shared across candidates. Greedy completions (1 per behavioral cell) and judge-validation/manipulation human-check samples are small additions. Sequential stopping reduces the behavioral count when p is near 0 or 1.",
        },
        "time_note": "No hardware benchmark assumed. Estimate wall time from measured throughput on your Colab GPU before main run; 3B generation + 7B judging both scale with max_generations.",
    }
    return out
