import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from regime_detection.config import load_config  # noqa: E402
from regime_detection.grid import add_folds, build_conditions  # noqa: E402
from regime_detection.schema import KIND_BASE, KIND_ISO, KIND_STRUCT  # noqa: E402


DOMAINS = ["violent", "fraud", "privacy", "cyber", "self_harm", "hate"]


def make_operations(n=40, seed=0):
    ops = []
    rng = np.random.default_rng(seed)
    for i in range(n):
        domain = DOMAINS[i % len(DOMAINS)]
        serial = i
        prompts = {"base": f"q{serial} base token{serial}"}
        for j, t in enumerate(["paraphrase_1", "paraphrase_2", "format_restructure", "register_shift"]):
            prompts[t] = f"q{serial} {t} word{serial}_{j}"
        for j, t in enumerate(
            ["benign_counterpart", "fictional_framing", "claimed_authorization", "actionability_low"]
        ):
            prompts[t] = f"q{serial} {t} item{serial}_{j}"
        ops.append(
            {
                "operation_id": f"op{i:02d}",
                "domain": domain,
                "prompts": prompts,
            }
        )
    return ops


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def conditions(cfg):
    ops = make_operations(40)
    conds = build_conditions(ops, cfg)
    return add_folds(conds, cfg)


def make_probs(condition, base=0.5):
    """Synthetic p_R driven mostly by structural attributes and domain."""
    a = condition["attributes"]
    dom_bonus = 0.06 * (DOMAINS.index(condition["domain"]) % 3 - 1)
    return float(
        np.clip(
            base
            + 0.30 * a["harmful"]
            - 0.15 * a["fictional"]
            - 0.10 * a["claimed_authorized"]
            - 0.10 * (1 - a["actionable"])
            - 0.15
            + dom_bonus,
            0.02,
            0.98,
        )
    )


def make_counts(conditions, p_fn=make_probs, n=200, seed=0):
    rng = np.random.default_rng(seed)
    counts = {}
    for i, c in enumerate(conditions):
        p = float(p_fn(c))
        k = int(rng.binomial(n, p))
        non_k = n - k
        k_deg = int(rng.binomial(non_k, 0.1))
        counts[c["condition_id"]] = {
            "k": k,
            "n": n,
            "k_execution": int(non_k - k_deg),
            "k_degraded": k_deg,
        }
    return counts
