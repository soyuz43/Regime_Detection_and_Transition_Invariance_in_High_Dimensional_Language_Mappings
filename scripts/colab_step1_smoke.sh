#!/usr/bin/env bash
set -euo pipefail

CHECKPOINT_ROOT="${1:-/content/drive/MyDrive/regime_detection_checkpoints}"
REPO_DIR="${2:-/content/regime_detection_fresh}"

cd "$REPO_DIR"
# Single HF Transformers backend; no vLLM dependency.
python -m pip install -q -e ".[model]"
python -m regime_detection.cli smoke-test --checkpoint-root "$CHECKPOINT_ROOT"
