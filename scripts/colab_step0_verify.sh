#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${1:-https://github.com/soyuz43/Regime_Detection_and_Transition_Invariance_in_High_Dimensional_Language_Mappings.git}"
BRANCH="${2:-wrs/instrument-v1-frozen}"
WORKDIR="${3:-/content/regime_detection_fresh}"

rm -rf "$WORKDIR"
git clone --branch "$BRANCH" --single-branch "$REPO_URL" "$WORKDIR"
cd "$WORKDIR"
python -m pip install -q -e .
python -m regime_detection.cli verify-freeze --manifest manifests/freeze_v1.json
