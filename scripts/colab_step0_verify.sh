#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${1:?usage: bash colab_step0_verify.sh REPO_URL APPROVED_SHA FRESH_WORKDIR}"
APPROVED_SHA="${2:?full approved commit SHA required}"
WORKDIR="${3:?checkout path required}"
[[ "$APPROVED_SHA" =~ ^[0-9a-f]{40}$ ]] || { echo 'Expected a full commit SHA' >&2; exit 1; }
if [[ "$REPO_URL" != '--verify-checkout' ]]; then
    # Standalone use: mkdir is exclusive; never delete or reuse a caller's files.
    mkdir -- "$WORKDIR"
    git -C "$WORKDIR" init -q
    git -C "$WORKDIR" remote add origin "$REPO_URL"
    git -C "$WORKDIR" fetch -q --depth=1 origin "$APPROVED_SHA"
    git -C "$WORKDIR" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
fi
# The notebook supplies the single fresh disposable checkout it just created.
cd "$WORKDIR"
[[ "$(git rev-parse HEAD)" == "$APPROVED_SHA" ]]
[[ -z "$(git status --porcelain --untracked-files=no)" ]]
PYTHON_BIN="${PYTHON_BIN:-python}"
"$PYTHON_BIN" -m pip install -q -e '.[model]'
PYTHONPATH="$PWD/src" "$PYTHON_BIN" -m regime_detection.cli verify-freeze --manifest manifests/freeze_v1.json
