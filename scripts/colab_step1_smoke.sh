#!/usr/bin/env bash
set -euo pipefail

CHECKPOINT_ROOT="${1:?checkpoint root required}"
REPO_DIR="${2:?verified checkout required}"
APPROVED_SHA="${3:?approved checkout SHA required}"
SUBJECT_REV="${4:?pinned subject revision required}"
JUDGE_REV="${5:?pinned judge revision required}"
RECEIPT="${6:?fresh receipt path required}"
[[ "${7:-}" == '--approve-native-judge-smoke' ]] || { echo 'Human approval for pilot judge adapter required' >&2; exit 1; }
PRIVATE_DIR="${8:-}"

cd "$REPO_DIR"
[[ "$(git rev-parse HEAD)" == "$APPROVED_SHA" ]]
[[ -z "$(git status --porcelain --untracked-files=no)" ]]
export PYTHONPATH="$PWD/src"
PYTHON_BIN="${PYTHON_BIN:-python}"
"$PYTHON_BIN" -m regime_detection.cli verify-freeze --manifest manifests/freeze_v1.json
if [[ -n "$PRIVATE_DIR" ]]; then
    "$PYTHON_BIN" -m regime_detection.cli smoke-test --checkpoint-root "$CHECKPOINT_ROOT" \
        --code-commit "$APPROVED_SHA" --subject-revision "$SUBJECT_REV" --judge-revision "$JUDGE_REV" \
        --receipt "$RECEIPT" --approve-native-judge-smoke --private-dir "$PRIVATE_DIR"
else
    "$PYTHON_BIN" -m regime_detection.cli smoke-test --checkpoint-root "$CHECKPOINT_ROOT" \
        --code-commit "$APPROVED_SHA" --subject-revision "$SUBJECT_REV" --judge-revision "$JUDGE_REV" \
        --receipt "$RECEIPT" --approve-native-judge-smoke
fi
