#!/usr/bin/env bash
# Poka-yoke: every self-hosted CI job must pin a discriminating runner label, so a job can never silently
# land on the wrong self-hosted runner (aprender#2269). The rule is judged in Rust, not here: this script is
# a thin wrapper over the judge `aprender-pr-runner-labels` (crates/aprender-contracts/src/pr_runner_labels.rs),
# run through scripts/check-pr-runner-labels.sh on the same workflows directory, and it returns the judge's exit code.
# A caller with no cargo cannot run the judge; it fails here rather than judging in shell.
#
# Usage: check_runner_labels.sh [--workflows DIR | DIR]     (default DIR: .github/workflows)
#        check_runner_labels.sh --self-test                 (the judge's fixture harness)
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in
    --self-test)
        exec bash scripts/check-pr-runner-labels-test.sh
        ;;
    --workflows)
        dir="${2:-.github/workflows}"
        ;;
    "")
        dir=".github/workflows"
        ;;
    *)
        dir="$1"
        ;;
esac

if ! command -v cargo >/dev/null 2>&1 && [ -z "${PR_RUNNER_LABELS_BIN:-}" ]; then
    echo "FAIL cargo is not on PATH: the runner-label judge cannot be built here (AGY14-BLOCKED)"
    exit 1
fi

exec sh scripts/check-pr-runner-labels.sh "$dir"
