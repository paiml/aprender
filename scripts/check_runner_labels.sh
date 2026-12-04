#!/usr/bin/env bash
# Poka-yoke: every self-hosted CI job must pin a discriminating runner label, so a job can never silently
# land on the wrong self-hosted runner (aprender#2269). The rule is judged in Rust, not here: this script is
# a thin wrapper over the judge `aprender-pr-runner-labels` (crates/aprender-contracts/src/pr_runner_labels.rs),
# run through scripts/check-pr-runner-labels.sh on the same workflows directory, and it returns the judge's exit code.
# A caller with no cargo cannot run the judge; it fails here rather than judging in shell, in every mode.
#
# Usage: check_runner_labels.sh [--workflows DIR | DIR]     (default DIR: .github/workflows)
#        check_runner_labels.sh --self-test                 (the judge's fixture harness)
# A relative DIR is read from the caller's working directory, not from the repository root.
set -euo pipefail

mode="judge"
arg_dir=""
case "${1:-}" in
    --self-test)
        mode="self-test"
        ;;
    --workflows)
        arg_dir="${2:-}"
        ;;
    "")
        arg_dir=""
        ;;
    *)
        arg_dir="$1"
        ;;
esac

# Resolve a given directory against the caller's cwd BEFORE moving to the repository root. No argument means
# the repository's own .github/workflows, so the default is taken after the move.
dir=""
if [ -n "$arg_dir" ]; then
    case "$arg_dir" in
        /*) dir="$arg_dir" ;;
        *) dir="$PWD/$arg_dir" ;;
    esac
fi

cd "$(dirname "$0")/.."
dir="${dir:-.github/workflows}"

if ! command -v cargo >/dev/null 2>&1 && [ -z "${PR_RUNNER_LABELS_BIN:-}" ]; then
    echo "FAIL cargo is not on PATH: the runner-label judge cannot be built here"
    exit 1
fi

if [ "$mode" = "self-test" ]; then
    exec bash scripts/check-pr-runner-labels-test.sh
fi

exec sh scripts/check-pr-runner-labels.sh "$dir"
