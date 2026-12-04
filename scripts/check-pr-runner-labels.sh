#!/bin/sh
# ORDER 146: every job of every workflow is judged by its effective runner label per event.
# The decision is the Rust judge `aprender-pr-runner-labels` (crates/aprender-contracts/src/pr_runner_labels.rs,
# serde_yaml). This script is a thin wrapper that keeps the Makefile/CI interface unchanged:
# RED when a job that runs on pull_request still lands on clean-room (intel-labelled jobs are host-state and
# stay), or when a release/tag job is not on clean-room. Unparseable or unmodelled input fails closed.
#
# The judge is built once with cargo. A caller that runs the judge many times (the fixture harness) sets
# PR_RUNNER_LABELS_BIN to the prebuilt binary, taken from `check-pr-runner-labels.sh --bin-path`, so no cargo
# invocation happens per fixture.
# Usage: check-pr-runner-labels.sh [workflows-dir]
#        check-pr-runner-labels.sh --bin-path     (build the judge; print the binary path)
set -eu

here=$(cd "$(dirname "$0")" && pwd)

# Build the judge and print its path. Runs from the repository root, where cargo resolves the workspace.
bin_path() {
    cd "$here/.."
    cargo build -q -p aprender-contracts-cli --bin aprender-pr-runner-labels || return 1
    tdir=$(cargo metadata --format-version 1 --no-deps | grep -o '"target_directory":"[^"]*"' | head -n 1 | sed 's/^"target_directory":"//; s/"$//')
    printf '%s/debug/aprender-pr-runner-labels\n' "$tdir"
}

if [ "${1:-}" = "--bin-path" ]; then
    bin_path
    exit $?
fi

dir="${1:-.github/workflows}"
if [ ! -d "$dir" ]; then
    echo "FAIL no workflows under $dir"
    exit 1
fi
case "$dir" in
    *[!A-Za-z0-9._/-]*) printf 'FAIL unsafe workflows dir: %s\n' "$dir"; exit 1 ;;
esac
case "$dir" in
    /*) ;;
    *) dir="$(pwd)/$dir" ;;
esac

bin="${PR_RUNNER_LABELS_BIN:-}"
if [ -z "$bin" ]; then
    bin=$(bin_path) || exit 1
fi
exec "$bin" "$dir"
