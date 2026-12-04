#!/bin/sh
# ORDER 146: every job of every workflow is judged by its effective runner label per event.
# The decision is the Rust judge `pr-runner-labels` (crates/aprender-contracts/src/pr_runner_labels.rs,
# serde_yaml). This script is a thin wrapper that keeps the Makefile/CI interface unchanged:
# RED when a job that runs on pull_request still lands on clean-room (intel-labelled jobs are host-state and
# stay), or when a release/tag job is not on clean-room. Unparseable or unmodelled input fails closed.
# Usage: check-pr-runner-labels.sh [workflows-dir]
set -eu

dir="${1:-.github/workflows}"
if [ ! -d "$dir" ]; then
    echo "FAIL no workflows under $dir"
    exit 1
fi
dir=$(cd "$dir" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/.."
exec cargo run -q -p aprender-contracts --bin pr-runner-labels -- "$dir"
