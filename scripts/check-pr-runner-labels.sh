#!/bin/sh
# ORDER 146: every job of every workflow is judged by its effective runner label per event.
# RED when a job that runs on pull_request still lands on clean-room (intel-labelled jobs are host-state and stay),
# or when a release/tag job is not on clean-room. Rules live in check-pr-runner-labels.awk.
# Usage: check-pr-runner-labels.sh [workflows-dir]
set -eu

dir="${1:-.github/workflows}"
here=$(cd "$(dirname "$0")" && pwd)
status=0
judged=0
for f in "$dir"/*.yml "$dir"/*.yaml; do
    [ -f "$f" ] || continue
    judged=$((judged + 1))
    if ! awk -v wf="$(basename "$f")" -f "$here/check-pr-runner-labels.awk" "$f"; then
        status=1
    fi
done
if [ "$judged" = 0 ]; then
    echo "FAIL no workflows under $dir"
    status=1
fi
if [ "$status" = 0 ]; then
    echo "PASS check-pr-runner-labels ($judged workflow files)"
fi
exit "$status"
