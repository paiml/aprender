#!/bin/sh
# ORDER 146: PR-event jobs run on the general pool, not clean-room.
# Fails if a workflow whose only trigger is pull_request still has a job on
# clean-room (intel-labelled jobs are host-state and stay as they are), and if
# a release/publish/sign workflow is missing or loses its clean-room jobs.
# Triggers are read in all three YAML forms: block (`on:` then `  push:`),
# scalar (`on: pull_request`) and flow (`on: [push, pull_request]`).
# Usage: check-pr-runner-labels.sh [workflows-dir]
set -eu

dir="${1:-.github/workflows}"
fail=0

for f in "$dir"/*.yml; do
    name=$(basename "$f")
    # Triggers under the top-level `on:` key.
    triggers=$(awk '
        /^on:/ {
            on = 1
            rest = substr($0, 4)
            if (rest ~ /[^ \t]/) {
                # scalar or flow form on the same line
                gsub(/[][,\t]/, " ", rest)
                gsub(/ +#.*$/, "", rest)
                n = split(rest, parts, " ")
                for (i = 1; i <= n; i++) {
                    k = parts[i]; gsub(/["\047]/, "", k); gsub(/:$/, "", k)
                    if (k != "") printf "%s ", k
                }
                on = 0
            }
            next
        }
        /^[a-zA-Z]/ { on = 0 }
        on && /^  [a-z_]+:/ { k = $1; sub(":", "", k); printf "%s ", k }
    ' "$f")
    pr_only=1
    for t in $triggers; do
        case "$t" in
            pull_request | merge_group) ;;
            *) pr_only=0 ;;
        esac
    done
    if [ "$pr_only" = 1 ] && [ -n "$triggers" ]; then
        bad=$(grep -n 'runs-on:.*clean-room' "$f" | grep -v 'intel' || true)
        if [ -n "$bad" ]; then
            echo "FAIL $name: PR-only workflow still on clean-room:"
            echo "$bad"
            fail=1
        fi
    fi
done

# Release/publish/sign workflows must exist and keep clean-room.
for f in release.yml binary-release.yml rc-cut.yml; do
    if [ ! -f "$dir/$f" ]; then
        echo "FAIL $f: release workflow missing"
        fail=1
    elif ! grep -q 'clean-room' "$dir/$f"; then
        echo "FAIL $f: release workflow lost clean-room"
        fail=1
    fi
done

if [ "$fail" = 0 ]; then
    echo "PASS check-pr-runner-labels"
fi
exit "$fail"
