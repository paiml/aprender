#!/usr/bin/env bash
# GATE-CUT ORDER 222 reversal guard (paiml/aprender#7073). workspace-test is a required check name, so a
# pull_request result of "skipped" must never count as a pass. This guard asserts, on the workflow file:
#   1. workspace-test runs on pull_request AND merge_group (its `if:` names both events);
#   2. workspace-test-shard, which it needs, runs on the same two events;
#   3. the gate job does not exempt a pull_request from a non-success workspace-test result.
# Usage: bash scripts/check_workspace_test_runs_on_pr.sh [path/to/ci.yml]
set -euo pipefail
WF="${1:-.github/workflows/ci.yml}"
[ -f "$WF" ] || { echo "FAIL: no workflow file at $WF"; exit 1; }
fail=0

# job_block NAME: the lines of one top-level job in the workflow, from its key to the next top-level job.
job_block() {
  awk -v j="$1" '
    $0 == "  " j ":" { on = 1; print; next }
    on && /^  [a-z0-9_-]+:$/ { exit }
    on { print }
  ' "$WF"
}

# if_line JOB: the job's `if:` expression (first line only).
if_line() { job_block "$1" | grep -E '^    if:' | head -n 1 || true; }

for job in workspace-test workspace-test-shard; do
  line="$(if_line "$job")"
  for ev in pull_request merge_group; do
    if ! printf '%s' "$line" | grep -q "github.event_name == '$ev'"; then
      echo "FAIL: $job if: does not run on $ev: ${line:-<no if:>}"
      fail=1
    fi
  done
done

if job_block gate | grep -qF '[ "${EVT:-}" = pull_request ] || [ "$WT" = success ]'; then
  echo "FAIL: gate exempts pull_request from workspace-test (a skipped result counts as pass)"
  fail=1
fi

if [ "$fail" -eq 0 ]; then
  echo "OK: workspace-test and workspace-test-shard run on pull_request and merge_group; gate requires workspace-test on pull_request"
fi
exit "$fail"
