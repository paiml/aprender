#!/usr/bin/env bash
# GATE-CUT ORDER 222 reversal guard (paiml/aprender#7073). workspace-test is a required check name, so a
# pull_request result of "skipped" must never count as a pass. This guard asserts, on the workflow file:
#   1. workspace-test runs on pull_request AND merge_group (its `if:` names both events);
#   2. workspace-test-shard, which it needs, runs on the same two events;
#   3. the gate job does not exempt a pull_request from a non-success workspace-test result.
# Usage: bash scripts/check_workspace_test_runs_on_pr.sh [path/to/ci.yml]
#        bash scripts/check_workspace_test_runs_on_pr.sh --self-test   (known-bad fixtures must be refused)
set -euo pipefail

# job_block FILE NAME: the lines of one top-level job in the workflow, from its key to the next top-level job.
job_block() {
  awk -v j="$2" '
    $0 == "  " j ":" { on = 1; print; next }
    on && /^  [a-z0-9_-]+:$/ { exit }
    on { print }
  ' "$1"
}

# if_line FILE JOB: the job's `if:` expression (first line only).
if_line() {
  job_block "$1" "$2" | awk '/^    if:/ { print; exit }'
}

check_guard() {
  local wf="$1" fail=0 job line ev block
  [ -f "$wf" ] || { echo "FAIL: no workflow file at $wf"; return 1; }
  for job in workspace-test workspace-test-shard; do
    line="$(if_line "$wf" "$job")"
    for ev in pull_request merge_group; do
      if ! printf '%s' "$line" | grep -q "github.event_name == '$ev'"; then
        echo "FAIL: $job if: does not run on $ev: ${line:-<no if:>}"
        fail=1
      fi
    done
  done

  if job_block "$wf" gate | grep -qF '[ "${EVT:-}" = pull_request ] || [ "$WT" = success ]'; then
    echo "FAIL: gate exempts pull_request from workspace-test (a skipped result counts as pass)"
    fail=1
  fi

  if [ "$fail" -eq 0 ]; then
    echo "OK: workspace-test and workspace-test-shard run on pull_request and merge_group; gate requires workspace-test on pull_request"
  fi
  return "$fail"
}

self_test() {
  local good="$1" tmp st_fail=0
  tmp="$(mktemp -d "${TMPDIR:-/tmp}/wt-guard.XXXXXX")"
  trap 'rm -rf "$tmp"' RETURN

  # expect NAME pass|fail: runs the guard on $tmp/NAME.yml and compares its verdict with the expectation
  expect() {
    local got=0 want="$2"
    bash "$0" "$tmp/$1.yml" >/dev/null 2>&1 || got=$?
    if { [ "$got" -eq 0 ] && [ "$want" = pass ]; } || { [ "$got" -ne 0 ] && [ "$want" = fail ]; }; then
      echo "self-test PASS: $1 (want $want)"
    else
      echo "self-test FAIL: $1 (rc=$got, want $want)"
      st_fail=1
    fi
  }

  # mutated NAME AWK_PROGRAM: a fixture written from the good workflow; it must differ from it or the case is void
  mutated() {
    awk "$2" "$good" > "$tmp/$1.yml"
    if cmp -s "$good" "$tmp/$1.yml"; then
      echo "self-test FAIL: $1 fixture not applied (mutation matched nothing)"
      st_fail=1
    fi
  }

  cp "$good" "$tmp/good.yml"
  expect good pass

  # The gate exempts a pull_request with a spelling the exact-substring check does not know.
  mutated exempt-respelled '
    index($0, "[ \"$WT\" = success ] || { echo \"workspace-test failed") {
      print "          [ \"${EVT:-}\" = pull_request ] || [ \"$WT\" = \"success\" ] || { echo \"workspace-test failed: $WT\"; exit 1; }"; next }
    { print }'
  expect exempt-respelled fail

  # The gate job is renamed away, so the block it reads is empty and the check passes vacuously.
  mutated gate-renamed '$0 == "  gate:" { print "  gatex:"; next } { print }'
  expect gate-renamed fail

  # workspace-test is disabled; its `if:` only names both events inside a trailing comment.
  mutated disabled-if '
    $0 == "  workspace-test:" { inj = 1; print; next }
    /^  [a-z0-9_-]+:$/ { inj = 0 }
    inj && /^    if:/ && !done {
      print "    if: false && always() # github.event_name == '"'"'pull_request'"'"' github.event_name == '"'"'merge_group'"'"'"; done = 1; next }
    { print }'
  expect disabled-if fail

  # The exempting line sits at the top of a gate block larger than a pipe buffer. A `grep -q` reading
  # that block through a pipe quits at the match, the producer dies of SIGPIPE, and pipefail reports the
  # check as failed.
  mutated big-gate '
    { print }
    $0 == "  gate:" {
      print "    # [ \"${EVT:-}\" = pull_request ] || [ \"$WT\" = success ]"
      for (i = 0; i < 4000; i++) print "    # padding padding padding padding padding padding padding"
    }'
  expect big-gate fail

  if [ "$st_fail" -eq 0 ]; then echo "self-test: PASS"; else echo "self-test: FAIL"; fi
  return "$st_fail"
}

if [ "${1:-}" = --self-test ]; then
  self_test ".github/workflows/ci.yml"
  exit $?
fi
check_guard "${1:-.github/workflows/ci.yml}"
