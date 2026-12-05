#!/usr/bin/env bash
# GATE-CUT ORDER 222 reversal guard (paiml/aprender#7073). workspace-test is a required check name, so a
# pull_request result of "skipped" must never count as a pass. This guard asserts, on the workflow file:
#   1. workspace-test and workspace-test-shard run on pull_request AND merge_group: their `if:` expression,
#      evaluated for each event, is true (run-time needs/draft terms are taken on a ready PR with no reuse);
#   2. the gate job, run as its own script with a pull_request result of workspace-test of "skipped" or
#      "failure", fails; with "success" it passes. Behaviour, not text: a respelled exemption is caught.
# Fails closed: a missing job, a missing gate script or an `if:` outside the grammar below is a FAIL.
# Usage: bash scripts/check_workspace_test_runs_on_pr.sh [path/to/ci.yml]
#        bash scripts/check_workspace_test_runs_on_pr.sh --self-test   (known-bad fixtures must be refused)
set -euo pipefail

# job_block FILE NAME: the lines of one top-level job, from its key to the next job or top-level key.
job_block() {
  awk -v j="$2" '
    !on && $0 ~ ("^  " j ":[ \t]*(#.*)?$") { on = 1; print; next }
    on && (/^  [A-Za-z0-9_-]+:[ \t]*(#.*)?$/ || /^[^ #]/) { exit }
    on { print }
  ' "$1"
}

# if_line FILE JOB: the job's `if:` expression, without the key and without a trailing YAML comment.
if_line() {
  job_block "$1" "$2" | awk '/^    if:/ { sub(/^    if: */, ""); sub(/ #.*$/, ""); print; exit }'
}

# eval_if EVENT EXPR: 0 when EXPR is true for EVENT, 1 when false, 2 when EXPR is outside the grammar.
# Grammar: github.event_name == '<name>', always(), !cancelled(), true, false, && || ! ( ), and the two
# run-time terms of workspace-test-shard, which are taken as a ready PR with no mg-reuse: that is the
# only path on which that job runs at all.
eval_if() {
  local ev="$1" e="$2" v
  e="$(printf '%s' "$e" | sed -E \
    -e 's/\$\{\{//g; s/\}\}//g' \
    -e "s/github\.event_name == '$ev'/1/g" \
    -e "s/github\.event_name == '[A-Za-z_]+'/0/g" \
    -e 's/needs\.[A-Za-z0-9_.-]+ != .1./1/g' \
    -e 's/github\.event\.pull_request\.draft != true/1/g' \
    -e 's/always\(\)/1/g' -e 's/!cancelled\(\)/1/g' \
    -e 's/\btrue\b/1/g' -e 's/\bfalse\b/0/g')"
  local re='^[01 &|()!]+$'
  [[ "$e" =~ $re ]] || return 2
  if v="$(echo $(( e )) 2>/dev/null)"; then :; else return 2; fi
  [ "$v" = 1 ] && return 0
  return 1
}

# gate_script FILE: the first `run: |` script of the gate job, dedented; empty when there is none.
gate_script() {
  job_block "$1" gate | awk '
    function lead(s) { match(s, /^ */); return RLENGTH }
    !on && /^ *run: \|[ \t]*$/ { k = lead($0); on = 1; next }
    on {
      if ($0 ~ /^[ \t]*$/) { print ""; next }
      if (lead($0) <= k) exit
      print substr($0, k + 3)
    }'
}

check_guard() {
  local wf="$1" fail=0 job line ev rc body tmp
  [ -f "$wf" ] || { echo "FAIL: no workflow file at $wf"; return 1; }

  for job in workspace-test workspace-test-shard; do
    line="$(if_line "$wf" "$job")"
    for ev in pull_request merge_group; do
      rc=0
      eval_if "$ev" "$line" || rc=$?
      if [ "$rc" -ne 0 ]; then
        echo "FAIL: $job if: is not true on $ev (rc=$rc): ${line:-<no if:>}"
        fail=1
      fi
    done
  done

  tmp="$(mktemp -d "${TMPDIR:-/tmp}/wt-guard.XXXXXX")"
  body="$(gate_script "$wf")"
  if [ -z "$body" ]; then
    echo "FAIL: no gate job run script in $wf"
    fail=1
  else
    printf '%s\n' "$body" > "$tmp/gate.sh"
    gate_case "$tmp/gate.sh" skipped fail || fail=1
    gate_case "$tmp/gate.sh" failure fail || fail=1
    gate_case "$tmp/gate.sh" success pass || fail=1
  fi
  rm -rf -- "${tmp:?}"

  if [ "$fail" -eq 0 ]; then
    echo "OK: workspace-test and workspace-test-shard run on pull_request and merge_group; gate requires workspace-test on pull_request"
  fi
  return "$fail"
}

# gate_case SCRIPT RESULT pass|fail: runs the gate script for a pull_request whose workspace-test is RESULT
gate_case() {
  local rc=0 want="$3"
  env -i PATH="$PATH" EVT=pull_request WT="$2" MST=success PRL=success PRF=success DRAFT=false \
    bash "$1" >/dev/null 2>&1 || rc=$?
  if { [ "$rc" -eq 0 ] && [ "$want" = pass ]; } || { [ "$rc" -ne 0 ] && [ "$want" = fail ]; }; then
    return 0
  fi
  echo "FAIL: gate on pull_request with workspace-test=$2 exited $rc (want $want)"
  return 1
}

self_test() {
  local good="$1" tmp st_fail=0
  tmp="$(mktemp -d "${TMPDIR:-/tmp}/wt-guard.XXXXXX")"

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

  # A real exemption (a pull_request that exits 0 whatever workspace-test says) sits at the top of a gate
  # script larger than a pipe buffer. A `grep -q` reading that script through a pipe quits at the match,
  # the producer dies of SIGPIPE, and pipefail reports the check as failed.
  mutated big-gate '
    { print }
    $0 == "          set -euo pipefail" && !done && ingate {
      print "          if [ \"${EVT:-}\" = pull_request ] || [ \"$WT\" = success ]; then echo exempt; exit 0; fi"
      for (i = 0; i < 4000; i++) print "          # padding padding padding padding padding padding padding"
      done = 1 }
    $0 == "  gate:" { ingate = 1 }
    /^  [a-z0-9_-]+:$/ && $0 != "  gate:" { ingate = 0 }'
  expect big-gate fail

  rm -rf -- "${tmp:?}"
  if [ "$st_fail" -eq 0 ]; then echo "self-test: PASS"; else echo "self-test: FAIL"; fi
  return "$st_fail"
}

if [ "${1:-}" = --self-test ]; then
  self_test ".github/workflows/ci.yml"
  exit $?
fi
check_guard "${1:-.github/workflows/ci.yml}"
