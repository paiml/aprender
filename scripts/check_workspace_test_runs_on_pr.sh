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

# The reuse and guard results a merge_group run of the gate reads (the shape `res` expects: a JSON object per needs key).
GATE_GRD='{"guard-tree":{"result":"success"},"guard-cargo":{"result":"success"}}'
GATE_X86='{"sov.gate":{"result":"success"}}'
GATE_DET='{"determinism-compare":{"result":"success"}}'

# if_line FILE JOB: the job's `if:` expression, without the key and without a trailing YAML comment.
# One awk pass over the file, no producer pipe: an early exit cannot SIGPIPE a reader under pipefail.
if_line() {
  awk -v j="$2" '
    !on && $0 ~ ("^  " j ":[ \t]*(#.*)?$") { on = 1; next }
    on && (/^  [A-Za-z0-9_-]+:[ \t]*(#.*)?$/ || /^[^ #]/) { exit }
    on && /^    if:/ { sub(/^    if: */, ""); sub(/[ \t]*#.*$/, ""); sub(/[ \t]+$/, ""); print; exit }
  ' "$1"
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
    -e 's/true/1/g' -e 's/false/0/g')"
  # A leftover letter (a token this sed does not know, or `trueish`) fails the grammar below: fail closed.
  local re='^[01 &|()!]+$'
  [[ "$e" =~ $re ]] || return 2
  # Evaluated in a child bash, so a syntax error (`1 1`, `&&`) stays out of this shell and returns 2.
  if v="$(bash -c "echo \$(( $e ))" 2>/dev/null)"; then :; else return 2; fi
  [ "$v" = 1 ] && return 0
  return 1
}

# gate_script FILE: EVERY block-scalar `run:` script of the gate job, each dedented to its first line's indent and
# separated by a blank line, in file order. Accepts only the key form `run: |` or `run: |-`; any other run shape is
# refused by gate_refusals, so nothing here is silently skipped. One awk pass.
gate_script() {
  awk '
    function lead(s) { match(s, /^ */); return RLENGTH }
    !job && /^  gate:[ \t]*(#.*)?$/ { job = 1; next }
    job && (/^  [A-Za-z0-9_-]+:[ \t]*(#.*)?$/ || /^[^ #]/) { exit }
    job && on && $0 !~ /^[ \t]*$/ && lead($0) <= k { on = 0 }
    job && !on && /^ *run: \|-?[ \t]*$/ { k = lead($0); on = 1; ind = 0; if (n++) print ""; next }
    on {
      if ($0 ~ /^[ \t]*$/) { print ""; next }
      if (!ind) ind = lead($0)
      if (lead($0) >= ind) print substr($0, ind + 1)
      else { s = $0; sub(/^ +/, "", s); print s }
    }' "$1"
}

# gate_refusals FILE: one line per gate-job shape the guard cannot read, empty when every run is understood.
# Refused: a run: key that is not `run: |`/`run: |-` (or the one known single-line gate_truth step, which only
# runs off pull_request); an `if:` on the step that holds an inline script; continue-on-error anywhere in the
# gate job; a gate job `if:` other than always(). Comment lines are skipped. One awk pass.
gate_refusals() {
  awk '
    !job && /^  gate:[ \t]*(#.*)?$/ { job = 1; next }
    job && (/^  [A-Za-z0-9_-]+:[ \t]*(#.*)?$/ || /^[^ #]/) { exit }
    job && /^ *#/ { next }
    # a step ends at the next `- ` item; an if: and an inline script in one step are refused whatever their order
    job && /^      - / { if (sif && srun) print "gate step with an inline script carries an if: " stepname; sif = 0; srun = 0; stepname = $0 }
    job && /^      - +if:/ { sif = 1 }
    job && /^        if:/ { sif = 1 }
    job && /^ *run: \|-?[ \t]*$/ { srun = 1 }
    job && /^    if:/ && $0 != "    if: always()" { print "gate job if: is not always(): " $0 }
    job && /continue-on-error/ { print "continue-on-error in gate job: " $0 }
    job && /(^|[^A-Za-z0-9_-])shell["'"'"']?[ \t]*:/ { print "shell: override in gate job: " $0 }
    job && /(^|[^A-Za-z0-9_-])run["'"'"']?[ \t]*:/ && !/^ *run: \|-?[ \t]*$/ && !/^ *run: sh scripts\/ci\/gate_truth_test\.sh[ \t]*$/ { print "unaccepted run: shape in gate job: " $0 }
    END { if (job && sif && srun) print "gate step with an inline script carries an if: " stepname }
  ' "$1"
}

# gate_wt_binding FILE: every `WT:` value in the gate job, one per line, without a trailing YAML comment.
# check_guard accepts only when the whole output is the one correct binding, so a job-level and a step-level
# WT, or a duplicate, comes out as two lines and is refused. One awk pass.
gate_wt_binding() {
  awk '
    !job && /^  gate:[ \t]*(#.*)?$/ { job = 1; next }
    job && (/^  [A-Za-z0-9_-]+:[ \t]*(#.*)?$/ || /^[^ #]/) { exit }
    job && /^ *WT:/ { v = $0; sub(/^ *WT:[ \t]*/, "", v); sub(/[ \t]*#.*$/, "", v); sub(/[ \t]+$/, "", v); print v }
  ' "$1"
}

# Temp dirs live in globals so the EXIT trap removes them even when set -e aborts a run.
cleanup() {
  if [ -n "${GUARD_TMP:-}" ]; then rm -rf -- "${GUARD_TMP:?}"; fi
  if [ -n "${ST_TMP:-}" ]; then rm -rf -- "${ST_TMP:?}"; fi
  return 0
}
trap cleanup EXIT

check_guard() {
  local wf="$1" fail=0 job line ev rc body tmp binding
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

  # gate_case injects WT itself, so the gate's own env must bind WT, exactly once, to the real result
  binding="$(gate_wt_binding "$wf")"
  if [ "$binding" != '${{ needs.workspace-test.result }}' ]; then
    echo "FAIL: gate job WT is not the single binding to needs.workspace-test.result (got: ${binding:-<none>})"
    fail=1
  fi

  local refusals line_out
  refusals="$(gate_refusals "$wf")"
  while IFS= read -r line_out; do
    [ -n "$line_out" ] || continue
    echo "FAIL: $line_out"
    fail=1
  done <<< "$refusals"

  GUARD_TMP="$(mktemp -d "${TMPDIR:-/tmp}/wt-guard.XXXXXX")"
  tmp="$GUARD_TMP"
  body="$(gate_script "$wf")"
  if [ -z "$body" ]; then
    echo "FAIL: no gate job run script in $wf (only the \`run: |\` key form is accepted)"
    fail=1
  else
    printf '%s\n' "$body" > "$tmp/gate.sh"
    gate_case "$tmp/gate.sh" pull_request skipped fail || fail=1
    gate_case "$tmp/gate.sh" pull_request failure fail || fail=1
    gate_case "$tmp/gate.sh" pull_request success pass || fail=1
    gate_case "$tmp/gate.sh" merge_group skipped fail || fail=1
    gate_case "$tmp/gate.sh" merge_group failure fail || fail=1
    gate_case "$tmp/gate.sh" merge_group success pass || fail=1
  fi
  rm -rf -- "${tmp:?}"
  GUARD_TMP=""

  if [ "$fail" -eq 0 ]; then
    echo "OK: workspace-test and workspace-test-shard run on pull_request and merge_group; gate requires workspace-test on pull_request"
  fi
  return "$fail"
}

# gate_case SCRIPT EVENT RESULT pass|fail: runs the gate script for EVENT whose workspace-test is RESULT.
# The harness gives every input the gate reads a value that a real run of that event would produce (a merge_group
# run has its guard and reuse results and no advisories job; a pull_request run has pr-light and pr-fast). So a pass
# is the gate's own verdict on WT, not a missing variable, and a fail on the WT line is the one that counts.
gate_case() {
  local rc=0 want="$4"
  env -i PATH="$PATH" EVT="$2" WT="$3" MST=success PRL=success PRF=success DRAFT=false \
    GRDR=success GRD="$GATE_GRD" X86="$GATE_X86" DET="$GATE_DET" MG=skipped ADV=skipped MG_X86= MG_DET= \
    bash "$1" >/dev/null 2>&1 || rc=$?
  if { [ "$rc" -eq 0 ] && [ "$want" = pass ]; } || { [ "$rc" -ne 0 ] && [ "$want" = fail ]; }; then
    return 0
  fi
  echo "FAIL: gate on $2 with workspace-test=$3 exited $rc (want $want)"
  return 1
}

self_test() {
  local good="$1" tmp st_fail=0 leaked=0 d
  tmp="$(mktemp -d "${TMPDIR:-/tmp}/wt-guard.XXXXXX")"
  ST_TMP="$tmp"
  # every guard run below uses this scratch dir, so a run that aborts mid-way shows up as a leftover entry
  mkdir "$tmp/scratch"
  export TMPDIR="$tmp/scratch"

  # expect NAME pass|fail: runs the guard on $tmp/NAME.yml and compares its verdict with the expectation.
  # fail means exit 1 exactly: a crash (141 from SIGPIPE, 2 from a syntax error, 127) is not a refusal.
  expect() {
    local got=0 want="$2"
    bash "$0" "$tmp/$1.yml" >/dev/null 2>&1 || got=$?
    if { [ "$got" -eq 0 ] && [ "$want" = pass ]; } || { [ "$got" -eq 1 ] && [ "$want" = fail ]; }; then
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
  # script larger than a pipe buffer. The guard must still refuse it: the script is read whole, not cut short.
  mutated big-gate '
    { print }
    $0 == "          set -euo pipefail" && !done && ingate {
      print "          if [ \"${EVT:-}\" = pull_request ] || [ \"$WT\" = success ]; then echo exempt; exit 0; fi"
      for (i = 0; i < 4000; i++) print "          # padding padding padding padding padding padding padding"
      done = 1 }
    $0 == "  gate:" { ingate = 1 }
    /^  [a-z0-9_-]+:$/ && $0 != "  gate:" { ingate = 0 }'
  expect big-gate fail

  # Valid workflows the guard must accept. Each has a job block larger than a pipe buffer, so a reader that
  # quits early (awk `exit` behind a pipe) kills its producer with SIGPIPE (141) and the guard aborts.
  mutated big-job-valid '
    $0 == "  workspace-test:" { inj = 1; print; next }
    /^  [a-z0-9_-]+:$/ && $0 != "  workspace-test:" { inj = 0 }
    inj && /^    if:/ && !done {
      print; for (i = 0; i < 4000; i++) print "    # padding padding padding padding padding padding padding"; done = 1; next }
    { print }'
  expect big-job-valid pass

  mutated big-gate-valid '
    function pad(  i) { for (i = 0; i < 4000; i++) print "    # padding padding padding padding padding padding padding" }
    $0 == "  gate:" { ingate = 1; print; next }
    ingate && /^  [a-z0-9_-]+:$/ { pad(); ingate = 0 }
    { print }
    END { if (ingate) pad() }'
  expect big-gate-valid pass

  # A YAML block scalar with a chomping indicator (`run: |-`) is the same script.
  mutated gate-chomp '
    $0 == "  gate:" { ingate = 1; print; next }
    /^  [a-z0-9_-]+:$/ && $0 != "  gate:" { ingate = 0 }
    ingate && !done && $0 == "        run: |" { print "        run: |-"; done = 1; next }
    { print }'
  expect gate-chomp pass

  # The gate reads workspace-test from its env binding. A hardcoded WT: success there must be refused.
  mutated gate-wt-hardcoded '
    $0 == "  gate:" { ingate = 1; print; next }
    /^  [a-z0-9_-]+:$/ && $0 != "  gate:" { ingate = 0 }
    ingate && $0 == "          WT: ${{ needs.workspace-test.result }}" { print "          WT: success"; next }
    { print }'
  expect gate-wt-hardcoded fail

  # The gate binds WT correctly at job level, then a step-level `WT: success` overrides it. Must be refused.
  mutated gate-wt-override '
    $0 == "  gate:" { ingate = 1; print; next }
    /^  [a-z0-9_-]+:$/ && $0 != "  gate:" { ingate = 0 }
    ingate && !done && $0 == "    permissions:" { print "    env:"; print "      WT: ${{ needs.workspace-test.result }}"; done = 1 }
    ingate && $0 == "          WT: ${{ needs.workspace-test.result }}" { print "          WT: success"; next }
    { print }'
  expect gate-wt-override fail

  # A trailing comment after the WT binding (two spaces, as YAML allows) is still the real binding.
  mutated gate-wt-comment '
    $0 == "  gate:" { ingate = 1; print; next }
    /^  [a-z0-9_-]+:$/ && $0 != "  gate:" { ingate = 0 }
    ingate && $0 == "          WT: ${{ needs.workspace-test.result }}" { print $0 "  # workspace-test result"; next }
    { print }'
  expect gate-wt-comment pass

  # On a merge_group, a skipped workspace-test must not pass either. The WT line itself is exempted for merge_group.
  mutated merge-exempt-wt '
    index($0, "[ \"$WT\" = success ] || { echo \"workspace-test failed") {
      print "          [ \"${EVT:-}\" = merge_group ] || [ \"$WT\" = success ] || { echo \"workspace-test failed: $WT\"; exit 1; }"; next }
    { print }'
  expect merge-exempt-wt fail

  # A second run: block in the gate job, in the `- run: |` shape, carries an exemption. The guard must refuse it.
  mutated dash-run-exempt '
    index($0, "      # GATE-TRUTH-001 A") == 1 {
      print "      - run: |"; print "          if [ \"${EVT:-}\" = pull_request ]; then exit 0; fi" }
    { print }'
  expect dash-run-exempt fail

  # The gate step itself is skipped on pull_request by an `if:`: the job would be green without running the gate.
  mutated gate-step-if '
    $0 == "  gate:" { ingate = 1; print; next }
    /^  [a-z0-9_-]+:$/ && $0 != "  gate:" { ingate = 0 }
    ingate && !done && $0 == "        run: |" { print "        if: github.event_name != '"'"'pull_request'"'"'"; done = 1 }
    { print }'
  expect gate-step-if fail

  # The gate step may fail without failing the job.
  mutated gate-continue-error '
    $0 == "  gate:" { ingate = 1; print; next }
    /^  [a-z0-9_-]+:$/ && $0 != "  gate:" { ingate = 0 }
    ingate && !done && $0 == "        run: |" { print "        continue-on-error: true"; done = 1 }
    { print }'
  expect gate-continue-error fail

  # A run key in flow style (`{run: ...}`) is a run the guard must see and refuse, not skip.
  mutated flow-run '
    index($0, "      # GATE-TRUTH-001 A") == 1 { print "      - {run: \"if [ \\\"${EVT:-}\\\" = pull_request ]; then exit 0; fi\"}" }
    { print }'
  expect flow-run fail

  # An `if:` written after the run key is still an `if:` on the gate step: YAML key order is free.
  mutated if-after-run '
    $0 == "          echo \"All required sections passed\"" { print; print "        if: github.event_name != '"'"'pull_request'"'"'"; next }
    { print }'
  expect if-after-run fail

  # A `shell:` override can replace the gate script interpreter (`/bin/true {0}` exits 0 whatever WT is).
  mutated gate-shell '
    $0 == "  gate:" { ingate = 1; print; next }
    /^  [a-z0-9_-]+:$/ && $0 != "  gate:" { ingate = 0 }
    ingate && !done && $0 == "        run: |" { print "        shell: /bin/true {0}"; done = 1 }
    { print }'
  expect gate-shell fail

  # The gate job itself is disabled: a skipped aggregator can satisfy a required check name.
  mutated gate-job-if '
    $0 == "  gate:" { ingate = 1; print; next }
    /^  [a-z0-9_-]+:$/ && $0 != "  gate:" { ingate = 0 }
    ingate && !done && $0 == "    if: always()" { print "    if: false"; done = 1; next }
    { print }'
  expect gate-job-if fail

  # Every guard run above, refusals included, must leave no scratch dir in $tmp/scratch (cleanup on EXIT)
  for d in "$tmp/scratch"/*; do [ -e "$d" ] && leaked=1; done
  if [ "$leaked" -eq 0 ]; then echo "self-test PASS: no scratch leak"; else echo "self-test FAIL: guard leaked scratch dirs"; st_fail=1; fi

  rm -rf -- "${tmp:?}"
  if [ "$st_fail" -eq 0 ]; then echo "self-test: PASS"; else echo "self-test: FAIL"; fi
  return "$st_fail"
}

if [ "${1:-}" = --self-test ]; then
  self_test ".github/workflows/ci.yml"
  exit $?
fi
check_guard "${1:-.github/workflows/ci.yml}"
