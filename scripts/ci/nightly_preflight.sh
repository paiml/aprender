#!/usr/bin/env bash
# nightly_preflight.sh -- the nightly's PREFLIGHT, run on a schedule (APR-GREEN-001 item 3). No train run.
#
# Runs on non-spot Docker+registry seats (`tier2,docker,ci`) on pull_request and on the intel clean-room `train` pool on every other event, then:
#   routing      the `train` job of nightly.yml pins the intel clean-room pool (scripts/check_nightly_train_pool.sh, #7375)
#                AND its `nightly-preflight` job has exactly the event-split runs-on line PRE_RUNS_ON
#                (#8065 folded nightly-train.yml and nightly-preflight.yml into nightly.yml; the lane's jobs are
#                preflight-scope, nightly-preflight and preflight-verdict)
#   tools        scripts/check_tool_versions.sh (pmat/bashrs == tools.toml) and `rustc` == rust-toolchain.toml channel
#   credentials  scripts/release/nightly_train.sh --probe-no-token (no registry token reachable from this runner's uid)
#
#   nightly_preflight.sh                       run the checks; prints PREFLIGHT OK or PREFLIGHT FAIL: <step>
#   nightly_preflight.sh --verdict SCOPE APPLICABLE PREFLIGHT   the aggregator's decision from the three job facts
#   nightly_preflight.sh --check-workflow F    wiring of the preflight lane in nightly.yml (schedule only, no PR trigger, no paths filter, ...)
#   nightly_preflight.sh --self-test | --mutants
# Overrides (tests only): NPF_ROOT, NPF_TOOLS_CMD, NPF_PROBE_CMD, NPF_POOL_CMD, NPF_RUSTC.
# Exit 0 green, 1 red, 2 environment.
set -uo pipefail
PROG=nightly_preflight.sh
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SELF="$HERE/$(basename "${BASH_SOURCE[0]}")" # a mutant copy must test itself, not the real script
ROOT="${NPF_ROOT:-$(cd "$HERE/../.." && pwd)}"

job_block() { # workflow job
  awk -v job="  $2:" '$0 == job { f = 1; next } f && /^  [A-Za-z0-9_-]+:/ { f = 0 } f { print }' "$1"
}
job_runs_on() { # workflow job -> normalized runs-on text (labels lower-cased, sorted, one line)
  job_block "$1" "$2" 2> /dev/null | awk '/^    runs-on:/{sub(/^    runs-on:[ ]*/, ""); sub(/[ ]+#.*$/, ""); print; exit}' \
    | tr "[],\"'" '     ' | tr '[:upper:]' '[:lower:]' | tr -s ' ' '\n' | grep -v '^$' | sort | paste -sd' ' -
}

job_runs_on_raw() { # workflow job -> the runs-on line verbatim (trailing comment dropped)
  job_block "$1" "$2" 2> /dev/null | awk '/^    runs-on:/{sub(/^    runs-on:[ ]*/, ""); sub(/[ ]+#.*$/, ""); print; exit}'
}

# pull_request -> non-spot Docker+registry seats (ci excludes burst-*, no intel); merge_group, push and the rest -> intel clean-room (the train pool).
PRE_RUNS_ON="\${{ github.event_name == 'pull_request' && fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"tier2\",\"docker\",\"ci\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\",\"intel\"]') }}"

step_routing() {
  local wf="$ROOT/.github/workflows/nightly.yml" a b
  if ! bash -c "${NPF_POOL_CMD:-bash \"$ROOT/scripts/check_nightly_train_pool.sh\"}" > /dev/null 2>&1; then
    echo "routing: the train job of nightly.yml does not pin the intel clean-room pool (scripts/check_nightly_train_pool.sh red)"; return 1
  fi
  a="$(job_runs_on "$wf" train)"; b="$(job_runs_on_raw "$wf" nightly-preflight)"
  if [ -z "$a" ] || [ -z "$b" ]; then echo "routing: cannot read runs-on (train='$a' preflight='$b')"; return 2; fi
  if [ "$a" != "clean-room intel linux self-hosted x64" ]; then echo "routing: train pool [$a] is not the intel clean-room pool"; return 1; fi
  if [ "$b" != "$PRE_RUNS_ON" ]; then echo "routing: preflight runs-on [$b] is not the event split [$PRE_RUNS_ON]"; return 1; fi
  echo "routing: ok, train on [$a], preflight tier2+docker+ci on pull_request only, the intel clean-room pool otherwise"
}

step_tools() {
  local want have
  if ! bash -c "${NPF_TOOLS_CMD:-bash \"$ROOT/scripts/check_tool_versions.sh\"}" > /dev/null 2>&1; then
    echo "tools: pmat/bashrs on this runner do not match tools.toml (scripts/check_tool_versions.sh red)"; return 1
  fi
  want="$(sed -nE 's/^channel[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' "$ROOT/rust-toolchain.toml" 2> /dev/null | head -n1)"
  [ -n "$want" ] || { echo "tools: rust-toolchain.toml names no channel"; return 2; }
  have="$(cd "$ROOT" && ${NPF_RUSTC:-rustc} --version 2> /dev/null | awk '{print $2}')"
  if [ "$have" != "$want" ]; then echo "tools: rustc is '${have:-absent}', rust-toolchain.toml pins '$want'"; return 1; fi
  echo "tools: ok, pmat/bashrs per tools.toml, rustc $have"
}

step_credentials() {
  local out
  if ! out="$(bash -c "${NPF_PROBE_CMD:-bash \"$ROOT/scripts/release/nightly_train.sh\" --probe-no-token}" 2>&1)"; then
    echo "credentials: a registry token is reachable on ${RUNNER_NAME:-this runner} ($out)"; return 1
  fi
  echo "credentials: ok ($out)"
}

run() {
  local s out rc bad=0
  for s in routing tools credentials; do
    out="$(step_$s)"; rc=$?
    echo "$out"
    [ "$rc" -eq 0 ] || { echo "PREFLIGHT FAIL: $s"; bad=$rc; break; }
  done
  [ "$bad" -eq 0 ] && echo "PREFLIGHT OK (runner=${RUNNER_NAME:-unknown})"
  return "$bad"
}

# verdict SCOPE_RESULT APPLICABLE PREFLIGHT_RESULT -> 0 pass. Not applicable passes (reports success, never "missing").
verdict() {
  local scope="$1" app="$2" pre="$3"
  [ "$scope" = success ] || { echo "nightly-preflight: scope job is '$scope', not success"; return 1; }
  case "$app:$pre" in
    no:skipped) echo "nightly-preflight: not applicable (no nightly/release workflow, runs-on or tool-pin change); pass" ;;
    yes:success) echo "nightly-preflight: preflight passed" ;;
    *) echo "nightly-preflight: applicable='$app' preflight='$pre'"; return 1 ;;
  esac
}

# wiring of the workflow: the properties that make a required check report a pass instead of "missing"
check_workflow() {
  local f="$1" bad=0 t
  [ -r "$f" ] || { echo "unreadable $f"; return 2; }
  t="$(awk '{sub(/(^|[[:space:]]+)#.*$/, ""); sub(/[[:space:]]+$/, ""); if ($0 != "") print}' "$f")"
  chk() { if bash -c "$2" <<< "$t" > /dev/null 2>&1; then echo "  ok    $1"; else echo "  BAD   $1"; bad=1; fi; }
  chk on_schedule "grep -Eq '^  schedule:'"
  chk not_on_pull_request "! grep -Eq '^  (pull_request|pull_request_target|merge_group):'"
  chk no_paths_filter "! grep -Eq '^[[:space:]]+paths(-ignore)?:'"
  # nightly.yml hosts other lanes, and publish, assets-verify and andon use continue-on-error, so the ban reads only the
  # three preflight-lane jobs. The trigger checks above stay file-wide: `on:` fires every job, this lane's included.
  chk no_continue_on_error "! awk '/^  (preflight-scope|nightly-preflight|preflight-verdict):/{j=1;next} /^  [A-Za-z0-9_-]+:/{j=0} j&&/continue-on-error/{f=1} END{exit f?0:1}'"
  chk aggregator_named "awk '/^  preflight-verdict:/{j=1;next} /^  [A-Za-z0-9_-]+:/{j=0} j&&/^    name: nightly-preflight\$/{f=1} END{exit f?0:1}'"
  chk aggregator_always "awk '/^  preflight-verdict:/{j=1;next} /^  [A-Za-z0-9_-]+:/{j=0} j&&/^    if: always\\(\\)/{f=1} END{exit f?0:1}'"
  export PRE_RUNS_ON
  chk preflight_runs_on_event_split "awk -v r=\"\$PRE_RUNS_ON\" '/^  nightly-preflight:/{j=1;next} /^  [A-Za-z0-9_-]+:/{j=0} j&&index(\$0, r)>0{f=1} END{exit f?0:1}'"
  chk preflight_gated_on_scope "awk '/^  nightly-preflight:/{j=1;next} /^  [A-Za-z0-9_-]+:/{j=0} j&&/needs.preflight-scope.outputs.applicable == .yes./{f=1} END{exit f?0:1}'"
  chk runs_preflight_script "awk '/^  nightly-preflight:/{j=1;next} /^  [A-Za-z0-9_-]+:/{j=0} j&&/^ +bash scripts\\/ci\\/nightly_preflight\\.sh\$/{f=1} END{exit f?0:1}'"
  chk runs_scope_script "awk '/^  preflight-scope:/{j=1;next} /^  [A-Za-z0-9_-]+:/{j=0} j&&/nightly_preflight_scope\\.sh \"\\\$BASE_SHA\"/{f=1} END{exit f?0:1}'"
  chk aggregator_uses_verdict "awk '/^  preflight-verdict:/{j=1;next} /^  [A-Za-z0-9_-]+:/{j=0} j&&/nightly_preflight\\.sh --verdict/{f=1} END{exit f?0:1}'"
  [ "$bad" = 0 ]
}

self_test() {
  local bad=0 w f n=0 pat rep P
  d="$(mktemp -d "${TMPDIR:-/tmp}/npf-t.XXXXXX")" || exit 2
  trap 'rm -rf -- "${d:?}"' EXIT
  t() { # NAME WANT_RC CMD...
    local nm="$1" want="$2" rc=0; shift 2
    "$@" > /dev/null 2>&1 || rc=$?
    if [ "$rc" = "$want" ]; then echo "  ok    $nm"; else echo "  BAD   $nm: rc=$rc want $want"; bad=$((bad + 1)); fi
  }
  # verdict table
  t verdict_na_skipped_passes 0 verdict success no skipped
  t verdict_applicable_success_passes 0 verdict success yes success
  t verdict_applicable_failure_red 1 verdict success yes failure
  t verdict_applicable_skipped_red 1 verdict success yes skipped
  t verdict_applicable_cancelled_red 1 verdict success yes cancelled
  t verdict_na_but_ran_red 1 verdict success no success
  t verdict_scope_failed_red 1 verdict failure no skipped
  t verdict_scope_skipped_red 1 verdict skipped no skipped
  t verdict_empty_red 1 verdict "" "" ""
  # a fixture repo: nightly.yml with the train and nightly-preflight jobs, rust-toolchain, a fake rustc
  w="$d/r"; mkdir -p "$w/.github/workflows"
  fixture() { # POOL_TRAIN POOL_PRE (preflight: the spot pool); both jobs live in nightly.yml since #8065
    printf 'jobs:\n  nightly-preflight:\n    runs-on: %s\n  train:\n    runs-on: %s\n' "$2" "$1" > "$w/.github/workflows/nightly.yml"
    printf '[toolchain]\nchannel = "1.93.0"\n' > "$w/rust-toolchain.toml"
  }
  printf '#!/bin/sh\necho "rustc ${FAKE_RUSTC:-1.93.0} (abc 2026-01-01)"\n' > "$d/rustc"; chmod +x "$d/rustc"
  P='[self-hosted, Linux, X64, clean-room, intel]'
  fixture "$P" "$PRE_RUNS_ON"
  t preflight_green 0 env NPF_ROOT="$w" NPF_POOL_CMD=true NPF_TOOLS_CMD=true NPF_PROBE_CMD='echo no-token: clear' NPF_RUSTC="$d/rustc" bash "$SELF"
  t pool_checker_red 1 env NPF_ROOT="$w" NPF_POOL_CMD=false NPF_TOOLS_CMD=true NPF_PROBE_CMD=true NPF_RUSTC="$d/rustc" bash "$SELF"
  t tools_check_red 1 env NPF_ROOT="$w" NPF_POOL_CMD=true NPF_TOOLS_CMD=false NPF_PROBE_CMD=true NPF_RUSTC="$d/rustc" bash "$SELF"
  t token_reachable_red 1 env NPF_ROOT="$w" NPF_POOL_CMD=true NPF_TOOLS_CMD=true NPF_PROBE_CMD=false NPF_RUSTC="$d/rustc" bash "$SELF"
  NPF_ROOT="$w" NPF_POOL_CMD=true NPF_TOOLS_CMD=false NPF_PROBE_CMD=true NPF_RUSTC="$d/rustc" bash "$SELF" > "$d/red.out" 2>&1
  t red_run_never_prints_ok 0 bash -c "! grep -q 'PREFLIGHT OK' '$d/red.out'"
  t rustc_wrong_version_red 1 env FAKE_RUSTC=1.92.0 NPF_ROOT="$w" NPF_POOL_CMD=true NPF_TOOLS_CMD=true NPF_PROBE_CMD=true NPF_RUSTC="$d/rustc" bash "$SELF"
  t rustc_absent_red 1 env NPF_ROOT="$w" NPF_POOL_CMD=true NPF_TOOLS_CMD=true NPF_PROBE_CMD=true NPF_RUSTC="$d/nope" bash "$SELF"
  fixture "$P" "$P"
  t preflight_on_train_pool_not_spot_red 1 env NPF_ROOT="$w" NPF_POOL_CMD=true NPF_TOOLS_CMD=true NPF_PROBE_CMD=true NPF_RUSTC="$d/rustc" bash "$SELF"
  fixture "$P" '[self-hosted, Linux, X64, pr-x64]'
  t preflight_plain_pr_x64_list_no_split_red 1 env NPF_ROOT="$w" NPF_POOL_CMD=true NPF_TOOLS_CMD=true NPF_PROBE_CMD=true NPF_RUSTC="$d/rustc" bash "$SELF"
  fixture "$P" "${PRE_RUNS_ON/\"docker\"/\"docker\",\"intel\"}"
  t intel_on_the_pr_branch_red 1 env NPF_ROOT="$w" NPF_POOL_CMD=true NPF_TOOLS_CMD=true NPF_PROBE_CMD=true NPF_RUSTC="$d/rustc" bash "$SELF"
  fixture "$P" "${PRE_RUNS_ON/\"clean-room\",\"intel\"/\"tier2\",\"docker\",\"ci\"}"
  t tier2_on_the_merge_group_branch_red 1 env NPF_ROOT="$w" NPF_POOL_CMD=true NPF_TOOLS_CMD=true NPF_PROBE_CMD=true NPF_RUSTC="$d/rustc" bash "$SELF"
  fixture "$P" '[self-hosted, Linux, X64, pr-x64]'
  t preflight_pool_drift_red 1 env NPF_ROOT="$w" NPF_POOL_CMD=true NPF_TOOLS_CMD=true NPF_PROBE_CMD=true NPF_RUSTC="$d/rustc" bash "$SELF"
  fixture "['self-hosted', 'Linux', 'X64', 'clean-room', 'intel']" "$PRE_RUNS_ON"
  t single_quoted_runs_on_green 0 env NPF_ROOT="$w" NPF_POOL_CMD=true NPF_TOOLS_CMD=true NPF_PROBE_CMD=true NPF_RUSTC="$d/rustc" bash "$SELF"
  fixture '[self-hosted, Linux, X64, clean-room]' '[self-hosted, Linux, X64, clean-room]'
  t train_on_bare_pool_is_the_7375_defect_red 1 env NPF_ROOT="$w" NPF_POOL_CMD=false NPF_TOOLS_CMD=true NPF_PROBE_CMD=true NPF_RUSTC="$d/rustc" bash "$SELF"
  # train readable, nightly-preflight job absent: rc 2 (cannot read), never a pass
  printf 'jobs:\n  train:\n    runs-on: [self-hosted, Linux, X64, clean-room, intel]\n' > "$w/.github/workflows/nightly.yml"
  t preflight_job_missing_red 2 env NPF_ROOT="$w" NPF_POOL_CMD=true NPF_TOOLS_CMD=true NPF_PROBE_CMD=true NPF_RUSTC="$d/rustc" bash "$SELF"
  # the real tree passes the wiring check; planted wiring defects on a copy of it are each red. real_workflow_wired also
  # proves continue-on-error in other nightly.yml lanes is allowed; defects 5-7 plant it in each preflight-lane job
  # (timeout-minutes 5 = preflight-verdict, 10 = preflight-scope, 20 = nightly-preflight) and must be red
  f="$HERE/../../.github/workflows/nightly.yml"
  t real_workflow_wired 0 bash "$SELF" --check-workflow "$f"
  while IFS=$'\t' read -r pat rep; do
    n=$((n + 1))
    awk -v p="$pat" -v r="$rep" '{ i = index($0, p); if (i) { $0 = substr($0, 1, i - 1) r substr($0, i + length(p)) } print }' "$f" > "$d/wf$n.yml"
    if cmp -s "$d/wf$n.yml" "$f"; then echo "  BAD   wiring defect $n changed nothing: $pat"; bad=$((bad + 1)); continue; fi
    t "wiring_defect_${n}[$pat]" 1 bash "$SELF" --check-workflow "$d/wf$n.yml"
  done <<'W'
  schedule:	  schedulex:
  schedule:	  pull_request:\n  schedule:
  schedule:	  merge_group:\n  schedule:
    timeout-minutes: 10	    timeout-minutes: 10\n    paths: [src/**]
    timeout-minutes: 5	    continue-on-error: true
    timeout-minutes: 10	    continue-on-error: true
    timeout-minutes: 20	    continue-on-error: true
    name: nightly-preflight	    name: nightly-preflight-x
    if: always()	    if: success()
github.event_name == 'pull_request' && 	
"tier2","docker","ci"]	"tier2","docker","ci","intel"]
"clean-room","intel"]	"tier2","docker","ci"]
    runs-on: ${{ github.event_name	runs-on: ubuntu-latest # ${{ github.event_name
needs.preflight-scope.outputs.applicable == 'yes'	true
          bash scripts/ci/nightly_preflight.sh	          echo skipped
          out="$(bash scripts/ci/nightly_preflight_scope.sh 	          out="$(echo scope
        run: bash scripts/ci/nightly_preflight.sh --verdict	        run: echo verdict
W
  # Finding 5: underscore/uppercase job boundaries must prevent subsequent helper jobs from satisfying verdict/preflight checks
  fill() { awk -v r="$PRE_RUNS_ON" '{ i = index($0, "@RO@"); if (i) { $0 = substr($0, 1, i - 1) r substr($0, i + 4) } print }' "$1" > "$1.x" && mv "$1.x" "$1"; }
  cat > "$d/wf_boundary_verdict.yml" <<'WF'
on:
  schedule:
    - cron: '0 3 * * *'
jobs:
  preflight-scope:
    runs-on: ubuntu-latest
    steps:
      - run: |
          out="$(bash scripts/ci/nightly_preflight_scope.sh "$BASE_SHA" HEAD)"
  nightly-preflight:
    if: needs.preflight-scope.outputs.applicable == 'yes'
    runs-on: @RO@
    steps:
      - run: |
          bash scripts/ci/nightly_preflight.sh
  preflight-verdict:
    name: nightly-preflight
    steps:
      - run: bash scripts/ci/nightly_preflight.sh --verdict
  preflight-verdict_Helper:
    if: always()
    steps:
      - run: echo noop
WF
  fill "$d/wf_boundary_verdict.yml"
  t wf_job_boundary_verdict_red 1 bash "$SELF" --check-workflow "$d/wf_boundary_verdict.yml"
  cat > "$d/wf_boundary_pool.yml" <<'WF'
on:
  schedule:
    - cron: '0 3 * * *'
jobs:
  preflight-scope:
    runs-on: ubuntu-latest
    steps:
      - run: |
          out="$(bash scripts/ci/nightly_preflight_scope.sh "$BASE_SHA" HEAD)"
  nightly-preflight:
    if: needs.preflight-scope.outputs.applicable == 'yes'
    runs-on: ubuntu-latest
    steps:
      - run: |
          bash scripts/ci/nightly_preflight.sh
  nightly-preflight_Helper:
    runs-on: @RO@
  preflight-verdict:
    name: nightly-preflight
    if: always()
    steps:
      - run: bash scripts/ci/nightly_preflight.sh --verdict
WF
  fill "$d/wf_boundary_pool.yml"
  t wf_job_boundary_preflight_pool_red 1 bash "$SELF" --check-workflow "$d/wf_boundary_pool.yml"
  cat > "$d/wf_boundary_gate.yml" <<'WF'
on:
  schedule:
    - cron: '0 3 * * *'
jobs:
  preflight-scope:
    runs-on: ubuntu-latest
    steps:
      - run: |
          out="$(bash scripts/ci/nightly_preflight_scope.sh "$BASE_SHA" HEAD)"
  nightly-preflight:
    runs-on: @RO@
    steps:
      - run: |
          bash scripts/ci/nightly_preflight.sh
  nightly-preflight_helper:
    if: needs.preflight-scope.outputs.applicable == 'yes'
  preflight-verdict:
    name: nightly-preflight
    if: always()
    steps:
      - run: bash scripts/ci/nightly_preflight.sh --verdict
WF
  fill "$d/wf_boundary_gate.yml"
  t wf_job_boundary_preflight_gate_red 1 bash "$SELF" --check-workflow "$d/wf_boundary_gate.yml"
  # Cross-lane isolation: another job in multi-lane nightly.yml carrying the name or script call must NOT satisfy the preflight-lane job
  cat > "$d/wf_cross_name.yml" <<'WF'
on:
  schedule:
    - cron: '0 3 * * *'
jobs:
  preflight-scope:
    runs-on: ubuntu-latest
    steps:
      - run: |
          out="$(bash scripts/ci/nightly_preflight_scope.sh "$BASE_SHA" HEAD)"
  nightly-preflight:
    if: needs.preflight-scope.outputs.applicable == 'yes'
    runs-on: @RO@
    steps:
      - run: |
          bash scripts/ci/nightly_preflight.sh
  preflight-verdict:
    name: wrong-name
    if: always()
    steps:
      - run: bash scripts/ci/nightly_preflight.sh --verdict
  other-lane:
    name: nightly-preflight
    runs-on: ubuntu-latest
WF
  fill "$d/wf_cross_name.yml"
  t wf_cross_lane_aggregator_name_red 1 bash "$SELF" --check-workflow "$d/wf_cross_name.yml"
  cat > "$d/wf_cross_preflight_script.yml" <<'WF'
on:
  schedule:
    - cron: '0 3 * * *'
jobs:
  preflight-scope:
    runs-on: ubuntu-latest
    steps:
      - run: |
          out="$(bash scripts/ci/nightly_preflight_scope.sh "$BASE_SHA" HEAD)"
  nightly-preflight:
    if: needs.preflight-scope.outputs.applicable == 'yes'
    runs-on: @RO@
    steps:
      - run: echo skipped
  preflight-verdict:
    name: nightly-preflight
    if: always()
    steps:
      - run: bash scripts/ci/nightly_preflight.sh --verdict
  other-lane:
    runs-on: ubuntu-latest
    steps:
      - run: |
          bash scripts/ci/nightly_preflight.sh
WF
  fill "$d/wf_cross_preflight_script.yml"
  t wf_cross_lane_preflight_script_red 1 bash "$SELF" --check-workflow "$d/wf_cross_preflight_script.yml"
  cat > "$d/wf_cross_scope_script.yml" <<'WF'
on:
  schedule:
    - cron: '0 3 * * *'
jobs:
  preflight-scope:
    runs-on: ubuntu-latest
    steps:
      - run: echo skipped
  nightly-preflight:
    if: needs.preflight-scope.outputs.applicable == 'yes'
    runs-on: @RO@
    steps:
      - run: |
          bash scripts/ci/nightly_preflight.sh
  preflight-verdict:
    name: nightly-preflight
    if: always()
    steps:
      - run: bash scripts/ci/nightly_preflight.sh --verdict
  other-lane:
    runs-on: ubuntu-latest
    steps:
      - run: |
          out="$(bash scripts/ci/nightly_preflight_scope.sh "$BASE_SHA" HEAD)"
WF
  fill "$d/wf_cross_scope_script.yml"
  t wf_cross_lane_scope_script_red 1 bash "$SELF" --check-workflow "$d/wf_cross_scope_script.yml"
  cat > "$d/wf_cross_verdict_script.yml" <<'WF'
on:
  schedule:
    - cron: '0 3 * * *'
jobs:
  preflight-scope:
    runs-on: ubuntu-latest
    steps:
      - run: |
          out="$(bash scripts/ci/nightly_preflight_scope.sh "$BASE_SHA" HEAD)"
  nightly-preflight:
    if: needs.preflight-scope.outputs.applicable == 'yes'
    runs-on: @RO@
    steps:
      - run: |
          bash scripts/ci/nightly_preflight.sh
  preflight-verdict:
    name: nightly-preflight
    if: always()
    steps:
      - run: echo skipped
  other-lane:
    runs-on: ubuntu-latest
    steps:
      - run: bash scripts/ci/nightly_preflight.sh --verdict
WF
  fill "$d/wf_cross_verdict_script.yml"
  t wf_cross_lane_verdict_script_red 1 bash "$SELF" --check-workflow "$d/wf_cross_verdict_script.yml"
  echo "$PROG self-test: $bad broke"
  [ "$bad" = 0 ]
}

mutants() { # planted defects in THIS script: each must turn --self-test red
  local n=0 bad=0 pat rep src out
  d="$(mktemp -d "${TMPDIR:-/tmp}/npf-m.XXXXXX")" || exit 2
  trap 'rm -rf -- "${d:?}"' EXIT
  src="$(cat "$HERE/$PROG")"
  while IFS=$'\t' read -r pat rep; do
    n=$((n + 1))
    out="${src/"$pat"/"$rep"}"
    if [ "$out" = "$src" ]; then echo "  BAD   mutant $n changed nothing: $pat"; bad=$((bad + 1)); continue; fi
    # the mutant lives beside the real scripts so its HERE still finds the real workflow
    printf '%s\n' "$out" > "$HERE/.npf-mutant-$$.sh"
    if bash "$HERE/.npf-mutant-$$.sh" --self-test > /dev/null 2>&1; then
      echo "  BAD   mutant $n SURVIVED: $pat -> $rep"; bad=$((bad + 1))
    else echo "  ok    mutant $n killed: $pat -> $rep"; fi
    rm -f "${HERE:?}/.npf-mutant-$$.sh"
  done <<'M'
[ "$b" != "$PRE_RUNS_ON" ]	[ "$b" = "$PRE_RUNS_ON" ] && false
[ "$have" != "$want" ]	[ "$have" = "never" ]
if ! out="$(bash -c "${NPF_PROBE_CMD	if false; then out="$(bash -c "${NPF_PROBE_CMD
    no:skipped) echo	    no:success) echo
    yes:success) echo	    yes:*) echo
[ "$scope" = success ] ||	true ||
for s in routing tools credentials	for s in routing tools
[ "$bad" -eq 0 ] && echo "PREFLIGHT OK	echo "PREFLIGHT OK
chk no_paths_filter "! grep	chk no_paths_filter "grep
chk no_continue_on_error "! awk	chk no_continue_on_error "true || awk
(preflight-scope|nightly-preflight|preflight-verdict):/{j=1;next}	(nightly-preflight|preflight-verdict):/{j=1;next}
(preflight-scope|nightly-preflight|preflight-verdict):/{j=1;next}	(preflight-scope|preflight-verdict):/{j=1;next}
(preflight-scope|nightly-preflight|preflight-verdict):/{j=1;next}	(preflight-scope|nightly-preflight):/{j=1;next}
/{j=0} j&&/continue-on-error/	/{j=0} /continue-on-error/
tr "[],\"'" '     '	tr '[],"' '    '
sub(/(^|[[:space:]]+)#.*$/, "");	if (/^[[:space:]]*#/) next;
chk aggregator_always "awk '/^  preflight-verdict:/{j=1;next} /^  [A-Za-z0-9_-]+:/{j=0}	chk aggregator_always "awk '/^  preflight-verdict:/{j=1;next} /^  [a-z0-9-]+:\$/{j=0}
chk preflight_runs_on_event_split "awk -v r=\"\$PRE_RUNS_ON\" '/^  nightly-preflight:/{j=1;next} /^  [A-Za-z0-9_-]+:/{j=0}	chk preflight_runs_on_event_split "awk -v r=\"\$PRE_RUNS_ON\" '/^  nightly-preflight:/{j=1;next} /^  [a-z0-9-]+:\$/{j=0}
chk preflight_gated_on_scope "awk '/^  nightly-preflight:/{j=1;next} /^  [A-Za-z0-9_-]+:/{j=0}	chk preflight_gated_on_scope "awk '/^  nightly-preflight:/{j=1;next} /^  [a-z0-9-]+:\$/{j=0}
j&&/^    name: nightly-preflight\$/	/^    name: nightly-preflight\$/
j&&/^ +bash scripts\\/ci\\/nightly_preflight\\.sh\$/	/^ +bash scripts\\/ci\\/nightly_preflight\\.sh\$/
j&&/nightly_preflight_scope\\.sh \"\\\$BASE_SHA\"/	/nightly_preflight_scope\\.sh \"\\\$BASE_SHA\"/
j&&/nightly_preflight\\.sh --verdict/	/nightly_preflight\\.sh --verdict/
M
  echo "$PROG mutants: $n planted, $bad not killed"
  [ "$bad" = 0 ]
}

case "${1:-}" in
  --self-test) self_test; exit $? ;;
  --mutants) mutants; exit $? ;;
  --verdict) [ $# -eq 4 ] || { echo "usage: $PROG --verdict SCOPE APPLICABLE PREFLIGHT" >&2; exit 2; }; verdict "$2" "$3" "$4"; exit $? ;;
  --check-workflow) check_workflow "${2:-}"; exit $? ;;
  "") run; exit $? ;;
  *) echo "usage: $PROG [--verdict S A P | --check-workflow F | --self-test | --mutants]"; [ "$1" = -h ] || [ "$1" = --help ]; exit $? ;;
esac
