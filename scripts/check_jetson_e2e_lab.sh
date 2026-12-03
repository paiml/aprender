#!/usr/bin/env bash
# #7816 build step 1: the LAB guard for the Jetson showcase e2e nightly.
#
# Two judgements, one exit code:
#   1. The workflow judge. jetson-e2e-nightly.yml is LAB: its only triggers are
#      schedule and workflow_dispatch. A pull_request, pull_request_target,
#      merge_group, release (or any other event) trigger, or any
#      continue-on-error key, is a finding and exits 1.
#      When the workflow does not exist yet, the guard says so and skips the judge.
#   2. The command coverage report. Every command registered in
#      contracts/apr-cli-commands-v1.yaml that has no case file under
#      ci/jetson-e2e/cases.d/<command>.case prints "not measured: <command>".
#      That is a report line, never a failure.
#
# Exit: 0 clean (report lines may follow), 1 a judge finding, 2 caller or tooling error.
# Usage: check_jetson_e2e_lab.sh [WORKFLOW]     check_jetson_e2e_lab.sh --self-test
set -euo pipefail

here=$(cd -- "$(dirname -- "$0")/.." && pwd)
WF_DEFAULT="$here/.github/workflows/jetson-e2e-nightly.yml"
REGISTRY="$here/contracts/apr-cli-commands-v1.yaml"
CASES_DIR="$here/ci/jetson-e2e/cases.d"

# The only triggers a LAB lane may carry.
ALLOWED_EVENTS="schedule workflow_dispatch"

# Judge one workflow file. Prints one finding per line; returns 0 clean, 1 findings, 2 unreadable.
check_workflow() {
  local wf="$1" on_text findings=0 line key value
  if [ ! -r "$wf" ]; then
    echo "UNREADABLE: $wf"
    return 2
  fi
  # The on: block: the top-level on: line and every indented line after it, up to the next top-level key.
  # Comments are dropped first, so a commented-out trigger is not a trigger.
  on_text=$(sed -e 's/#.*$//' "$wf" | awk '
    /^on:/ { inon = 1; print; next }
    inon && /^[^[:space:]]/ { inon = 0 }
    inon { print }')
  if [ -z "$on_text" ]; then
    echo "FINDING: no on: block"
    return 1
  fi
  # A flow-style on: value (on: [..] or on: {..}) is not judged: refuse rather than guess.
  value=$(printf '%s\n' "$on_text" | head -n 1 | sed -e 's/^on:[[:space:]]*//')
  if [ -n "$value" ]; then
    echo "FINDING: flow-style on: value is not judged: $value"
    findings=$((findings + 1))
  fi
  # Block-form triggers sit at exactly two spaces under on:. Each must be in the allowlist.
  while IFS= read -r line; do
    case "$line" in
      "  "[A-Za-z_]*":"*)
        key=${line#  }
        key=${key%%:*}
        case " $ALLOWED_EVENTS " in
          *" $key "*) ;;
          *) echo "FINDING: trigger '$key' is not allowed on a LAB lane"; findings=$((findings + 1)) ;;
        esac
        ;;
    esac
  done < <(printf '%s\n' "$on_text" | tail -n +2)
  # continue-on-error is banned in every job and step (comments already dropped).
  while IFS= read -r line; do
    echo "FINDING: continue-on-error is banned: $line"
    findings=$((findings + 1))
  done < <(sed -e 's/#.*$//' "$wf" | grep -n 'continue-on-error' || true)
  if [ "$findings" -gt 0 ]; then
    return 1
  fi
  echo "workflow judge: clean ($wf)"
  return 0
}

# Report unmeasured commands. Prints "not measured: <name>" per gap and a coverage line; returns 0, or 2 on a missing registry.
check_coverage() {
  local reg="$1" cases="$2" name total=0 measured=0
  if [ ! -r "$reg" ]; then
    echo "UNREADABLE registry: $reg"
    return 2
  fi
  # Names under the top-level commands: block, two-space "  - name:" entries only.
  while IFS= read -r name; do
    total=$((total + 1))
    if [ -f "$cases/$name.case" ]; then
      measured=$((measured + 1))
    else
      echo "not measured: $name"
    fi
  done < <(awk '
    /^commands:/ { f = 1; next }
    /^[A-Za-z_-]+:/ { f = 0 }
    f && /^  - name:/ { sub(/^  - name:[ \t]*/, ""); gsub(/["\r ]/, ""); print }' "$reg")
  echo "coverage: $measured/$total commands measured"
  return 0
}

self_test() {
  local t fails=0 rc out
  t=$(mktemp -d) || return 2
  trap "rm -rf '$t'" EXIT

  mkdir -p "$t/cases.d"
  printf 'name: x\n' >"$t/cases.d/alpha.case"
  printf 'commands:\n  - name: alpha\n    help: a\n  - name: beta\n    help: b\n' >"$t/reg.yaml"

  cat >"$t/clean.yml" <<'EOF'
name: Jetson e2e LAB nightly
on:
  schedule:
    - cron: '30 0 * * *'
  workflow_dispatch:
    inputs:
      model:
        description: 'release tag to pull'
        required: false
EOF
  cat >"$t/pr.yml" <<'EOF'
on:
  schedule:
    - cron: '30 0 * * *'
  pull_request:
    branches: [main]
EOF
  cat >"$t/mg.yml" <<'EOF'
on:
  merge_group:
  workflow_dispatch:
EOF
  cat >"$t/rel.yml" <<'EOF'
on:
  workflow_dispatch:
  release:
    types: [published]
EOF
  cat >"$t/coe.yml" <<'EOF'
on:
  workflow_dispatch:
jobs:
  edge:
    runs-on: self-hosted
    continue-on-error: true
EOF
  cat >"$t/flow.yml" <<'EOF'
on: [pull_request]
EOF
  cat >"$t/push.yml" <<'EOF'
on:
  push:
    branches: [main]
EOF
  cat >"$t/commented.yml" <<'EOF'
on:
  schedule:
    - cron: '30 0 * * *'
  # pull_request: never. A comment is not a trigger.
  workflow_dispatch:
jobs:
  edge:
    runs-on: self-hosted
    # continue-on-error is forbidden here, so this comment is documentation only.
EOF

  expect_rc() { # name want_rc got_rc
    if [ "$2" = "$3" ]; then
      echo "PASS $1 (rc=$3)"
    else
      echo "FAIL $1 (want rc=$2, got rc=$3)"
      fails=$((fails + 1))
    fi
  }

  rc=0; check_workflow "$t/clean.yml" >/dev/null 2>&1 || rc=$?; expect_rc "clean schedule+dispatch" 0 "$rc"
  rc=0; check_workflow "$t/pr.yml" >/dev/null 2>&1 || rc=$?; expect_rc "planted pull_request trigger" 1 "$rc"
  rc=0; check_workflow "$t/mg.yml" >/dev/null 2>&1 || rc=$?; expect_rc "planted merge_group trigger" 1 "$rc"
  rc=0; check_workflow "$t/rel.yml" >/dev/null 2>&1 || rc=$?; expect_rc "planted release trigger" 1 "$rc"
  rc=0; check_workflow "$t/coe.yml" >/dev/null 2>&1 || rc=$?; expect_rc "planted continue-on-error" 1 "$rc"
  rc=0; check_workflow "$t/flow.yml" >/dev/null 2>&1 || rc=$?; expect_rc "flow-style on: [pull_request]" 1 "$rc"
  rc=0; check_workflow "$t/push.yml" >/dev/null 2>&1 || rc=$?; expect_rc "push trigger outside allowlist" 1 "$rc"
  rc=0; check_workflow "$t/commented.yml" >/dev/null 2>&1 || rc=$?; expect_rc "commented-out trigger and key" 0 "$rc"

  rc=0; out=$(check_workflow "$t/absent.yml" 2>&1) || rc=$?
  if [ "$rc" = 2 ]; then echo "PASS unreadable workflow is a caller error (rc=2)"; else echo "FAIL unreadable workflow (want rc=2, got rc=$rc)"; fails=$((fails + 1)); fi

  rc=0; out=$(check_coverage "$t/reg.yaml" "$t/cases.d" 2>&1) || rc=$?
  expect_rc "coverage with one planted gap" 0 "$rc"
  case "$out" in
    *"not measured: beta"*) echo "PASS gap reported as not measured" ;;
    *) echo "FAIL gap not reported: $out"; fails=$((fails + 1)) ;;
  esac
  case "$out" in
    *"not measured: alpha"*) echo "FAIL measured command reported as a gap"; fails=$((fails + 1)) ;;
    *) echo "PASS measured command not reported" ;;
  esac

  if [ "$fails" -eq 0 ]; then echo "self-test: all cases pass"; return 0; fi
  echo "self-test: $fails case(s) FAILED"
  return 1
}

main() {
  if [ "${1:-}" = "--self-test" ]; then
    self_test
    return $?
  fi
  local wf="${1:-$WF_DEFAULT}" rc=0
  if [ ! -f "$wf" ]; then
    echo "jetson-e2e-nightly.yml not present yet: workflow judge skipped (exit 0)"
  else
    rc=0; check_workflow "$wf" || rc=$?
    if [ "$rc" -ne 0 ]; then return "$rc"; fi
  fi
  check_coverage "$REGISTRY" "$CASES_DIR"
}

main "$@"
