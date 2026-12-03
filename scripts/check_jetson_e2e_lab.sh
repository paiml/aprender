#!/usr/bin/env bash
# check_jetson_e2e_lab.sh - the Jetson showcase e2e nightly is a LAB canary and
# must never block a merge or a release (C324, GATE/LAB rule; #7841, #7816).
#
# Modes:
#   workflow FILE              exit 1 if FILE has any trigger other than
#                              schedule / workflow_dispatch, or any continue-on-error
#   coverage REGISTRY CASES    report each registered command that has no case
#                              file as `not_measured <name>` (a report line, not
#                              a failure). Exit 1 if REGISTRY lists no commands.
#   selftest                   run the must-RED / must-GREEN case table
#
# Exit 0 = pass. Exit 1 = red. Exit 2 = usage error.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIXTURES="$HERE/testdata/jetson_e2e_lab"

# Print the trigger names of a workflow file, one per line.
# Handles `on: [a, b]`, `on: a`, and the block form with `  name:` or `  - name`.
workflow_triggers() {
  awk '
    /^on:[[:space:]]*\[/ {
      # A list that does not close on this line spans lines: fail closed.
      if ($0 !~ /\]/) { print "unparseable:multi-line inline list"; next }
      s = $0; sub(/^on:[[:space:]]*\[/, "", s); sub(/\].*$/, "", s)
      n = split(s, parts, ",")
      for (i = 1; i <= n; i++) { t = parts[i]; gsub(/[[:space:]]/, "", t); if (t != "") print t }
      next
    }
    /^on:[[:space:]]*[a-z_]+[[:space:]]*$/ {
      t = $0; sub(/^on:[[:space:]]*/, "", t); gsub(/[[:space:]]/, "", t); print t; next
    }
    /^on:[[:space:]]*$/ { inon = 1; next }
    inon && /^[^[:space:]#]/ { inon = 0 }
    inon && /^  [a-z_]+:/ { t = $1; sub(/:$/, "", t); print t; next }
    inon && /^  - [a-z_]+/ { t = $2; print t; next }
    # Any other indent-2 line (quoted key, `key :`, ...) cannot be parsed: fail closed.
    inon && /^  [^[:space:]#]/ { t = $0; gsub(/^[[:space:]]+/, "", t); print "unparseable:" t; next }
  ' "$1"
}

check_workflow() {
  local file="$1" rc=0 triggers t
  if [ ! -f "$file" ]; then
    echo "RED workflow not found: $file" >&2
    return 1
  fi
  triggers="$(workflow_triggers "$file")"
  if [ -z "$triggers" ]; then
    echo "RED no trigger found in $file (fail closed)" >&2
    return 1
  fi
  while IFS= read -r t; do
    case "$t" in
      schedule|workflow_dispatch) ;;
      *) echo "RED trigger '$t' in $file: a LAB canary runs on schedule and workflow_dispatch only" >&2; rc=1 ;;
    esac
  done <<< "$triggers"
  if grep -q 'continue-on-error' "$file"; then
    echo "RED continue-on-error in $file: a LAB canary never hides a failure" >&2
    rc=1
  fi
  if [ "$rc" -eq 0 ]; then echo "GREEN $file"; fi
  return "$rc"
}

check_coverage() {
  local registry="$1" cases="$2" total=0 measured=0 name
  if [ ! -f "$registry" ]; then
    echo "RED registry not found: $registry" >&2
    return 1
  fi
  while IFS= read -r name; do
    [ -n "$name" ] || continue
    total=$((total + 1))
    if [ -f "$cases/$name.case" ]; then
      measured=$((measured + 1))
    else
      echo "not_measured $name"
    fi
  done < <(awk '/^commands:/{inc=1; next} /^[^[:space:]#]/{inc=0} inc && /^  - name: /{print $3}' "$registry")
  if [ "$total" -eq 0 ]; then
    echo "RED registry lists no commands: $registry (refusing a vacuous pass)" >&2
    return 1
  fi
  echo "coverage measured=$measured registered=$total"
  return 0
}

selftest() {
  local fails=0 out
  expect_red() {
    if check_workflow "$FIXTURES/$1" >/dev/null 2>&1; then
      echo "FAIL must-RED passed: $1"; fails=$((fails + 1))
    else
      echo "ok   must-RED: $1"
    fi
  }
  expect_green() {
    if check_workflow "$FIXTURES/$1" >/dev/null 2>&1; then
      echo "ok   must-GREEN: $1"
    else
      echo "FAIL must-GREEN went red: $1"; fails=$((fails + 1))
    fi
  }
  expect_red red_pull_request.yml
  expect_red red_merge_group.yml
  expect_red red_push.yml
  expect_red red_continue_on_error.yml
  expect_red red_release.yml
  expect_red red_quoted_pull_request.yml
  expect_red red_spaced_pull_request.yml
  expect_red red_multiline_inline_on.yml
  expect_red red_no_trigger.yml
  expect_green green_schedule_dispatch.yml
  expect_green green_inline_on.yml

  out="$(check_coverage "$FIXTURES/registry_two.yaml" "$FIXTURES/cases.d")"
  if echo "$out" | grep -qx 'not_measured beta' && echo "$out" | grep -qx 'coverage measured=1 registered=2'; then
    echo "ok   coverage reports beta as not_measured"
  else
    echo "FAIL coverage report wrong: $out"; fails=$((fails + 1))
  fi
  out="$(check_coverage "$FIXTURES/registry_trailing.yaml" "$FIXTURES/cases.d")"
  if echo "$out" | grep -qx 'coverage measured=1 registered=2' && ! echo "$out" | grep -q FALSIFY; then
    echo "ok   coverage ignores sibling sections"
  else
    echo "FAIL coverage counted a non-commands section: $out"; fails=$((fails + 1))
  fi
  if check_coverage "$FIXTURES/registry_empty.yaml" "$FIXTURES/cases.d" >/dev/null 2>&1; then
    echo "FAIL empty registry passed"; fails=$((fails + 1))
  else
    echo "ok   empty registry refused"
  fi

  if [ "$fails" -ne 0 ]; then
    echo "selftest: $fails failure(s)"
    return 1
  fi
  echo "selftest: all rows as expected"
}

case "${1:-}" in
  workflow)  [ $# -eq 2 ] || { echo "usage: $0 workflow FILE" >&2; exit 2; }; check_workflow "$2" ;;
  coverage)  [ $# -eq 3 ] || { echo "usage: $0 coverage REGISTRY CASES_DIR" >&2; exit 2; }; check_coverage "$2" "$3" ;;
  selftest)  selftest ;;
  *) echo "usage: $0 {workflow FILE|coverage REGISTRY CASES_DIR|selftest}" >&2; exit 2 ;;
esac
