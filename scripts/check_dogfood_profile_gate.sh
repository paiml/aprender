#!/usr/bin/env bash
# check_dogfood_profile_gate.sh — Regression guard for #9755:
# verifies scripts/dogfood.sh invokes `aprender-profile validate` (not retired
# `renacer`) and that a planted trace difference makes `aprender-profile validate`
# fail against a baseline recorded with the same version.
#
# Usage:
#   bash scripts/check_dogfood_profile_gate.sh [--profile-bin PATH]
#   bash scripts/check_dogfood_profile_gate.sh --self-test
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
DOGFOOD="${DOGFOOD_SCRIPT:-${REPO_ROOT}/scripts/dogfood.sh}"
PROFILE_BIN="${APRENDER_PROFILE_BIN:-}"
WORK_TMP=""

cleanup() {
  if [ -n "$WORK_TMP" ] && [ -d "$WORK_TMP" ]; then
    rm -rf -- "$WORK_TMP"
  fi
}
trap cleanup EXIT

check_dogfood_wiring() {
  local script="$1"
  if [ ! -f "$script" ]; then
    echo "FAIL  anti-vacuity: missing $script" >&2
    return 1
  fi
  if ! grep -Fq 'command -v aprender-profile' "$script"; then
    echo "FAIL  $script does not probe aprender-profile" >&2
    return 1
  fi
  if ! grep -Fq 'gate aprender-profile aprender-profile validate --baseline .renacer --ignore-timing -- "$BINPATH" --version' "$script"; then
    echo "FAIL  $script does not invoke aprender-profile validate --baseline .renacer --ignore-timing" >&2
    return 1
  fi
  if grep -Fq 'command -v renacer' "$script" || grep -Fq 'gate renacer renacer validate' "$script"; then
    echo "FAIL  $script still starts retired renacer binary" >&2
    return 1
  fi
  echo "ok    dogfood wiring invokes aprender-profile validate"
}

check_planted_trace_diff() {
  local bin="$1"
  WORK_TMP="$(mktemp -d)"

  local base_dir="${WORK_TMP}/baseline"
  local true_bin="/bin/true"
  local echo_bin="/bin/echo"

  if ! "$bin" validate --generate "$base_dir" -- "$true_bin" >/dev/null 2>&1; then
    echo "FAIL  aprender-profile validate --generate failed" >&2
    return 1
  fi
  if [ ! -d "$base_dir" ] || [ -z "$(ls -A "$base_dir")" ]; then
    echo "FAIL  anti-vacuity: --generate produced empty baseline dir" >&2
    return 1
  fi
  if ! "$bin" validate --baseline "$base_dir" --ignore-timing -- "$true_bin" >/dev/null 2>&1; then
    echo "FAIL  aprender-profile validate failed on matching trace" >&2
    return 1
  fi
  echo "ok    matching trace passes aprender-profile validate"

  if "$bin" validate --baseline "$base_dir" --ignore-timing -- "$echo_bin" "planted-trace-difference" >/dev/null 2>&1; then
    echo "FAIL  planted trace difference was NOT caught by aprender-profile validate" >&2
    return 1
  fi
  echo "ok    planted trace difference fails aprender-profile validate (RED)"
}

run_self_test() {
  WORK_TMP="$(mktemp -d)"

  # Known-bad 1: missing script -> must fail (anti-vacuity)
  if check_dogfood_wiring "${WORK_TMP}/missing.sh" >/dev/null 2>&1; then
    echo "FAIL  self-test: missing script was not rejected" >&2
    return 1
  fi
  # Known-bad 2: retired renacer invocation -> must fail
  cat > "${WORK_TMP}/bad_renacer.sh" <<'EOF'
if command -v renacer >/dev/null 2>&1 && [ -f renacer.toml ]; then
  gate renacer renacer validate --baseline .renacer -- "$BINPATH" --version
fi
EOF
  if check_dogfood_wiring "${WORK_TMP}/bad_renacer.sh" >/dev/null 2>&1; then
    echo "FAIL  self-test: retired renacer wiring was not rejected" >&2
    return 1
  fi
  # Known-good: real scripts/dogfood.sh -> must pass
  check_dogfood_wiring "$DOGFOOD" >/dev/null
  echo "PASS  check_dogfood_profile_gate.sh --self-test (3/3 cases)"
}

if [[ "${1:-}" == "--self-test" ]]; then
  run_self_test
  exit 0
fi

if [[ "${1:-}" == "--profile-bin" ]]; then
  if [ "$#" -lt 2 ]; then
    echo "usage: $0 [--profile-bin PATH | --self-test]" >&2
    exit 2
  fi
  PROFILE_BIN="$2"
fi

check_dogfood_wiring "$DOGFOOD"

if [ -z "$PROFILE_BIN" ]; then
  PROFILE_BIN="$(command -v aprender-profile 2>/dev/null || true)"
fi
if [ -n "$PROFILE_BIN" ] && [ -x "$PROFILE_BIN" ]; then
  check_planted_trace_diff "$PROFILE_BIN"
else
  echo "FAIL  aprender-profile binary not found (pass --profile-bin PATH or put aprender-profile on PATH)" >&2
  exit 1
fi
echo "PASS  #9755 dogfood aprender-profile gate verified"
