#!/usr/bin/env bash
# check_ci_arch_neutral_pr_jobs.sh -- Guard for arch-neutral PR tier2 jobs in .github/workflows/ci.yml.
# Enforces that:
#   1. The 4 allow-listed pure-shell PR tier2 jobs (ci-paths, book-contract-enforcement,
#      book-namespace-discipline, book-summary-integrity) retain X64 on their clean-room (push/main) leg.
#   2. Every allow-listed arch-neutral job body is free of compiled/build/container commands
#      (cargo, rustc, docker, pmat, bashrs, mdbook, setsid, curl, yq) AND calls no helper script
#      (scripts/) that could hide cargo or arch-specific binaries.
#   3. no-pull-request-target retains X64 because scripts/check-pr-runner-labels.sh builds a Rust judge via cargo.
# Usage: check_ci_arch_neutral_pr_jobs.sh [ci.yml] | check_ci_arch_neutral_pr_jobs.sh --self-test
set -euo pipefail

cd "$(dirname "$0")/.."
ARCH_NEUTRAL_JOBS="ci-paths book-contract-enforcement book-namespace-discipline book-summary-integrity"

extract_job() {
  local f=$1 j=$2
  awk -v j="$j" '
    $0 ~ "^  " j ":[[:space:]]*$" { in_j=1; print; next }
    in_j && /^  [A-Za-z0-9_-]+:[[:space:]]*$/ { exit }
    in_j { print }
  ' "$f"
}

check_file() {
  local f=$1 j body run_line bad=0
  [ -r "$f" ] || { echo "FAIL: workflow file unreadable: $f" >&2; return 2; }

  # Verify no-pull-request-target retains X64 (builds aprender-pr-runner-labels via cargo).
  body=$(extract_job "$f" "no-pull-request-target")
  run_line=$(sed -n '/^[[:space:]]\{1,\}runs-on:/{p;q;}' <<<"$body")
  if [ -z "$body" ] || ! grep -Fq 'X64' <<<"$run_line"; then
    echo "FAIL: no-pull-request-target must retain X64 (runs cargo build via check-pr-runner-labels.sh)" >&2
    bad=1
  fi

  for j in $ARCH_NEUTRAL_JOBS; do
    body=$(extract_job "$f" "$j")
    if [ -z "$body" ]; then
      echo "FAIL: missing arch-neutral job '$j' in $f" >&2
      bad=1
      continue
    fi
    run_line=$(sed -n '/^[[:space:]]\{1,\}runs-on:/{p;q;}' <<<"$body")
    if [ -z "$run_line" ]; then
      echo "FAIL: job '$j' missing runs-on in $f" >&2
      bad=1
      continue
    fi
    # Clean-room (push/main) leg MUST retain X64.
    if ! grep -Eq 'X64.*clean-room|clean-room.*X64' <<<"$run_line"; then
      echo "FAIL: job '$j' clean-room leg must retain X64: $run_line" >&2
      bad=1
    fi
    # Reject x86-only / build / container / download / helper-script commands inside any arch-neutral job body.
    if grep -Eq '(^|[[:space:];&|])(cargo|rustc|docker|pmat|bashrs|mdbook|setsid|yq)([[:space:]]|$)' <<<"$body" || \
       grep -Eq '(^|[[:space:];&|])(curl|wget)([[:space:]]|$)' <<<"$body" || \
       grep -Eq '(^|[[:space:];&|])((ba)?sh[[:space:]]+scripts/|\./scripts/)' <<<"$body"; then
      echo "FAIL: arch-neutral job '$j' invokes disallowed arch-sensitive/build tool or helper script" >&2
      bad=1
    fi
  done
  return "$bad"
}

if [ "${1:-}" = "--self-test" ]; then
  t=$(mktemp -d "${TMPDIR:-/tmp}/ci-arch-neutral.XXXXXX")
  trap 'rm -rf -- "${t:?}"' EXIT
  base=".github/workflows/ci.yml"
  check_file "$base" || { echo "SELF-TEST FAIL: real ci.yml is not clean" >&2; exit 1; }

  # M1: injecting `cargo test` into book-contract-enforcement MUST fail
  awk '/^  book-contract-enforcement:/ { in_j=1 } in_j && /steps:/ { print; print "      - run: cargo test"; in_j=0; next } { print }' "$base" >"$t/m1.yml"
  if check_file "$t/m1.yml" >/dev/null 2>&1; then echo "SELF-TEST FAIL: M1 (cargo in arch-neutral job) survived" >&2; exit 1; fi

  # M2: dropping X64 from ci-paths clean-room leg MUST fail
  awk '/^  ci-paths:/ { in_j=1 } in_j && /^    runs-on:/ { gsub(/"X64","clean-room"/, "\"clean-room\""); in_j=0 } { print }' "$base" >"$t/m2.yml"
  if check_file "$t/m2.yml" >/dev/null 2>&1; then echo "SELF-TEST FAIL: M2 (drop X64 on clean-room leg) survived" >&2; exit 1; fi

  # M3: dropping X64 from no-pull-request-target MUST fail
  awk '/^  no-pull-request-target:/ { in_j=1 } in_j && /^    runs-on:/ { gsub(/X64, /, ""); in_j=0 } { print }' "$base" >"$t/m3.yml"
  if check_file "$t/m3.yml" >/dev/null 2>&1; then echo "SELF-TEST FAIL: M3 (drop X64 on no-pull-request-target) survived" >&2; exit 1; fi

  # M4: missing job (anti-vacuity) MUST fail
  grep -v '^  book-summary-integrity:' "$base" >"$t/m4.yml"
  if check_file "$t/m4.yml" >/dev/null 2>&1; then echo "SELF-TEST FAIL: M4 (missing job) survived" >&2; exit 1; fi

  echo "ok: check_ci_arch_neutral_pr_jobs --self-test (real clean + 4/4 mutants killed)"
  exit 0
fi

check_file "${1:-.github/workflows/ci.yml}"
echo "ok: all 4 pure-shell arch-neutral PR tier2 jobs verified (clean-room keeps X64, no-pull-request-target keeps X64, zero build/script tools)"
