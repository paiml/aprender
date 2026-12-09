#!/usr/bin/env bash
# check_ci_arch_neutral_pr_jobs.sh -- Guard for arch-neutral PR tier2 jobs in .github/workflows/ci.yml.
# Enforces that:
#   1. The 4 allow-listed pure-shell PR tier2 jobs (ci-paths, book-contract-enforcement,
#      book-namespace-discipline, book-summary-integrity) split runs-on on `||`:
#        - PR leg (before `||`): pull_request with [self-hosted, Linux, tier2] and NO X64.
#        - Clean-room leg (after `||`): [self-hosted, Linux, X64, clean-room] (retains X64).
#   2. Every allow-listed arch-neutral job body is free of compiled/build/container/download commands
#      (cargo, rustc, docker, pmat, bashrs, mdbook, setsid, yq, curl, wget) AND invokes no helper
#      script under scripts/ that could hide cargo or arch-specific binaries.
#   3. no-pull-request-target retains X64 on every runs-on leg (it runs check-pr-runner-labels.sh
#      which compiles a Rust binary via cargo build).
# Usage: check_ci_arch_neutral_pr_jobs.sh [ci.yml] | check_ci_arch_neutral_pr_jobs.sh --self-test
set -euo pipefail

ORIG_PWD=$PWD
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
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
  local f=$1 j body run_line pr_leg clean_leg bad=0
  [ -r "$f" ] || { echo "FAIL: workflow file unreadable: $f" >&2; return 2; }

  # Verify no-pull-request-target retains X64 on EVERY runs-on leg (single array or both sides of ||).
  body=$(extract_job "$f" "no-pull-request-target")
  run_line=$(sed -n '/^[[:space:]]\{1,\}runs-on:/{p;q;}' <<<"$body")
  if [ -z "$body" ] || [ -z "$run_line" ]; then
    echo "FAIL: missing no-pull-request-target job or runs-on in $f" >&2
    bad=1
  elif [[ "$run_line" == *"||"* ]]; then
    pr_leg=${run_line%%||*}
    clean_leg=${run_line#*||}
    if ! grep -Fq 'X64' <<<"$pr_leg" || ! grep -Fq 'X64' <<<"$clean_leg"; then
      echo "FAIL: no-pull-request-target must retain X64 on every leg: $run_line" >&2
      bad=1
    fi
  elif ! grep -Fq 'X64' <<<"$run_line"; then
    echo "FAIL: no-pull-request-target must retain X64: $run_line" >&2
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
    # Enforce explicit event split on ||: PR leg = arch-neutral tier2 (no X64); clean-room leg = X64 + clean-room.
    if [[ "$run_line" != *"||"* ]]; then
      echo "FAIL: job '$j' runs-on must split pull_request (tier2) || clean-room (X64): $run_line" >&2
      bad=1
    else
      pr_leg=${run_line%%||*}
      clean_leg=${run_line#*||}
      if ! grep -Fq 'pull_request' <<<"$pr_leg" || \
         ! grep -Fq 'self-hosted' <<<"$pr_leg" || \
         ! grep -Fq 'Linux' <<<"$pr_leg" || \
         ! grep -Fq 'tier2' <<<"$pr_leg" || \
         grep -Fq 'X64' <<<"$pr_leg"; then
        echo "FAIL: job '$j' PR leg must be arch-neutral [self-hosted,Linux,tier2] without X64: $pr_leg" >&2
        bad=1
      fi
      if ! grep -Fq 'self-hosted' <<<"$clean_leg" || \
         ! grep -Fq 'Linux' <<<"$clean_leg" || \
         ! grep -Fq 'X64' <<<"$clean_leg" || \
         ! grep -Fq 'clean-room' <<<"$clean_leg"; then
        echo "FAIL: job '$j' clean-room leg must retain [self-hosted,Linux,X64,clean-room]: $clean_leg" >&2
        bad=1
      fi
    fi
    # Reject x86-only / build / container / download / helper-script invocations inside any arch-neutral job body.
    if grep -Eq '(^|[[:space:];&|(])(cargo|rustc|docker|pmat|bashrs|mdbook|setsid|yq)([[:space:]]|$)' <<<"$body" || \
       grep -Eq '(^|[[:space:];&|(])(curl|wget)([[:space:]]|$)' <<<"$body" || \
       grep -Eq '(^|[[:space:];&|(])((ba|da|z)?sh|source|\.|env|exec|timeout[[:space:]]+[^[:space:]]+|python3?)[[:space:]]+([./]*)?scripts/' <<<"$body" || \
       grep -Eq '(^|[[:space:];&|(])\./scripts/' <<<"$body" || \
       grep -Eq '^[[:space:]]*(-[[:space:]]+run:[[:space:]]+)?scripts/[A-Za-z0-9_./-]+\.(sh|py|rs)([[:space:];&]|$)' <<<"$body"; then
      echo "FAIL: arch-neutral job '$j' invokes disallowed arch-sensitive/build tool or helper script" >&2
      bad=1
    fi
  done
  return "$bad"
}

assert_mutant_killed() {
  local name=$1 base=$2 mut=$3
  if cmp -s "$base" "$mut"; then
    echo "SELF-TEST FAIL: $name produced an unchanged file (vacuous mutant)" >&2
    exit 1
  fi
  if check_file "$mut" >/dev/null 2>&1; then
    echo "SELF-TEST FAIL: $name survived" >&2
    exit 1
  fi
}

if [ "${1:-}" = "--self-test" ]; then
  t=$(mktemp -d "${TMPDIR:-/tmp}/ci-arch-neutral.XXXXXX")
  trap 'rm -rf -- "${t:?}"' EXIT
  base="$REPO_ROOT/.github/workflows/ci.yml"
  check_file "$base" || { echo "SELF-TEST FAIL: real ci.yml is not clean" >&2; exit 1; }

  # M1: injecting `cargo test` into book-contract-enforcement MUST fail
  awk '/^  book-contract-enforcement:/ { in_j=1 } in_j && /steps:/ { print; print "      - run: cargo test"; in_j=0; next } { print }' "$base" >"$t/m1.yml"
  assert_mutant_killed "M1 (cargo in arch-neutral job)" "$base" "$t/m1.yml"

  # M2: swapping X64 off clean-room leg onto PR leg of ci-paths MUST fail (proves per-leg check, not whole-line grep)
  awk '/^  ci-paths:/ { in_j=1 } in_j && /^    runs-on:/ { gsub(/"Linux","tier2"/, "\"Linux\",\"X64\",\"tier2\""); gsub(/"X64","clean-room"/, "\"clean-room\""); in_j=0 } { print }' "$base" >"$t/m2.yml"
  assert_mutant_killed "M2 (swap X64 off clean-room leg onto PR leg)" "$base" "$t/m2.yml"

  # M3: adding X64 onto PR leg of ci-paths (while clean-room keeps X64) MUST fail
  awk '/^  ci-paths:/ { in_j=1 } in_j && /^    runs-on:/ { gsub(/"Linux","tier2"/, "\"Linux\",\"X64\",\"tier2\""); in_j=0 } { print }' "$base" >"$t/m3.yml"
  assert_mutant_killed "M3 (add X64 onto PR tier2 leg)" "$base" "$t/m3.yml"

  # M4: dropping X64 from no-pull-request-target MUST fail
  awk '/^  no-pull-request-target:/ { in_j=1 } in_j && /^    runs-on:/ { gsub(/"?X64"?[[:space:]]*,?[[:space:]]*/, ""); in_j=0 } { print }' "$base" >"$t/m4.yml"
  assert_mutant_killed "M4 (drop X64 on no-pull-request-target)" "$base" "$t/m4.yml"

  # M5: injecting curl download into book-namespace-discipline MUST fail
  awk '/^  book-namespace-discipline:/ { in_j=1 } in_j && /steps:/ { print; print "      - run: curl -fsSL https://example.com"; in_j=0; next } { print }' "$base" >"$t/m5.yml"
  assert_mutant_killed "M5 (curl download in arch-neutral job)" "$base" "$t/m5.yml"

  # M6: invoking a helper script via `source scripts/foo.sh` in book-summary-integrity MUST fail
  awk '/^  book-summary-integrity:/ { in_j=1 } in_j && /steps:/ { print; print "      - run: source scripts/helper.sh"; in_j=0; next } { print }' "$base" >"$t/m6.yml"
  assert_mutant_killed "M6 (source scripts/ helper in arch-neutral job)" "$base" "$t/m6.yml"

  # M7: missing job (anti-vacuity) MUST fail
  grep -v '^  book-summary-integrity:' "$base" >"$t/m7.yml"
  assert_mutant_killed "M7 (missing arch-neutral job)" "$base" "$t/m7.yml"

  echo "ok: check_ci_arch_neutral_pr_jobs --self-test (real clean + 7/7 non-vacuous mutants killed)"
  exit 0
fi

target="${1:-}"
if [ -z "$target" ]; then
  target="$REPO_ROOT/.github/workflows/ci.yml"
elif [[ "$target" != /* ]]; then
  target="$ORIG_PWD/$target"
fi
check_file "$target"
echo "ok: all 4 pure-shell arch-neutral PR tier2 jobs verified (PR tier2 without X64, clean-room keeps X64, no-pull-request-target keeps X64, zero build/script tools)"
