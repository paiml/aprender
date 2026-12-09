#!/usr/bin/env bash
# check_ci_arch_neutral_pr_jobs.sh -- Guard for the 4 arch-neutral PR tier2 jobs in .github/workflows/ci.yml.
# Enforces that:
#   1. Each of the 4 allow-listed jobs (ci-paths, book-contract-enforcement, book-namespace-discipline,
#      book-summary-integrity) uses the exact event-split runs-on expression:
#        github.event_name == 'pull_request' && fromJSON('["self-hosted","Linux","tier2"]') || fromJSON('["self-hosted","Linux","X64","clean-room"]')
#      (exact PR label set without X64; exact clean-room label set with X64; exact == 'pull_request' operator).
#   2. Every `uses:` step in those 4 jobs is strictly `actions/checkout@v7` (no third-party/compiled actions),
#      and job bodies do not invoke the denied build/container/download/helper-script tokens
#      (cargo, rustc, rustup, cc, gcc, clang, make, cmake, docker, podman, pmat, bashrs, mdbook, setsid,
#      yq, jq, curl, wget, or scripts/ invocations). This is a static workflow-text guard, not a shell sandbox.
#   3. no-pull-request-target retains X64 on every runs-on leg (it runs check-pr-runner-labels.sh
#      which compiles a Rust binary via cargo build).
# Usage: check_ci_arch_neutral_pr_jobs.sh [ci.yml] | check_ci_arch_neutral_pr_jobs.sh --self-test
set -euo pipefail

ORIG_PWD=$PWD
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
ARCH_NEUTRAL_JOBS="ci-paths book-contract-enforcement book-namespace-discipline book-summary-integrity"
EXACT_RUNS_ON="    runs-on: \${{ github.event_name == 'pull_request' && fromJSON('[\"self-hosted\",\"Linux\",\"tier2\"]') || fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"clean-room\"]') }}"

extract_job() {
  local f=$1 j=$2
  awk -v j="$j" '
    $0 ~ "^  " j ":[[:space:]]*$" { in_j=1; print; next }
    in_j && /^  [A-Za-z0-9_-]+:[[:space:]]*$/ { exit }
    in_j { print }
  ' "$f"
}

check_file() {
  local f=$1 j body run_line pr_leg clean_leg bad=0 uses_bad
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
    if [ "$run_line" != "$EXACT_RUNS_ON" ]; then
      echo "FAIL: job '$j' runs-on must match exact arch-neutral PR / X64 clean-room split: $run_line" >&2
      bad=1
    fi
    # Every `uses:` action inside the 4 jobs must be strictly actions/checkout@v7.
    uses_bad=$(grep -E '^[[:space:]]*(-[[:space:]]+)?uses:' <<<"$body" | grep -vE '^[[:space:]]*(-[[:space:]]+)?uses:[[:space:]]*actions/checkout@v7([[:space:]]*#.*)?$' || true)
    if [ -n "$uses_bad" ]; then
      echo "FAIL: arch-neutral job '$j' uses non-allow-listed action: $uses_bad" >&2
      bad=1
    fi
    # Reject denied build/container/download/helper-script invocations inside the job body.
    if grep -Eq '(^|[[:space:];&|(/"'\''])(cargo|rustc|rustup|gcc|clang|make|cmake|docker|podman|pmat|bashrs|mdbook|setsid|yq|jq)([[:space:];&|)"'\'']|$)' <<<"$body" || \
       grep -Eq '(^|[[:space:];&|(/"'\''])(curl|wget)([[:space:];&|)"'\'']|$)' <<<"$body" || \
       grep -Eq '(^|[[:space:];&|(])((ba|da|z)?sh|source|\.|env|exec|timeout[[:space:]]+[^[:space:]]+|python3?)[[:space:]]+([./]*)?scripts/' <<<"$body" || \
       grep -Eq '(^|[[:space:];&|(])\./scripts/' <<<"$body" || \
       grep -Eq '^[[:space:]]*(-[[:space:]]+run:[[:space:]]+)?scripts/[A-Za-z0-9_./-]+\.(sh|py|rs)([[:space:];&]|$)' <<<"$body"; then
      echo "FAIL: arch-neutral job '$j' invokes denied build/container/download tool or helper script" >&2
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

  # M2: swapping X64 off clean-room leg onto PR leg of ci-paths MUST fail
  awk '/^  ci-paths:/ { in_j=1 } in_j && /^    runs-on:/ { gsub(/"Linux","tier2"/, "\"Linux\",\"X64\",\"tier2\""); gsub(/"X64","clean-room"/, "\"clean-room\""); in_j=0 } { print }' "$base" >"$t/m2.yml"
  assert_mutant_killed "M2 (swap X64 off clean-room leg onto PR leg)" "$base" "$t/m2.yml"

  # M3: adding X64 or ARM64 onto PR leg of ci-paths MUST fail
  awk '/^  ci-paths:/ { in_j=1 } in_j && /^    runs-on:/ { gsub(/"Linux","tier2"/, "\"Linux\",\"ARM64\",\"tier2\""); in_j=0 } { print }' "$base" >"$t/m3.yml"
  assert_mutant_killed "M3 (extra ARM64 label on PR tier2 leg)" "$base" "$t/m3.yml"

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

  # M8: flipping == 'pull_request' to != 'pull_request' MUST fail
  awk '/^  ci-paths:/ { in_j=1 } in_j && /^    runs-on:/ { sub(/== '\''pull_request'\''/, "!= '\''pull_request'\''"); in_j=0 } { print }' "$base" >"$t/m8.yml"
  assert_mutant_killed "M8 (inverted != pull_request operator)" "$base" "$t/m8.yml"

  # M9: adding a non-allow-listed uses: action MUST fail
  awk '/^  book-contract-enforcement:/ { in_j=1 } in_j && /steps:/ { print; print "      - uses: some/third-party-action@v1"; in_j=0; next } { print }' "$base" >"$t/m9.yml"
  assert_mutant_killed "M9 (non-allow-listed uses: action)" "$base" "$t/m9.yml"

  echo "ok: check_ci_arch_neutral_pr_jobs --self-test (real clean + 9/9 non-vacuous mutants killed)"
  exit 0
fi

target="${1:-}"
if [ -z "$target" ]; then
  target="$REPO_ROOT/.github/workflows/ci.yml"
elif [[ "$target" != /* ]]; then
  target="$ORIG_PWD/$target"
fi
check_file "$target"
echo "ok: all 4 arch-neutral PR tier2 jobs match exact runs-on split, actions/checkout@v7 allow-list, and static tool denylist (no-pull-request-target keeps X64)"
