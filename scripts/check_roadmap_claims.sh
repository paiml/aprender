#!/usr/bin/env bash
# check_roadmap_claims.sh — enforce contracts/roadmap-claims-v1.yaml (STRANGER-READY-001, #10163/#10165).
#
# Checks:
#   1. ROADMAP.md carries no hardcoded crate/subcommand/test/contract counts.
#   2. ROADMAP.md carries no withdrawn competitor beat claims (e.g. 1.2-1.37x, 1.371x).
#   3. README.md does not cite closed #7477 as an active quickstart caveat.
#
# Usage:
#   bash scripts/check_roadmap_claims.sh [--root DIR]
#   bash scripts/check_roadmap_claims.sh --self-test
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF_TEST=0

while [ $# -gt 0 ]; do
  case "$1" in
    --root)
      [ $# -ge 2 ] || { printf 'check_roadmap_claims: --root requires a path\n' >&2; exit 2; }
      ROOT="$2"
      shift 2
      ;;
    --self-test)
      SELF_TEST=1
      shift
      ;;
    -h|--help)
      sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      printf 'check_roadmap_claims: unknown argument: %s\n' "$1" >&2
      exit 2
      ;;
  esac
done

check_tree() {
  local dir="$1"
  local roadmap="$dir/ROADMAP.md"
  local readme="$dir/README.md"
  local fails=0

  if [ ! -s "$roadmap" ]; then
    printf 'FAIL  missing or empty %s\n' "$roadmap" >&2
    return 1
  fi
  if [ ! -s "$readme" ]; then
    printf 'FAIL  missing or empty %s\n' "$readme" >&2
    return 1
  fi

  local count_hits
  count_hits=$(grep -nE '(\*\*)?[0-9][0-9,]*\+?(\*\*)?[[:space:]-]+([a-zA-Z-]+[[:space:]]+)?(crate|crates|subcommand|subcommands|CLI commands?|tests?|provable contracts?|chapters?)\b' "$roadmap" || true)
  if [ -n "$count_hits" ]; then
    printf 'FAIL  ROADMAP.md carries hardcoded count(s) (violates FALSIFY-RC-001):\n%s\n' "$count_hits" >&2
    fails=$((fails + 1))
  fi

  local withdrawn_hits
  withdrawn_hits=$(grep -nE '1\.2[–-]1\.37×|1\.2[–-]1\.37x|1\.371×|1\.371x|431 vs 277' "$roadmap" || true)
  if [ -n "$withdrawn_hits" ]; then
    printf 'FAIL  ROADMAP.md cites withdrawn beat claim(s) (violates FALSIFY-RC-002):\n%s\n' "$withdrawn_hits" >&2
    fails=$((fails + 1))
  fi

  local caveat_hits f
  for f in "$readme" "$dir/docs/readme/prose/05-quickstart.md" "$dir/docs/readme/crate.md"; do
    [ -f "$f" ] || continue
    caveat_hits=$(grep -nE '#7477|issues/7477' "$f" || true)
    if [ -n "$caveat_hits" ]; then
      printf 'FAIL  %s cites closed #7477 as an active caveat (violates FALSIFY-RC-003):\n%s\n' "$f" "$caveat_hits" >&2
      fails=$((fails + 1))
    fi
  done

  if [ "$fails" -ne 0 ]; then
    return 1
  fi
  printf 'PASS  roadmap-claims-v1 (%s)\n' "$dir"
  return 0
}

if [ "$SELF_TEST" -eq 1 ]; then
  st=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/apr-roadmap-claims-st.XXXXXX")
  cleanup_st() {
    if [ -n "${st:-}" ] && [ "$st" != "/" ]; then
      rm -rf -- "${st:?}"
    fi
  }
  trap cleanup_st EXIT

  # Good fixture must pass
  mkdir -p "$st/good"
  printf '# Roadmap\nSee docs/BEATS.md for measured parity.\n' > "$st/good/ROADMAP.md"
  printf '# README\nRun scripts/stranger-proof.sh.\n' > "$st/good/README.md"
  check_tree "$st/good" >/dev/null || { printf 'FAIL  self-test: good fixture failed\n' >&2; exit 1; }

  # Mutant 1: hardcoded count in ROADMAP.md must fail
  mkdir -p "$st/bad-count"
  printf '# Roadmap\nNow an 86-crate monorepo.\n' > "$st/bad-count/ROADMAP.md"
  cp "$st/good/README.md" "$st/bad-count/README.md"
  if check_tree "$st/bad-count" >/dev/null 2>&1; then
    printf 'FAIL  self-test: planted count survived\n' >&2
    exit 1
  fi

  # Mutant 2: withdrawn beat in ROADMAP.md must fail
  mkdir -p "$st/bad-beat"
  printf '# Roadmap\nDecode 1.2–1.37× on RTX 4090.\n' > "$st/bad-beat/ROADMAP.md"
  cp "$st/good/README.md" "$st/bad-beat/README.md"
  if check_tree "$st/bad-beat" >/dev/null 2>&1; then
    printf 'FAIL  self-test: planted withdrawn beat survived\n' >&2
    exit 1
  fi

  # Mutant 3: closed #7477 caveat in README.md must fail
  mkdir -p "$st/bad-7477"
  cp "$st/good/ROADMAP.md" "$st/bad-7477/ROADMAP.md"
  printf '# README\nNot all work yet (#7477).\n' > "$st/bad-7477/README.md"
  if check_tree "$st/bad-7477" >/dev/null 2>&1; then
    printf 'FAIL  self-test: planted #7477 caveat survived\n' >&2
    exit 1
  fi

  # Mutant 4: empty ROADMAP.md must fail (anti-vacuity)
  mkdir -p "$st/empty"
  : > "$st/empty/ROADMAP.md"
  cp "$st/good/README.md" "$st/empty/README.md"
  if check_tree "$st/empty" >/dev/null 2>&1; then
    printf 'FAIL  self-test: empty ROADMAP.md survived\n' >&2
    exit 1
  fi

  # Mutant 5: empty README.md must fail (anti-vacuity)
  mkdir -p "$st/empty-readme"
  cp "$st/good/ROADMAP.md" "$st/empty-readme/ROADMAP.md"
  : > "$st/empty-readme/README.md"
  if check_tree "$st/empty-readme" >/dev/null 2>&1; then
    printf 'FAIL  self-test: empty README.md survived\n' >&2
    exit 1
  fi

  printf 'PASS  check_roadmap_claims.sh --self-test (6/6 cases)\n'
  exit 0
fi

check_tree "$ROOT"
