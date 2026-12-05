#!/usr/bin/env bash
# The three arch-neutral required jobs must carry X64 in runs-on: gx10 aarch64 runners die at job
# start (0 steps) and a dead required job marks the whole merge-queue group UNMERGEABLE (#6200).
# Usage: check_ci_required_x64.sh [ci.yml]   |   check_ci_required_x64.sh --self-test
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS="mg-reuse-self-test ci-gate gate"

# Print each job in $JOBS with a runs-on arm that lacks an x86 label, or that is missing.
# runs-on is split on "||" into arms; each arm's condition (text before the last "&&") is dropped, and the
# arm itself must carry the X64 label token. burst-x64 counts as x86 (decided for #7933; gate-content change,
# needs non-author sign-off). One arm without it fails the job, even when another arm has X64.
bad_jobs() {
  local f=$1 j
  for j in $JOBS; do
    awk -v j="$j" '
      $0 ~ "^  "j":[[:space:]]*$" { in_j=1; found=1; next }
      in_j && /^  [A-Za-z0-9_-]+:[[:space:]]*$/ { in_j=0 }
      in_j && /^    runs-on:/ {
        seen=1; l=$0; sub(/#.*/,"",l)
        n=split(l, arms, /\|\|/)
        for (i=1; i<=n; i++) {
          a=arms[i]; sub(/^.*&&/,"",a)
          if (a !~ /(^|[^A-Za-z0-9_-])(X64|burst-x64)([^A-Za-z0-9_-]|$)/) bad=1
        }
      }
      END { if (!found || !seen || bad) print j }' "$f"
  done
}

# Print file $1 with the k-th literal X64 on job $2's runs-on line renamed to Y64 (self-test mutant).
mutate_arm() {
  awk -v j="$2" -v k="$3" '
    $0 ~ "^  "j":[[:space:]]*$" { m=1 }
    m && /^    runs-on:/ {
      m=0; rest=$0; res=""; c=0
      while ((p = index(rest, "X64")) > 0) {
        c++
        if (c == k) { res = res substr(rest, 1, p - 1) "Y64"; rest = substr(rest, p + 3); break }
        res = res substr(rest, 1, p + 2); rest = substr(rest, p + 3)
      }
      $0 = res rest
    }
    { print }' "$1"
}

if [ "${1:-}" = "--self-test" ]; then
  t=$(mktemp -d); trap 'rm -rf "${t:?}"' EXIT
  base=.github/workflows/ci.yml
  [ -z "$(bad_jobs "$base")" ] || { echo "FAIL: real ci.yml is not clean"; exit 1; }
  for j in $JOBS; do
    # mutation: drop X64 from this job's runs-on only
    awk -v j="$j" '$0 ~ "^  "j":[[:space:]]*$" {m=1} m && /^    runs-on:/ { gsub(/"?X64"?, ?/,""); m=0 } {print}' "$base" > "$t/m.yml"
    [ "$(bad_jobs "$t/m.yml")" = "$j" ] || { echo "FAIL: dropping X64 from $j not caught"; exit 1; }
  done
  # per-arm mutation: drop the k-th X64 on a job's runs-on line (one arm of the fromJSON expression, the others intact)
  arms=0
  for j in $JOBS; do
    for k in 1 2 3 4; do
      mutate_arm "$base" "$j" "$k" > "$t/m.yml"
      cmp -s "$base" "$t/m.yml" && continue   # no k-th X64 in this job: nothing to drop
      arms=$((arms + 1))
      [ "$(bad_jobs "$t/m.yml")" = "$j" ] || { echo "FAIL: dropping X64 from arm $k of $j not caught"; exit 1; }
    done
  done
  [ "$arms" -ge 5 ] || { echo "FAIL: per-arm mutations found only $arms arms"; exit 1; }
  grep -v '^  gate:' "$base" > "$t/m.yml"   # mutation: job renamed/removed
  [ "$(bad_jobs "$t/m.yml")" = "gate" ] || { echo "FAIL: missing gate job not caught"; exit 1; }
  echo "ok: self-test ($arms per-arm mutations + 3 per-job mutations + 1 missing job)"; exit 0
fi

out=$(bad_jobs "${1:-.github/workflows/ci.yml}")
[ -z "$out" ] || { echo "FAIL: runs-on lacks X64 (or job missing): $out" >&2; exit 1; }
echo "ok: mg-reuse-self-test, ci-gate and gate all pin X64"
