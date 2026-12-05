#!/usr/bin/env bash
# The three arch-neutral required jobs must carry X64 in runs-on: gx10 aarch64 runners die at job
# start (0 steps) and a dead required job marks the whole merge-queue group UNMERGEABLE (#6200).
# Usage: check_ci_required_x64.sh [ci.yml]   |   check_ci_required_x64.sh --self-test
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS="mg-reuse-self-test ci-gate gate"

# Print each job in $JOBS whose runs-on lacks an x86 arm, or that is missing.
# runs-on is one line: a continuation line is refused. A "#" outside quotes that starts or follows whitespace
# is a YAML comment; quoted "#" is kept. The value is split on "||" into arms; each arm's condition (text
# before the last "&&") is dropped. The arm must name X64 or burst-x64 as a whole list element: a quoted or
# bracketed element, or a bare one between commas/brackets. Dotted, slashed or spaced forms are refused.
# One arm without it fails the job, even when another arm has X64.
# burst-x64 counts as x86 (#7933, gate-content change, needs non-author sign-off). Evidence in the repo: the
# spot-seat label snapshot (crates/aprender-contracts/tests/falsification_pr_spot_labels.rs, SPOT_SEAT_LABELS,
# 2026-11-19) lists x64 on a burst seat. It is a label snapshot, not a runner-config read.
bad_jobs() {
  local f=$1 j
  for j in $JOBS; do
    awk -v j="$j" '
      BEGIN {
        SQ = sprintf("%c", 39)
        el = "(^|[][,][[:space:]]*|[\"" SQ "])(X64|burst-x64)([]\"" SQ ",]|[[:space:]]*$)"
      }
      function strip(s,   i, c, q, out) {
        q = ""; out = ""
        for (i = 1; i <= length(s); i++) {
          c = substr(s, i, 1)
          if (q == "") {
            if (c == "\"" || c == SQ) q = c
            else if (c == "#" && (i == 1 || substr(s, i - 1, 1) ~ /[[:space:]]/)) break
          } else if (c == q) q = ""
          out = out c
        }
        return out
      }
      $0 ~ "^  "j":[[:space:]]*$" { in_j=1; found=1; cont=0; next }
      in_j && /^  [A-Za-z0-9_-]+:[[:space:]]*$/ { in_j=0 }
      in_j && cont {
        if ($0 ~ /^[[:space:]]*$/ || $0 ~ /^[[:space:]]*#/) next
        if ($0 ~ /^     /) bad=1
        cont=0
      }
      in_j && /^    runs-on:/ {
        seen=1; cont=1
        v=strip($0); sub(/^    runs-on:/,"",v)
        n=split(v, arms, /\|\|/)
        for (i=1; i<=n; i++) {
          a=arms[i]; sub(/^.*&&/,"",a)
          if (a !~ el) bad=1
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

# Print file $1 with the k-th occurrence of literal $4 on job $2's runs-on line replaced by $5 (self-test mutant).
mutate_tok() {
  awk -v j="$2" -v k="$3" -v f="$4" -v t="$5" '
    $0 ~ "^  "j":[[:space:]]*$" { m=1 }
    m && /^    runs-on:/ {
      m=0; rest=$0; res=""; c=0
      while ((p = index(rest, f)) > 0) {
        c++
        if (c == k) { res = res substr(rest, 1, p - 1) t; rest = substr(rest, p + length(f)); break }
        res = res substr(rest, 1, p + length(f) - 1); rest = substr(rest, p + length(f))
      }
      $0 = res rest
    }
    { print }' "$1"
}

# Print file $1 with job $2's whole runs-on value replaced by $3 (self-test mutant; one line).
# The value goes through ENVIRON, not -v, so backslashes reach the checker unchanged.
set_runs_on() {
  V="$3" awk -v j="$2" '
    $0 ~ "^  "j":[[:space:]]*$" { m=1 }
    m && /^    runs-on:/ { print "    runs-on: " ENVIRON["V"]; m=0; next }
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
  # burst-x64 arms (the spot label on ci-gate and gate): dropping its k-th occurrence must be caught too
  for j in $JOBS; do
    for k in 1 2; do
      mutate_tok "$base" "$j" "$k" burst-x64 burst-y64 > "$t/m.yml"
      cmp -s "$base" "$t/m.yml" && continue
      [ "$(bad_jobs "$t/m.yml")" = "$j" ] || { echo "FAIL: burst-x64 arm $k of $j not caught"; exit 1; }
    done
  done
  # runs-on forms that must be refused: each replaces gate's runs-on value, and gate must be named
  while IFS= read -r v; do
    set_runs_on "$base" gate "$v" > "$t/m.yml"
    [ "$(bad_jobs "$t/m.yml")" = "gate" ] || { echo "FAIL: refused runs-on accepted: $v"; exit 1; }
  done <<'EOF'
${{ inputs.burst-x64 }}
${{ needs.setup.outputs.X64 }}
${{ (vars.CUSTOM == 'true' && vars.X64) || '["self-hosted","Linux","X64"]' }}
[self-hosted, not.X64]
[self-hosted, arm/X64]
[self-hosted, "not X64"]
[self-hosted, ARM64, "X64 "]
[self-hosted, ARM64, " X64"]
{ group: burst-x64, labels: [self-hosted, ARM64] }
${{ fromJSON('["self-hosted","X64","tag#1"]') || fromJSON('["self-hosted","ARM64"]') }}
${{ inputs['burst-x64'] }}
${{ vars['X64'] }}
[self-hosted, "X64, ARM64"]
{ group: "burst-x64", labels: [self-hosted, ARM64] }
{ group: 'X64', labels: [self-hosted, ARM64] }
[self-hosted, X64, ARM64]
${{ fromJSON('["self-hosted","X64","ARM64"]') }}
${{ fromJSON('["self-hosted","X64"]') || fromJSON('["self-hosted","Linux","ARM64"]') }}
"${{ format('{0}', 'burst-x64', '\" # ') || 'ARM64' }}"

EOF
  # multi-line runs-on: a continuation line after the runs-on line must be refused, in every required job
  cont="      || fromJSON('[\"self-hosted\",\"ARM64\"]') }}"
  for j in $JOBS; do
    awk -v j="$j" -v c="$cont" '$0 ~ "^  "j":[[:space:]]*$" {m=1} m && /^    runs-on:/ {m=0; print; print c; next} {print}' "$base" > "$t/m.yml"
    [ "$(bad_jobs "$t/m.yml")" = "$j" ] || { echo "FAIL: multi-line runs-on in $j accepted"; exit 1; }
  done
  # indentless YAML sequence after runs-on (4-space "- item" lines are a continuation) must be refused
  for j in $JOBS; do
    awk -v j="$j" '$0 ~ "^  "j":[[:space:]]*$" {m=1} m && /^    runs-on:/ {m=0; print; print "    - self-hosted"; next} {print}' "$base" > "$t/m.yml"
    [ "$(bad_jobs "$t/m.yml")" = "$j" ] || { echo "FAIL: indentless runs-on sequence in $j accepted"; exit 1; }
  done
  # empty runs-on value must be refused
  set_runs_on "$base" gate "" > "$t/m.yml"
  [ "$(bad_jobs "$t/m.yml")" = "gate" ] || { echo "FAIL: empty runs-on accepted"; exit 1; }
  # positive control: a valid x64 arm with a plain label stays clean
  set_runs_on "$base" gate "\${{ fromJSON('[\"self-hosted\",\"X64\",\"pr-x64\"]') }}" > "$t/m.yml"
  [ -z "$(bad_jobs "$t/m.yml")" ] || { echo "FAIL: valid x64 arm reported bad"; exit 1; }
  grep -v '^  gate:' "$base" > "$t/m.yml"   # mutation: job renamed/removed
  [ "$(bad_jobs "$t/m.yml")" = "gate" ] || { echo "FAIL: missing gate job not caught"; exit 1; }
  echo "ok: self-test ($arms per-arm mutations + 3 per-job mutations + 1 missing job)"; exit 0
fi

out=$(bad_jobs "${1:-.github/workflows/ci.yml}")
[ -z "$out" ] || { echo "FAIL: runs-on lacks X64 (or job missing): $out" >&2; exit 1; }
echo "ok: mg-reuse-self-test, ci-gate and gate all pin X64"
