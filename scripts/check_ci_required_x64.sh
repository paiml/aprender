#!/usr/bin/env bash
# The three arch-neutral required jobs must carry X64 in runs-on: gx10 aarch64 runners die at job
# start (0 steps) and a dead required job marks the whole merge-queue group UNMERGEABLE (#6200).
# Usage: check_ci_required_x64.sh [ci.yml]   |   check_ci_required_x64.sh --self-test
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS="mg-reuse-self-test ci-gate gate"

# Print each job in $JOBS whose runs-on lacks an x86 arm, or that is missing.
# runs-on must be one line with no "#" and no backslash (a refused shape fails the job, fail closed). The value
# is split on "||" into arms; each arm's condition (text before the last "&&") is dropped. Every arm must be
# a whole x86 list (see arm_ok). One arm without X64, or with an ARM label, fails the job.
# Only literal X64 counts (#7933, Neon ruling 20261205T162923Z, Option A). A spot seat's burst-x64 label is not
# trusted as x86: each burst arm in ci.yml also requires X64. Labels are an AND, so the arm can only match a seat
# that carries X64. paiml/infra minting puts X64 on every seat: machines/burst/tier2/genseat-seats.sh:19,
# machines/burst/tier2/spot-jit.sh:13 (BASE_LABELS), machines/burst/tier2/mint-seats.sh:45-48 (x64_label).
#
# awk only reads the job's runs-on line and refuses shapes it cannot judge (a "#" or a backslash on the
# line, an empty value, a continuation line). Each arm is then matched whole in bash against a fixed grammar:
# fromJSON('[LIST]') or [LIST], optionally followed by "}}". LIST is comma-separated bare or double-quoted
# tokens of [A-Za-z0-9_.-] only, so quotes, spaces, brackets inside a token, dotted or indexed expressions,
# and group: maps all fail the match. The arm must hold the token X64 exactly, and no token
# containing ARM (any case): a label list is an AND, so a mixed arm can never run on an x86 runner.
SQ="'"
DQ='"'
TOK="([A-Za-z0-9_.-]+|${DQ}[A-Za-z0-9_.-]+${DQ})"
LIST="${TOK}([[:space:]]*,[[:space:]]*${TOK})*"
FJ_RE="^[[:space:]]*fromJSON[(]${SQ}[[][[:space:]]*(${LIST})[[:space:]]*[]]${SQ}[)][[:space:]]*\$"
BR_RE="^[[:space:]]*[[][[:space:]]*(${LIST})[[:space:]]*[]][[:space:]]*\$"
# a dropped condition must be string equality on github.* or vars.* (the only shape ci.yml uses)
CMP="[(]?[[:space:]]*(github|vars)[.][A-Za-z_.]+[[:space:]]*==[[:space:]]*${SQ}[A-Za-z0-9_.-]*${SQ}[[:space:]]*[)]?"
COND_RE="^[[:space:]]*${CMP}([[:space:]]*&&[[:space:]]*${CMP})*[[:space:]]*\$"

# Succeed if arm $1 (one "||" branch of the expression body) is a whole x86 list per the grammar above.
# A branch that still holds "&&" after the condition is dropped is checked as its last part only.
arm_ok() {
  local a=$1 list t has=0
  if [[ $a == *'&&'* ]]; then
    [[ ${a%&&*} =~ $COND_RE ]] || return 1
  fi
  a=${a##*&&}
  if [[ $a =~ $FJ_RE ]]; then list=${BASH_REMATCH[1]}
  elif [[ $a =~ $BR_RE ]]; then list=${BASH_REMATCH[1]}
  else return 1
  fi
  local toks
  IFS=',' read -ra toks <<< "$list"
  for t in "${toks[@]}"; do
    t=${t//[[:space:]]/}
    t=${t//${DQ}/}
    case $t in
      X64) has=1 ;;
      *[Aa][Rr][Mm]*|*[Aa][Rr][Cc][Hh]*) return 1 ;;
    esac
  done
  [ "$has" = 1 ]
}

# Succeed if every "||" arm of the runs-on value $1 is an x86 arm.
value_ok() {
  local v=$1 arm last
  [ -n "$v" ] || return 1
  if [[ $v =~ ^[[:space:]]*[$][{][{](.*)[}][}][[:space:]]*$ ]]; then
    v=${BASH_REMATCH[1]}
  else
    # bare form: one flow list, no expression and no "||"
    [[ $v =~ ^[[:space:]]*[[] && $v != *'||'* ]] || return 1
  fi
  # the last "||" branch must be unconditional, or the expression can evaluate to false
  last=${v##*'||'}
  [[ $last != *'&&'* ]] || return 1
  while IFS= read -r arm; do
    arm_ok "$arm" || return 1
  done <<< "${v//\|\|/$'\n'}"
}

# Succeed (refuse the whole file) when the jobs section cannot be read exactly: a CR byte anywhere, not exactly one
# top-level "jobs:", or a key in jobs that is not a plain name (quoted, spaced, anchored, flow, or odd indent).
file_refused() {
  local f=$1
  grep -q $'\r' "$f" && return 0
  grep -q $'\t' "$f" && return 0
  [ "$(grep -c '^jobs:' "$f")" = 1 ] || return 0
  awk '
    # allowlist: every column-0 line is blank, a comment, or a plain unquoted "key:"; each key appears once
    # indented content before the first column-0 line means the root is indented: refuse
    !started && /^[ ]+[^ #]/ { bad=1 }
    /^[^ #]/ {
      started=1
      if ($0 !~ /^[A-Za-z_][A-Za-z0-9_-]*:([[:space:]]|$)/) { bad=1 }
      else { k=$0; sub(/:.*/, "", k); if (k in seen) bad=1; seen[k]=1 }
      # jobs: takes no inline value; only an optional comment
      if ($0 ~ /^jobs:/ && $0 !~ /^jobs:([[:space:]]+#.*)?[[:space:]]*$/) bad=1
      injobs = ($0 ~ /^jobs:/)
      next
    }
    injobs && /^ [^ #]/ || injobs && /^   [^ #]/ { bad=1 }
    injobs && /^  [^ #]/ && !/^  [A-Za-z0-9_-]+:([[:space:]]+#.*)?[[:space:]]*$/ { bad=1 }
    # the first content line after a job header must be a column-4 key
    injobs && /^  [^ #]/ { want=1; next }
    injobs && want && /^[[:space:]]*$/ { next }
    injobs && want && /^[[:space:]]*#/ { next }
    injobs && want { if ($0 !~ /^    [A-Za-z_][A-Za-z0-9_-]*:/) bad=1; want=0 }
    injobs && /^    [^ #]/ && !/^    [A-Za-z_][A-Za-z0-9_-]*:/ { bad=1 }
    END { exit !bad }' "$f"
}

bad_jobs() {
  local f=$1 j line name kind val
  if file_refused "$f"; then
    for j in $JOBS; do
      echo "$j"
    done
    return 0
  fi
  for j in $JOBS; do
    line=$(awk -v j="$j" '
      /^jobs:/ { injobs=1; next }
      /^[^ #]/ { injobs=0 }
      # a job header may carry a trailing YAML comment ("  gate: # note"); it starts or ends a job. Only inside jobs.
      injobs && $0 ~ "^  "j":([[:space:]]+#.*)?[[:space:]]*$" { if (found) bad=1; in_j=1; found=1; cont=0; next }
      # any other key at column 0 or 2 ends the job
      in_j && /^[^ #]|^  [^ #]/ { in_j=0 }
      in_j && cont {
        if ($0 ~ /^[[:space:]]*$/ || $0 ~ /^[[:space:]]*#/) next
        # the next content line must be a sibling job key (4 spaces, then a name and ":")
        if ($0 !~ /^    [A-Za-z_][A-Za-z0-9_-]*:([[:space:]]|$)/) bad=1
        cont=0
      }
      in_j && /^    runs-on:/ {
        if (seen) bad=1
        seen=1; cont=1
        v=$0; sub(/^    runs-on:/,"",v)
        if (v ~ /#/ || v ~ /\\/ || v ~ /^[[:space:]]*$/) bad=1
        val=v
      }
      END {
        if (!found || !seen) print j "\tMISSING"
        else if (bad) print j "\tREFUSE"
        else print j "\tVALUE\t" val
      }' "$f")
    IFS=$'\t' read -r name kind val <<< "$line"
    if [ "$kind" != VALUE ] || ! value_ok "$val"; then echo "$j"; fi
  done
}

# Print file $1 with the k-th literal X64 on job $2's runs-on line renamed to Y64 (self-test mutant).
# refuses_job FILE JOB: 0 when bad_jobs reports JOB as a whole line. A here-string/case match, never a pipe
# into grep -q (check_no_pipe_into_grep_q.sh: a pipe into grep -q can false-RED under pipefail).
refuses_job() {
  local out
  out=$(bad_jobs "$1")
  case $'\n'"$out"$'\n' in
    *$'\n'"$2"$'\n'*) return 0 ;;
  esac
  return 1
}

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
  # burst arms (spot seats, label burst-x64 with a literal X64 in front): dropping the X64 of the k-th burst arm must be caught
  bx=0
  for j in $JOBS; do
    for k in 1 2; do
      mutate_tok "$base" "$j" "$k" '"X64","burst-x64"' '"burst-x64"' > "$t/m.yml"
      cmp -s "$base" "$t/m.yml" && continue
      bx=$((bx + 1))
      [ "$(bad_jobs "$t/m.yml")" = "$j" ] || { echo "FAIL: burst arm $k of $j without X64 not caught"; exit 1; }
    done
  done
  # anti-vacuity: ci.yml has a burst arm on ci-gate and gate, so at least two mutants must have run
  [ "$bx" -ge 2 ] || { echo "FAIL: burst-x64 self-test ran only $bx mutations (vacuous)"; exit 1; }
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
    # a non-plain line in jobs refuses the whole file, so every job is reported; $j must be among them
    refuses_job "$t/m.yml" "$j" || { echo "FAIL: indentless runs-on sequence in $j accepted"; exit 1; }
  done
  # empty runs-on value must be refused
  set_runs_on "$base" gate "" > "$t/m.yml"
  [ "$(bad_jobs "$t/m.yml")" = "gate" ] || { echo "FAIL: empty runs-on accepted"; exit 1; }
  # a sibling job header with a trailing YAML comment ends the job: its X64 runs-on must not overwrite gate's ARM value
  awk -v j=gate '$0 ~ "^  "j":[[:space:]]*$" {m=1} m && /^    runs-on:/ {m=0; print "    runs-on: [self-hosted, Linux, ARM64]"; print "    timeout-minutes: 5"; print "  other-job: # note"; print "    runs-on: [self-hosted, Linux, X64]"; next} {print}' "$base" > "$t/m.yml"
  [ "$(bad_jobs "$t/m.yml")" = "gate" ] || { echo "FAIL: trailing-comment job header did not end gate's job"; exit 1; }
  # fail-closed cases found in review: conditional-only arm, aarch64 label, unbalanced quote, bare fromJSON,
  # duplicate runs-on (ARM first, X64 second: last-wins must not hide the ARM), duplicate job header
  while IFS= read -r v; do
    set_runs_on "$base" gate "$v" > "$t/m.yml"
    [ "$(bad_jobs "$t/m.yml")" = "gate" ] || { echo "FAIL: refused runs-on accepted: $v"; exit 1; }
  done <<'EOF'
${{ github.event_name == 'pull_request' && fromJSON('["self-hosted","X64"]') }}
${{ vars.ARM && [X64] || [X64] }}
${{ vars.ARM && fromJSON('["self-hosted","X64"]') || fromJSON('["self-hosted","X64"]') }}
[self-hosted, Linux, X64, aarch64]
[self-hosted, Linux, burst-x64]
[self-hosted, burst-x64, burst-public]
[self-hosted, "X64]
fromJSON('["self-hosted","X64"]')
EOF
  awk -v j=gate '$0 ~ "^  "j":[[:space:]]*$" {m=1} m && /^    runs-on:/ {m=0; print "    runs-on: [self-hosted, Linux, ARM64]"; print "    runs-on: [self-hosted, Linux, X64]"; next} {print}' "$base" > "$t/m.yml"
  [ "$(bad_jobs "$t/m.yml")" = "gate" ] || { echo "FAIL: duplicate runs-on accepted"; exit 1; }
  { sed "" "$base"; printf '  gate:\n    runs-on: [self-hosted, Linux, X64]\n'; } > "$t/m.yml"
  [ "$(bad_jobs "$t/m.yml")" = "gate" ] || { echo "FAIL: duplicate gate job header accepted"; exit 1; }
  # agy/neon lane 1 on 84be4b1: a fake header in a block scalar plus a quoted real key must not pass
  { printf 'name: |\n  CI\n  gate:\n    runs-on: [self-hosted, Linux, X64]\n'; sed 's/^  gate:/  "gate":/' "$base"; } > "$t/m.yml"
  refuses_job "$t/m.yml" gate || { echo "FAIL: quoted gate key with fake header in block scalar accepted"; exit 1; }
  # a CRLF file is refused: a CR on a blank line must not end a job early
  sed 's/$/\r/' "$base" > "$t/m.yml"
  refuses_job "$t/m.yml" gate || { echo "FAIL: CRLF file accepted"; exit 1; }
  # a second runs-on spelled as a quoted key is refused (YAML reads it as the same key)
  awk -v j=gate '$0 ~ "^  "j":[[:space:]]*$" {m=1} m && /^    runs-on:/ {m=0; print; print "    \"runs-on\": [self-hosted, Linux, ARM64]"; next} {print}' "$base" > "$t/m.yml"
  refuses_job "$t/m.yml" gate || { echo "FAIL: quoted runs-on key accepted"; exit 1; }
  # c73b796 coordinator repros: a second top-level jobs key in a non-plain form must refuse the file
  { sed "" "$base"; printf '"jobs":\n  x:\n    runs-on: [self-hosted, Linux, ARM64]\n'; } > "$t/m.yml"
  refuses_job "$t/m.yml" gate || { echo "FAIL: quoted second jobs key accepted"; exit 1; }
  { sed "" "$base"; printf 'jobs :\n  x:\n    runs-on: [self-hosted, Linux, ARM64]\n'; } > "$t/m.yml"
  refuses_job "$t/m.yml" gate || { echo "FAIL: spaced second jobs key accepted"; exit 1; }
  { sed "" "$base"; printf '? jobs\n: x:\n    runs-on: [self-hosted, Linux, ARM64]\n'; } > "$t/m.yml"
  refuses_job "$t/m.yml" gate || { echo "FAIL: explicit-key second jobs accepted"; exit 1; }
  # allowlist: tabs, document markers and a repeated plain top-level key are refused
  { sed "" "$base"; printf '# \ttab\n'; } > "$t/m.yml"
  refuses_job "$t/m.yml" gate || { echo "FAIL: tab accepted"; exit 1; }
  { printf -- '---\n'; sed "" "$base"; } > "$t/m.yml"
  refuses_job "$t/m.yml" gate || { echo "FAIL: document marker accepted"; exit 1; }
  { sed "" "$base"; printf 'name: again\n'; } > "$t/m.yml"
  refuses_job "$t/m.yml" gate || { echo "FAIL: repeated top-level key accepted"; exit 1; }
  # f893f33 neon ruling: odd indents under jobs are refused (1 and 3 spaces), and the first content line
  # after a job header must sit at column 4 (a 6-space body is not read as a runs-on)
  awk '{print} /^  gate:/ {print "   name: x"}' "$base" > "$t/m.yml"
  refuses_job "$t/m.yml" gate || { echo "FAIL: 3-space line under jobs accepted"; exit 1; }
  awk '{print} /^  gate:/ {print " name: x"}' "$base" > "$t/m.yml"
  refuses_job "$t/m.yml" gate || { echo "FAIL: 1-space line under jobs accepted"; exit 1; }
  awk '{print} /^  gate:/ {print "      name: x"}' "$base" > "$t/m.yml"
  refuses_job "$t/m.yml" gate || { echo "FAIL: 6-space first content line accepted"; exit 1; }
  # 4218854 neon ruling: indented content before the first col-0 line is refused, and jobs: takes no inline value
  { printf '  name: "foo\n'; sed "" "$base"; } > "$t/m.yml"
  refuses_job "$t/m.yml" gate || { echo "FAIL: indented content before first col-0 line accepted"; exit 1; }
  { printf '    name: "foo\n'; sed "" "$base"; } > "$t/m.yml"
  refuses_job "$t/m.yml" gate || { echo "FAIL: 4-space content before first col-0 line accepted"; exit 1; }
  sed 's/^jobs:/jobs: x/' "$base" > "$t/m.yml"
  refuses_job "$t/m.yml" gate || { echo "FAIL: inline value after jobs: accepted"; exit 1; }
  # positive control: a valid x64 arm with a plain label stays clean
  set_runs_on "$base" gate "\${{ fromJSON('[\"self-hosted\",\"X64\",\"pr-x64\"]') }}" > "$t/m.yml"
  [ -z "$(bad_jobs "$t/m.yml")" ] || { echo "FAIL: valid x64 arm reported bad"; exit 1; }
  grep -v '^  gate:' "$base" > "$t/m.yml"   # mutation: job renamed/removed
  # ci-gate may also be flagged (it absorbs gate's orphaned body, two runs-on lines); gate must be named
  refuses_job "$t/m.yml" gate || { echo "FAIL: missing gate job not caught"; exit 1; }
  echo "ok: self-test ($arms per-arm mutations + 3 per-job mutations + 1 missing job)"; exit 0
fi

out=$(bad_jobs "${1:-.github/workflows/ci.yml}")
[ -z "$out" ] || { echo "FAIL: runs-on lacks X64 (or job missing): $out" >&2; exit 1; }
echo "ok: mg-reuse-self-test, ci-gate and gate all pin X64"
