#!/usr/bin/env bash
# check_review_tier.sh -- proves scripts/review_tier.sh (FLOW-011 MT-13): its own case table passes, and each planted
# mutant of it turns that table RED. A mutant that does not apply, or survives, fails this check.
#   bash scripts/check_review_tier.sh [--self-test]  # full 33-check proof (bare and --self-test run the exact same checks)
set -uo pipefail
case "${1:-}" in
  ""|--self-test) ;;
  -h|--help) echo "usage: check_review_tier.sh [--self-test]"; exit 0 ;;
  *) echo "usage: check_review_tier.sh [--self-test]" >&2; exit 2 ;;
esac
SRC=scripts/review_tier.sh
TBL=tools/review-tiers.yaml
W=$(mktemp -d) || exit 2
trap 'rm -rf "${W:?}"' EXIT
fail=0

bash "$SRC" --self-test > "$W/real.log" 2>&1 || { echo "FAIL the real case table is red:"; tail -5 "$W/real.log"; exit 1; }
echo "ok    the case table passes on the real script"

# Surface scan: every file a CI surface names under the gate directories must be sensitive in the table, so a new
# gate script cannot sit outside it. (Derived from the tree, not a list kept here.)
surface_gaps() { # TABLE -> CI-named gate files that TABLE does not classify sensitive
  local f list classified
  list=$(cat .github/workflows/*.yml ci/sections.yml ci/explicit-test-commands.d/*.cmd Makefile 2>/dev/null \
    | grep -aoE '(scripts|ci|tools|schemas|\.pmat|\.github|\.config|\.cargo)/[A-Za-z0-9_./-]+' | sort -u \
    | while IFS= read -r f; do [[ -f $f ]] && printf '%s\n' "$f"; done)
  [[ -n $list ]] || return 1
  classified=$(printf '%s\n' "$list" | REVIEW_TIER_TABLE="$1" bash "$SRC" --classify -) || return 1
  awk -F'\t' '$1 != "sensitive" { print $2 }' <<< "$classified"
}

check_real_surface() {
  local gaps
  if ! gaps=$(surface_gaps "$TBL"); then
    echo "FAIL  surface scan failed to run"
    fail=1
  elif [[ -n $gaps ]]; then
    echo "FAIL  CI-named files outside the sensitive list:"
    printf '%s\n' "$gaps" | head
    fail=1
  else
    echo "ok    every gate file a CI surface names is sensitive"
  fi
}

# Run all independent code mutants, table control, and table mutants with bounded
# parallelism (each in its own $W/j-<idx> dir), then print every verdict in declaration order.
JOBS="${CHECK_REVIEW_TIER_JOBS:-4}"
# Reject empty, non-digit, and ALL-ZERO values (0, 00, 000...): any of them would leave wait_slot spinning forever.
case "$JOBS" in ''|*[!0-9]*) echo "FAIL  CHECK_REVIEW_TIER_JOBS='$JOBS' is not a positive integer"; exit 2 ;; esac
[ -n "${JOBS//0/}" ] || { echo "FAIL  CHECK_REVIEW_TIER_JOBS='$JOBS' is not a positive integer"; exit 2; }
JOB_N=0

wait_slot() {
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n || true; done
}

mutant() { # NAME SED-EXPR [SED-EXPR]
  local idx name e1 e2
  JOB_N=$((JOB_N + 1))
  idx=$JOB_N
  name=$1; e1=$2; e2=${3:-}
  wait_slot
  (
    d="$W/j-$idx"; mkdir -p "$d"
    cp "$SRC" "$d/m.sh"
    if [[ -n $e2 ]]; then
      sed -i -e "$e1" -e "$e2" "$d/m.sh"
    else
      sed -i -e "$e1" "$d/m.sh"
    fi
    if cmp -s "$SRC" "$d/m.sh"; then
      echo "FAIL  mutant $name did not apply -- it proves nothing"
      printf '1\n' > "$W/rc.$idx"
    elif bash "$d/m.sh" --self-test > "$d/m.log" 2>&1; then
      echo "FAIL  mutant $name survived"
      printf '1\n' > "$W/rc.$idx"
    else
      echo "ok    mutant $name turns the table red"
      printf '0\n' > "$W/rc.$idx"
    fi
  ) > "$W/res.$idx" 2>&1 &
}

tcontrol() {
  local idx
  JOB_N=$((JOB_N + 1))
  idx=$JOB_N
  wait_slot
  (
    d="$W/j-$idx"; mkdir -p "$d"
    cp "$TBL" "$d/control.yaml"
    if REVIEW_TIER_TABLE="$d/control.yaml" bash "$SRC" --self-test > "$d/c.log" 2>&1; then
      echo "ok    control: an unmutated table copy passes"
      printf '0\n' > "$W/rc.$idx"
    else
      echo "FAIL  control: an unmutated table copy is red:"
      tail -3 "$d/c.log"
      printf '1\n' > "$W/rc.$idx"
    fi
  ) > "$W/res.$idx" 2>&1 &
}

tmutant() { # NAME PATTERN-to-delete ROW (the case row that must be the one to fail)
  local idx name pat row
  JOB_N=$((JOB_N + 1))
  idx=$JOB_N
  name=$1; pat=$2; row=$3
  wait_slot
  (
    d="$W/j-$idx"; mkdir -p "$d"
    T="$d/t.yaml"
    grep -Fv -- "$pat" "$TBL" > "$T"
    if cmp -s "$TBL" "$T"; then
      echo "FAIL  table mutant $name did not apply"
      printf '1\n' > "$W/rc.$idx"
    elif REVIEW_TIER_TABLE="$T" bash "$SRC" --self-test > "$d/m.log" 2>&1; then
      echo "FAIL  table mutant $name survived"
      printf '1\n' > "$W/rc.$idx"
    elif ! grep -aq "^FAIL $row:" "$d/m.log"; then
      echo "FAIL  table mutant $name is red but row $row did not fail (red for the wrong reason)"
      printf '1\n' > "$W/rc.$idx"
    else
      echo "ok    table mutant $name turns row $row red"
      printf '0\n' > "$W/rc.$idx"
    fi
  ) > "$W/res.$idx" 2>&1 &
}

mutant highest-wins   's/    (( $(rank "$t") > $(rank "$best") )) \&\& best=$t/    best=$t/'
mutant comment-only   's/  elif comment_only "$1" "$2" "$3"; then echo light/  elif false; then echo light/'
mutant sensitive-path 's/  if matches_any "$3" <<< "$SENS"; then echo sensitive/  if false; then echo sensitive/'
mutant table-from-head 's/git show "$1:$TABLE"/git show "$2:$TABLE"/'
mutant empty-table-ok 's/  \[\[ -n $SENS \&\& -n $LIGHT \]\] ||/  true ||/'
mutant doc-comments-stripped 's#grep -Ev .^\[\[:space:\]\]\*(//(\[^/!\].\*)?)?\$. || true ;;#grep -Ev "^[[:space:]]*(//.*)?$" || true ;;#'
# A non-ASCII path is quoted by git unless told otherwise, and a quoted path cannot be read back. The fail-closed
# check keeps it from passing as comment-only; the original defect needed both parts to be wrong.
Q='s#git -c core.quotePath=false diff --name-only -z --no-renames "$1" "$2" | tr .\\0. .\\n.#git diff --name-only --no-renames "$1" "$2"#'
U='s#  git cat-file -e "$1:$3" 2>/dev/null || git cat-file -e "$2:$3" 2>/dev/null || return 1#  true#'
mutant quoted-paths "$Q"
mutant quoted-paths-and-both-unread-ok "$Q" "$U"
mutant shebang-stripped 's#awk .NR == 1 \&\& /^\#!/ { print; next } !/^\[ \\t\]\*(\#.\*)?$/.#grep -Ev "^[[:space:]]*(\#.*)?$"#'
mutant missing-table-uses-worktree 's#then missing=1; fi#then cp "$TABLE" "$tbl"; fi#'
# Control: an UNMUTATED copy passed the same way must pass, or every table mutant below is red for the wrong reason.
tcontrol
# Table mutants: the same case table must go red when a protective row is dropped from the path table.
tmutant claude-dir-dropped '".claude/*"' gate-read-claude-md
tmutant agents-dir-dropped '".agents/*"' agents-dir
tmutant pmat-gates-dropped '".pmat-*"' pmat-gates-toml
tmutant clippy-dropped '".clippy.toml"' clippy-toml
tmutant roadmap-base-dropped '"docs/roadmaps/roadmap-base.yaml"' roadmap-base
tmutant broad-md-removed-readme '"README.md"' readme-light
tmutant docs-md-dropped '"docs/*.md"' docs-only
tmutant docs-audit-dropped '"docs/audits/*"' docs-audit-receipt
tmutant codeowners-dropped '"*CODEOWNERS"' docs-codeowners
tmutant scripts-dropped '"scripts/*"' guard-tree
tmutant github-dropped '".github/*"' pr-review-key
tmutant nextest-config-dropped '".config/*"' nextest-config
mutant mode-change-ignored 's#  \[\[ $(git ls-tree "$1" -- "$3" | cut -d. . -f1) == .*|| return 1#  true#'
mutant malformed-line-dropped 's#{ print "review_tier: malformed table line: " $0 > "/dev/stderr"; bad = 1; exit 2 }#{ next }#'
mutant read-by-code-ignored 's#if read_by_code "$1" "$2" "$3"; then#if false; then#'
mutant basename-include-ignored 's#-e "\[\\"/\]\$b\\""#-e "NOPE$b"#'
mutant include-per-line-only 's#--all-match -e .include(_str|_bytes)?!. -e "\[\\"/\]\$b\\""#-e "include(_str|_bytes)?!.*[\\"/]$b\\""#'
mutant git-error-light 's#\[\[ \$rc -eq 1 \]\] || return 0#true#g'
mutant no-paths-ok    's/  \[\[ $n -gt 0 \]\] || die/  true || die/'

wait
i=1
while [ "$i" -le "$JOB_N" ]; do
  if [ -s "$W/res.$i" ]; then
    cat "$W/res.$i"
    jrc=$(cat "$W/rc.$i" 2>/dev/null || true)
    if [ "$jrc" != "0" ]; then
      [ -n "$jrc" ] || echo "FAIL  mutant job #$i left no exit status -- its verdict is unknown"
      fail=1
    fi
  else
    echo "FAIL  mutant job #$i left no result -- its verdict is unknown"
    fail=1
  fi
  i=$((i + 1))
done

check_real_surface
# RED fixture: the scan must go red on a table that leaves a gate directory out, or a green scan proves nothing.
grep -Fv -- '"scripts/*"' "$TBL" > "$W/nos.yaml"
if cmp -s "$TBL" "$W/nos.yaml"; then
  echo "FAIL  surface-scan fixture did not apply"
  fail=1
else
  nos_gaps=$(surface_gaps "$W/nos.yaml") || nos_gaps=""
  if [[ -n $nos_gaps ]]; then
    echo "ok    surface scan goes RED on a table without scripts/*"
  else
    echo "FAIL  surface scan stayed green on a table without scripts/*"
    fail=1
  fi
fi
exit "$fail"
