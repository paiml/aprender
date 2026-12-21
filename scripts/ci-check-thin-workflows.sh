#!/usr/bin/env bash
# Shrink-only ratchet on TOTAL inline `run:` shell lines across `.github/workflows/*.yml`.
# Pure POSIX awk + bash 3.2+ (zero Python, zero declare -A).
set -euo pipefail

ROOT="${THIN_WF_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WF_DIR="${THIN_WF_DIR:-$ROOT/.github/workflows}"
BASELINE="${THIN_WF_BASELINE:-$ROOT/scripts/thin_workflows_baseline.txt}"
BASE_BASELINE="${THIN_WF_BASE_BASELINE:-}"

count_run_lines() {
  tr '\r' '\n' < "$1" | awk '
    BEGIN { in_run = 0; base = -1; total = 0 }
    {
      line = $0
      if (in_run) {
        if (line ~ /^[[:space:]]*$/) { next }
        match(line, /^[[:space:]]*/)
        if (RLENGTH > base) {
          if (line !~ /^[[:space:]]*#/) { total++ }
          next
        }
        in_run = 0; base = -1
      }
      if (line ~ /^[[:space:]]*(-[[:space:]]+)?["'\'']?run["'\'']?[[:space:]]*:/) {
        match(line, /^[[:space:]]*/); ind = RLENGTH
        rest = substr(line, ind + 1)
        if (rest ~ /^-[[:space:]]+/) { match(rest, /^-[[:space:]]+/); ind += RLENGTH; rest = substr(rest, RLENGTH + 1) }
        sub(/^["'\'']?run["'\'']?[[:space:]]*:[[:space:]]*/, "", rest)
        in_run = 1; base = ind
        if (rest != "" && rest !~ /^#/ && rest !~ /^[|>]([+-]?[1-9]?|[1-9]?[+-]?)([[:space:]]*(#.*)?)?$/) { total++ }
      } else if (line ~ /\{[^#]*["'\'']?run["'\'']?[[:space:]]*:/) {
        total++
      }
    }
    END { print total + 0 }
  '
}

read_ceiling() {
  local file="$1" val="" n=0 line
  [ -f "$file" ] || { echo "FAIL: missing baseline file: $file" >&2; return 1; }
  while IFS= read -r line; do
    line="${line%$'\r'}"
    case "$line" in ""|\#*) continue ;; esac
    n=$((n + 1)); val="$line"
  done < "$file"
  [ "$n" -eq 1 ] || { echo "FAIL: baseline must have exactly 1 integer line (got $n): $file" >&2; return 1; }
  printf '%s\n' "$val" | grep -qE '^(0|[1-9][0-9]{0,5})$' || { echo "FAIL: non-canonical ceiling '$val' in $file" >&2; return 1; }
  printf '%s\n' "$val"
}

measure_dir() {
  local wf_dir="$1" n=0 total=0 f c
  [ -d "$wf_dir" ] || { echo "FAIL: missing workflows dir: $wf_dir" >&2; return 1; }
  shopt -s nullglob
  for f in "$wf_dir"/*.yml "$wf_dir"/*.yaml; do
    n=$((n + 1)); c="$(count_run_lines "$f")"; total=$((total + c))
  done
  shopt -u nullglob
  [ "$n" -gt 0 ] || { echo "FAIL: anti-vacuity: 0 workflow files in $wf_dir" >&2; return 1; }
  printf '%s %s\n' "$n" "$total"
}

check_ratchet() {
  local cur_lim prev_lim n_files total
  cur_lim="$(read_ceiling "$BASELINE")" || return 1
  if [ -n "$BASE_BASELINE" ]; then
    prev_lim="$(read_ceiling "$BASE_BASELINE")" || return 1
    [ "$cur_lim" -le "$prev_lim" ] || { echo "FAIL: ceiling raised ($prev_lim -> $cur_lim); ratchet is shrink-only" >&2; return 1; }
  elif [ -z "${THIN_WF_DIR:-}" ] && git -C "$ROOT" rev-parse --verify --quiet origin/main:scripts/thin_workflows_baseline.txt >/dev/null 2>&1; then
    local prev_tmp; prev_tmp="$(mktemp "${TMPDIR:-/tmp}/thin-wf-prev-XXXXXX")"
    git -C "$ROOT" show origin/main:scripts/thin_workflows_baseline.txt > "$prev_tmp"
    prev_lim="$(read_ceiling "$prev_tmp")" || { rm -f "$prev_tmp"; return 1; }
    rm -f "$prev_tmp"
    [ "$cur_lim" -le "$prev_lim" ] || { echo "FAIL: ceiling raised vs origin/main ($prev_lim -> $cur_lim)" >&2; return 1; }
  fi
  read -r n_files total <<<"$(measure_dir "$WF_DIR")" || return 1
  [ "$total" -le "$cur_lim" ] || { echo "FAIL: total inline run: lines grew ($total > ceiling $cur_lim); move logic to scripts/ci/*.sh" >&2; return 1; }
  echo "PASS: thin-workflows ratchet ($n_files workflows, $total <= ceiling $cur_lim)"
}

self_test() {
  local td; td="$(mktemp -d "${TMPDIR:-/tmp}/thin-wf-st-XXXXXX")"
  trap 'rm -rf "${td:-}"' RETURN
  local pass=0 expected=18
  run_row() {
    local nm="$1" want="$2" d="$3" b="$4" prev="${5:-}" rc=0
    THIN_WF_DIR="$d" THIN_WF_BASELINE="$b" THIN_WF_BASE_BASELINE="$prev" bash "$0" >/dev/null 2>&1 || rc=$?
    [ "$rc" -eq "$want" ] || { echo "SELF-TEST FAIL [$nm]: rc=$rc want=$want" >&2; return 1; }
    pass=$((pass + 1))
  }
  mkdir -p "$td/ok" "$td/empty" "$td/cr" "$td/list" "$td/ind2" "$td/flow" "$td/zero" "$td/cont" "$td/next"
  printf 'jobs:\n  a:\n    steps:\n      - run: echo one\n      - name: b\n        run: |\n          # comment\n          echo two\n\n          echo three\n' > "$td/ok/a.yml"
  printf '3\n' > "$td/b3.txt"; printf '5\n' > "$td/b5.txt"; printf '2\n' > "$td/b2.txt"
  run_row "exact-ceiling" 0 "$td/ok" "$td/b3.txt"
  run_row "shrink-ok" 0 "$td/ok" "$td/b5.txt"
  run_row "grow-fails" 1 "$td/ok" "$td/b2.txt"
  run_row "anti-vacuity-empty-dir" 1 "$td/empty" "$td/b3.txt"
  run_row "missing-wf-dir" 1 "$td/no-dir" "$td/b3.txt"
  run_row "missing-baseline" 1 "$td/ok" "$td/no-file.txt"
  printf '03\n' > "$td/b03.txt"; printf '3\n4\n' > "$td/bdup.txt"; : > "$td/bempty.txt"; printf '3 extra\n' > "$td/bextra.txt"
  run_row "leading-zero-ceiling" 1 "$td/ok" "$td/b03.txt"
  run_row "multi-line-baseline" 1 "$td/ok" "$td/bdup.txt"
  run_row "vacuous-baseline" 1 "$td/ok" "$td/bempty.txt"
  run_row "malformed-extra-col" 1 "$td/ok" "$td/bextra.txt"
  printf 'jobs:\ra:\r  steps:\r    - name: cr\r      run: |\r        echo 1\r        echo 2\r' > "$td/cr/c.yml"; printf '1\n' > "$td/b1.txt"
  run_row "cr-only-grow" 1 "$td/cr" "$td/b1.txt"
  printf 'jobs:\n  a:\n    steps:\n      - run: |\n          echo 1\n          echo 2\n' > "$td/list/l.yml"
  run_row "list-dash-run-block" 1 "$td/list" "$td/b1.txt"
  printf 'jobs:\n  a:\n    steps:\n      - name: i\n        run: |-2\n          echo 1\n          echo 2\n' > "$td/ind2/i.yml"
  run_row "block-indent-indicator-2" 1 "$td/ind2" "$td/b1.txt"
  printf 'jobs:\n  a:\n    steps:\n      - {run: echo 1}\n      - {run: echo 2}\n' > "$td/flow/f.yml"
  run_row "flow-mapping-run" 1 "$td/flow" "$td/b1.txt"
  printf 'jobs:\n  a:\n    steps:\n      - run: echo 1 &&\n          echo 2\n' > "$td/cont/k.yml"
  run_row "scalar-continuation-lines" 1 "$td/cont" "$td/b1.txt"
  printf 'jobs:\n  a:\n    steps:\n      - run:\n          echo 1\n          echo 2\n' > "$td/next/n.yml"
  run_row "next-line-run-value" 1 "$td/next" "$td/b1.txt"
  run_row "ceiling-raise-refused" 1 "$td/ok" "$td/b5.txt" "$td/b3.txt"
  run_row "ceiling-equal-or-shrink-ok" 0 "$td/ok" "$td/b3.txt" "$td/b5.txt"
  [ "$pass" -eq "$expected" ] || { echo "SELF-TEST COUNT MISMATCH: $pass != $expected" >&2; return 1; }
  echo "SELF-TEST PASS ($pass/$expected)"
}

case "${1:-}" in
  --self-test) self_test ;;
  --print-baseline) measure_dir "$WF_DIR" | awk '{print $2}' ;;
  "") check_ratchet ;;
  *) echo "usage: $0 [--self-test | --print-baseline]" >&2; exit 2 ;;
esac
