#!/usr/bin/env bash
# Shrink-only ratchet for inline `run:` shell lines in `.github/workflows/*.yml`.
# Forces mutable CI/canary/release logic into checked-in `scripts/ci/*.sh`.
set -euo pipefail

ROOT="${THIN_WF_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WF_DIR="${THIN_WF_DIR:-$ROOT/.github/workflows}"
BASELINE="${THIN_WF_BASELINE:-$ROOT/scripts/thin_workflows_baseline.txt}"

count_run_lines() {
  tr '\r' '\n' < "$1" | awk '
    BEGIN { in_run = 0; base = -1; total = 0 }
    {
      line = $0
      if (in_run) {
        if (line ~ /^[[:space:]]*$/) { next }
        match(line, /^[[:space:]]*/)
        ind = RLENGTH
        if (ind > base) {
          if (line !~ /^[[:space:]]*#/) { total++ }
          next
        }
        in_run = 0; base = -1
      }
      if (line ~ /^[[:space:]]*(-[[:space:]]+)?run:[[:space:]]*/) {
        match(line, /^[[:space:]]*/)
        ind = RLENGTH
        rest = substr(line, ind + 1)
        if (rest ~ /^-[[:space:]]+/) {
          match(rest, /^-[[:space:]]+/)
          ind += RLENGTH
          rest = substr(rest, RLENGTH + 1)
        }
        sub(/^run:[[:space:]]*/, "", rest)
        if (rest ~ /^[|>][+-]?([[:space:]]*(#.*)?)?$/) {
          in_run = 1; base = ind
        } else if (rest != "" && rest !~ /^#/) {
          total++
        }
      }
    }
    END { print total + 0 }
  '
}

check_ratchet() {
  local wf_dir="$1" baseline="$2"
  [ -d "$wf_dir" ] || { echo "FAIL: missing workflows dir: $wf_dir" >&2; return 1; }
  [ -f "$baseline" ] || { echo "FAIL: missing baseline file: $baseline" >&2; return 1; }
  declare -A lim=()
  local n_base=0 line name val
  while IFS= read -r line; do
    line="${line%$'\r'}"
    case "$line" in ""|\#*) continue ;; esac
    read -r name val extra <<<"$line" || true
    if [ -z "${name:-}" ] || [ -z "${val:-}" ] || [ -n "${extra:-}" ]; then
      echo "FAIL: malformed baseline row: '$line'" >&2; return 1
    fi
    if ! printf '%s\n' "$val" | grep -qE '^(0|[1-9][0-9]{0,5})$'; then
      echo "FAIL: non-canonical baseline count '$val' for $name" >&2; return 1
    fi
    if [ -n "${lim[$name]:-}" ]; then
      echo "FAIL: duplicate baseline entry for $name" >&2; return 1
    fi
    lim["$name"]="$val"
    n_base=$((n_base + 1))
  done < "$baseline"
  [ "$n_base" -gt 0 ] || { echo "FAIL: vacuous baseline (0 entries): $baseline" >&2; return 1; }

  local n_files=0 rc=0 f base_name got
  shopt -s nullglob
  for f in "$wf_dir"/*.yml "$wf_dir"/*.yaml; do
    n_files=$((n_files + 1))
    base_name="$(basename "$f")"
    got="$(count_run_lines "$f")"
    if [ -z "${lim[$base_name]:-}" ]; then
      echo "FAIL: unbaselined workflow '$base_name' (inline run: lines=$got); add to baseline or move logic to scripts/ci/*.sh" >&2
      rc=1; continue
    fi
    if [ "$got" -gt "${lim[$base_name]}" ]; then
      echo "FAIL: $base_name inline run: lines grew ($got > baseline ${lim[$base_name]}); move logic into scripts/ci/*.sh" >&2
      rc=1
    elif [ "$got" -lt "${lim[$base_name]}" ]; then
      echo "OK:   $base_name shrank (${lim[$base_name]} -> $got; tighten baseline)"
    fi
  done
  shopt -u nullglob
  [ "$n_files" -gt 0 ] || { echo "FAIL: anti-vacuity: 0 workflow files in $wf_dir" >&2; return 1; }
  [ "$rc" -eq 0 ] && echo "PASS: thin-workflows ratchet ($n_files workflows checked)"
  return "$rc"
}

self_test() {
  local td; td="$(mktemp -d "${TMPDIR:-/tmp}/thin-wf-st-XXXXXX")"
  trap 'rm -rf "${td:-}"' RETURN
  local pass=0
  run_row() {
    local nm="$1" want="$2" d="$3" b="$4" rc=0
    check_ratchet "$d" "$b" >/dev/null 2>&1 || rc=$?
    [ "$rc" -eq "$want" ] || { echo "SELF-TEST FAIL [$nm]: rc=$rc want=$want" >&2; return 1; }
    pass=$((pass + 1))
  }
  mkdir -p "$td/ok" "$td/empty" "$td/unbase" "$td/cr" "$td/list"
  printf 'jobs:\n  a:\n    steps:\n      - run: echo one\n      - name: b\n        run: |\n          # comment\n          echo two\n\n          echo three\n' > "$td/ok/a.yml"
  printf 'a.yml 3\n' > "$td/b-ok.txt"
  run_row "exact-baseline" 0 "$td/ok" "$td/b-ok.txt"
  printf 'a.yml 5\n' > "$td/b-shrink.txt"
  run_row "shrink-ok" 0 "$td/ok" "$td/b-shrink.txt"
  printf 'a.yml 2\n' > "$td/b-grow-block.txt"
  run_row "grow-block-fails" 1 "$td/ok" "$td/b-grow-block.txt"
  cp "$td/ok/a.yml" "$td/ok2.yml"; printf '      - run: echo four\n' >> "$td/ok2.yml"
  mkdir -p "$td/grow1"; mv "$td/ok2.yml" "$td/grow1/a.yml"
  run_row "grow-single-fails" 1 "$td/grow1" "$td/b-ok.txt"
  run_row "anti-vacuity-empty-dir" 1 "$td/empty" "$td/b-ok.txt"
  cp "$td/ok/a.yml" "$td/unbase/a.yml"; cp "$td/ok/a.yml" "$td/unbase/new.yml"
  run_row "unbaselined-workflow" 1 "$td/unbase" "$td/b-ok.txt"
  printf 'a.yml 03\n' > "$td/b-bad0.txt"
  run_row "leading-zero-baseline" 1 "$td/ok" "$td/b-bad0.txt"
  printf 'a.yml 3\na.yml 3\n' > "$td/b-dup.txt"
  run_row "duplicate-baseline" 1 "$td/ok" "$td/b-dup.txt"
  printf '' > "$td/b-empty.txt"
  run_row "vacuous-baseline" 1 "$td/ok" "$td/b-empty.txt"
  run_row "missing-baseline" 1 "$td/ok" "$td/no-such.txt"
  printf 'jobs:\ra:\r  steps:\r    - name: cr\r      run: |\r        echo 1\r        echo 2\r' > "$td/cr/c.yml"
  printf 'c.yml 1\n' > "$td/b-cr.txt"
  run_row "cr-only-grow-fails" 1 "$td/cr" "$td/b-cr.txt"
  printf 'jobs:\n  a:\n    steps:\n      - run: |\n          echo 1\n          echo 2\n' > "$td/list/l.yml"
  printf 'l.yml 1\n' > "$td/b-list.txt"
  run_row "list-dash-run-block" 1 "$td/list" "$td/b-list.txt"
  printf 'a.yml 3 extra\n' > "$td/b-extra.txt"
  run_row "malformed-extra-col" 1 "$td/ok" "$td/b-extra.txt"
  run_row "missing-wf-dir" 1 "$td/no-such-dir" "$td/b-ok.txt"
  mkdir -p "$td/zero"; printf 'jobs:\n  a:\n    steps:\n      - uses: actions/checkout@v4\n' > "$td/zero/z.yml"
  printf 'z.yml 0\n' > "$td/b-zero.txt"
  run_row "zero-baseline-ok" 0 "$td/zero" "$td/b-zero.txt"
  echo "SELF-TEST PASS ($pass/$pass)"
}

case "${1:-}" in
  --self-test) self_test ;;
  --print-baseline)
    shopt -s nullglob
    for f in "$WF_DIR"/*.yml "$WF_DIR"/*.yaml; do
      printf '%s %s\n' "$(basename "$f")" "$(count_run_lines "$f")"
    done | LC_ALL=C sort ;;
  "") check_ratchet "$WF_DIR" "$BASELINE" ;;
  *) echo "usage: $0 [--self-test | --print-baseline]" >&2; exit 2 ;;
esac
