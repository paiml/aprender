#!/usr/bin/env bash
# Shrink-only ratchet on TOTAL inline `run:` shell lines across `.github/workflows/*.yml`.
# Pure POSIX awk + bash 3.2+ (zero Python, zero declare -A, zero live env-override bypasses).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

count_run_lines() {
  local f="$1"
  [ -f "$f" ] && [ -r "$f" ] || { echo "FAIL: unreadable or dangling workflow: $f" >&2; return 1; }
  tr '\r' '\n' < "$f" | awk '
    BEGIN { in_run = 0; base = -1; total = 0; bad = 0; fdepth = 0 }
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
      if (line ~ /^[[:space:]]*#/) { next }
      if (line ~ /"[^"]*\\[^"]*"[[:space:]]*:/ ||
          line ~ /^[[:space:]]*(-[[:space:]]+)?(&[^[:space:]]+[[:space:]]+)?![^[:space:]]+[[:space:]]+[^:]+:/ ||
          line ~ /^[[:space:]]*(-[[:space:]]+)?\?[[:space:]]+/ ||
          line ~ /[\[{].*["'\'']?run["'\'']?[[:space:]]*:/ ||
          (fdepth > 0 && line ~ /["'\'']?run["'\'']?[[:space:]]*:/)) {
        bad = 1
      }
      if (line ~ /^[[:space:]]*(-[[:space:]]+)?(&[^[:space:]]+[[:space:]]+)?["'\'']?run["'\'']?[[:space:]]*:/) {
        match(line, /^[[:space:]]*/); ind = RLENGTH
        rest = substr(line, ind + 1)
        if (rest ~ /^-[[:space:]]+/) { match(rest, /^-[[:space:]]+/); ind += RLENGTH; rest = substr(rest, RLENGTH + 1) }
        sub(/^(&[^[:space:]]+[[:space:]]+)?["'\'']?run["'\'']?[[:space:]]*:[[:space:]]*/, "", rest)
        in_run = 1; base = ind
        if (rest != "" && rest !~ /^#/ && rest !~ /^[|>]([+-]?[1-9]?|[1-9]?[+-]?)([[:space:]]*(#.*)?)?$/) { total++ }
      } else {
        fl = line; gsub(/\$\{\{[^}]*\}\}/, "", fl); sub(/#.*$/, "", fl)
        fdepth += gsub(/[\[{]/, "", fl) - gsub(/[\]}]/, "", fl)
        if (fdepth < 0) { fdepth = 0 }
      }
    }
    END { if (bad) { exit 3 }; print total + 0 }
  '
}

read_ceiling() {
  local file="$1" val="" n=0 line
  [ -f "$file" ] && [ -r "$file" ] || { echo "FAIL: missing/unreadable baseline: $file" >&2; return 1; }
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
    n=$((n + 1))
    c="$(count_run_lines "$f")" || { shopt -u nullglob; return 1; }
    total=$((total + c))
  done
  shopt -u nullglob
  [ "$n" -gt 0 ] || { echo "FAIL: anti-vacuity: 0 workflow files in $wf_dir" >&2; return 1; }
  printf '%s %s\n' "$n" "$total"
}

check_ratchet() {
  local wf_dir="$1" baseline="$2" prev_baseline="$3"
  local cur_lim prev_lim measured n_files total
  cur_lim="$(read_ceiling "$baseline")" || return 1
  if [ "$prev_baseline" = "__GIT_ORIGIN_MAIN__" ]; then
    git -C "$ROOT" rev-parse --verify --quiet origin/main >/dev/null 2>&1 || { echo "FAIL: origin/main ref missing" >&2; return 1; }
    if git -C "$ROOT" rev-parse --verify --quiet origin/main:scripts/thin_workflows_baseline.txt >/dev/null 2>&1; then
      local prev_tmp; prev_tmp="$(mktemp "${TMPDIR:-/tmp}/thin-wf-prev-XXXXXX")"
      git -C "$ROOT" show origin/main:scripts/thin_workflows_baseline.txt > "$prev_tmp"
      prev_lim="$(read_ceiling "$prev_tmp")" || { rm -f "$prev_tmp"; return 1; }
      rm -f "$prev_tmp"
    else
      local base_tmp base_m base_n
      base_tmp="$(mktemp -d "${TMPDIR:-/tmp}/thin-wf-base-XXXXXX")"
      git -C "$ROOT" archive origin/main .github/workflows | tar -x -C "$base_tmp" || { rm -rf "${base_tmp:?}"; return 1; }
      base_m="$(measure_dir "$base_tmp/.github/workflows")" || { rm -rf "${base_tmp:?}"; return 1; }
      rm -rf "${base_tmp:?}"
      read -r base_n prev_lim <<<"$base_m"
      [ "$base_n" -gt 0 ] || return 1
    fi
  else
    prev_lim="$(read_ceiling "$prev_baseline")" || return 1
  fi
  [ "$cur_lim" -le "$prev_lim" ] || { echo "FAIL: ceiling raised ($prev_lim -> $cur_lim); ratchet is shrink-only" >&2; return 1; }
  measured="$(measure_dir "$wf_dir")" || return 1
  read -r n_files total <<<"$measured"
  [ "$total" -le "$cur_lim" ] || { echo "FAIL: total inline run: lines grew ($total > ceiling $cur_lim)" >&2; return 1; }
  echo "PASS: thin-workflows ratchet ($n_files workflows, $total <= ceiling $cur_lim)"
}

self_test() {
  local td; td="$(mktemp -d "${TMPDIR:-/tmp}/thin-wf-st-XXXXXX")"
  trap 'rm -rf "${td:-}"' RETURN
  local pass=0 expected=36
  run_row() {
    local nm="$1" want="$2" d="$3" b="$4" prev="$5" rc=0
    bash "$0" --_internal-test "$d" "$b" "$prev" >/dev/null 2>&1 || rc=$?
    [ "$rc" -eq "$want" ] || { echo "SELF-TEST FAIL [$nm]: rc=$rc want=$want" >&2; return 1; }
    pass=$((pass + 1))
  }
  wf_row() {
    local nm="$1" want="$2" body="$3" b="$4" prev="$5" d="$td/$1"
    mkdir -p "$d"; printf -- '%b' "$body" > "$d/a.yml"
    run_row "$nm" "$want" "$d" "$b" "$prev"
  }
  mkdir -p "$td/ok" "$td/empty" "$td/sym"
  printf 'jobs:\n  a:\n    steps:\n      - run: echo one\n      - name: b\n        run: |\n          # cmt\n          echo two\n\n          echo three\n' > "$td/ok/a.yml"
  printf '3\n' > "$td/b3.txt"; printf '5\n' > "$td/b5.txt"; printf '2\n' > "$td/b2.txt"; printf '1\n' > "$td/b1.txt"
  printf '03\n' > "$td/b03.txt"; printf '3\n4\n' > "$td/bdup.txt"; : > "$td/bempty.txt"; printf '3 extra\n' > "$td/bextra.txt"
  run_row "exact-ceiling" 0 "$td/ok" "$td/b3.txt" "$td/b3.txt"
  run_row "shrink-ok" 0 "$td/ok" "$td/b5.txt" "$td/b5.txt"
  run_row "grow-fails" 1 "$td/ok" "$td/b2.txt" "$td/b2.txt"
  run_row "anti-vacuity-empty-dir" 1 "$td/empty" "$td/b3.txt" "$td/b3.txt"
  run_row "missing-wf-dir" 1 "$td/no-dir" "$td/b3.txt" "$td/b3.txt"
  run_row "missing-baseline" 1 "$td/ok" "$td/no-file.txt" "$td/b3.txt"
  run_row "missing-prev-baseline" 1 "$td/ok" "$td/b3.txt" "$td/no-prev.txt"
  run_row "leading-zero-ceiling" 1 "$td/ok" "$td/b03.txt" "$td/b3.txt"
  run_row "multi-line-baseline" 1 "$td/ok" "$td/bdup.txt" "$td/b3.txt"
  run_row "vacuous-baseline" 1 "$td/ok" "$td/bempty.txt" "$td/b3.txt"
  run_row "malformed-extra-col" 1 "$td/ok" "$td/bextra.txt" "$td/b3.txt"
  wf_row "cr-only-grow" 1 'jobs:\ra:\r  steps:\r    - run: |\r        echo 1\r        echo 2\r' "$td/b1.txt" "$td/b1.txt"
  wf_row "list-dash-run-block" 1 'jobs:\n  a:\n    steps:\n      - run: |\n          echo 1\n          echo 2\n' "$td/b1.txt" "$td/b1.txt"
  wf_row "block-indent-2" 1 'jobs:\n  a:\n    steps:\n      - run: |-2\n          echo 1\n          echo 2\n' "$td/b1.txt" "$td/b1.txt"
  wf_row "flow-map-refused" 1 'jobs:\n  a:\n    steps: [{run: echo 1}]\n' "$td/b5.txt" "$td/b5.txt"
  wf_row "flow-seq-refused" 1 'jobs:\n  a:\n    steps: [run: echo 1]\n' "$td/b5.txt" "$td/b5.txt"
  wf_row "flow-hash-refused" 1 'jobs:\n  a:\n    steps: [{name: "x#y", run: echo 1}]\n' "$td/b5.txt" "$td/b5.txt"
  wf_row "flow-multiline-refused" 1 'jobs:\n  a:\n    steps: [\n      {\n        run: echo 1\n      }\n    ]\n' "$td/b5.txt" "$td/b5.txt"
  wf_row "scalar-cont" 1 'jobs:\n  a:\n    steps:\n      - run: echo 1 &&\n          echo 2\n' "$td/b1.txt" "$td/b1.txt"
  wf_row "next-line-val" 1 'jobs:\n  a:\n    steps:\n      - run:\n          echo 1\n          echo 2\n' "$td/b1.txt" "$td/b1.txt"
  ln -s "$td/nonexistent.yml" "$td/sym/broken.yml"
  run_row "dangling-symlink-refused" 1 "$td/sym" "$td/b3.txt" "$td/b3.txt"
  wf_row "hex-escape-refused" 1 'jobs:\n  a:\n    steps:\n      - "\\x72un": echo hi\n' "$td/b3.txt" "$td/b3.txt"
  wf_row "unicode-escape-refused" 1 'jobs:\n  a:\n    steps:\n      - "\\u0072un": echo hi\n' "$td/b3.txt" "$td/b3.txt"
  wf_row "hex-mid-refused" 1 'jobs:\n  a:\n    steps:\n      - "r\\x75n": echo hi\n' "$td/b3.txt" "$td/b3.txt"
  wf_row "tagged-key-refused" 1 'jobs:\n  a:\n    steps:\n      - !foo run: echo hi\n' "$td/b3.txt" "$td/b3.txt"
  wf_row "anchor-tag-refused" 1 'jobs:\n  a:\n    steps:\n      - &a !foo run: echo hi\n' "$td/b3.txt" "$td/b3.txt"
  wf_row "tag-anchor-refused" 1 'jobs:\n  a:\n    steps:\n      - !foo &a run: echo hi\n' "$td/b3.txt" "$td/b3.txt"
  wf_row "tag-unicode-refused" 1 'jobs:\n  a:\n    steps:\n      - !foo "\\u0072un": echo hi\n' "$td/b3.txt" "$td/b3.txt"
  wf_row "explicit-key-refused" 1 'jobs:\n  a:\n    steps:\n      - ? run\n        : echo hi\n' "$td/b3.txt" "$td/b3.txt"
  wf_row "anchored-counted" 1 'jobs:\n  a:\n    steps:\n      - &a run: echo 1\n      - &b run: echo 2\n' "$td/b1.txt" "$td/b1.txt"
  wf_row "spaced-counted" 1 'jobs:\n  a:\n    steps:\n      - run : echo 1\n      - run : echo 2\n' "$td/b1.txt" "$td/b1.txt"
  wf_row "quoted-counted" 1 'jobs:\n  a:\n    steps:\n      - "run": echo 1\n      - '\''run'\'': echo 2\n' "$td/b1.txt" "$td/b1.txt"
  run_row "ceiling-raise-refused" 1 "$td/ok" "$td/b5.txt" "$td/b3.txt"
  run_row "ceiling-shrink-ok" 0 "$td/ok" "$td/b3.txt" "$td/b5.txt"
  # Real-git origin/main bootstrap test (baseline absent on origin/main; ceiling measured from origin/main workflows)
  mkdir -p "$td/gitrepo/.github/workflows" "$td/gitrepo/scripts"
  cp "$td/ok/a.yml" "$td/gitrepo/.github/workflows/a.yml"
  cp "$0" "$td/gitrepo/scripts/ci-check-thin-workflows.sh"
  git -C "$td/gitrepo" init -q && git -C "$td/gitrepo" config user.email t@t && git -C "$td/gitrepo" config user.name t
  git -C "$td/gitrepo" add .github/workflows/a.yml && git -C "$td/gitrepo" commit -qm base
  git -C "$td/gitrepo" update-ref refs/remotes/origin/main HEAD
  printf '3\n' > "$td/gitrepo/scripts/thin_workflows_baseline.txt"
  local rc=0; bash "$td/gitrepo/scripts/ci-check-thin-workflows.sh" >/dev/null 2>&1 || rc=$?
  [ "$rc" -eq 0 ] || { echo "SELF-TEST FAIL [bootstrap-exact-ok]: rc=$rc want=0" >&2; return 1; }; pass=$((pass + 1))
  printf '4\n' > "$td/gitrepo/scripts/thin_workflows_baseline.txt"
  rc=0; bash "$td/gitrepo/scripts/ci-check-thin-workflows.sh" >/dev/null 2>&1 || rc=$?
  [ "$rc" -eq 1 ] || { echo "SELF-TEST FAIL [bootstrap-raise-refused]: rc=$rc want=1" >&2; return 1; }; pass=$((pass + 1))
  [ "$pass" -eq "$expected" ] || { echo "SELF-TEST COUNT MISMATCH: $pass != $expected" >&2; return 1; }
  echo "SELF-TEST PASS ($pass/$expected)"
}

case "${1:-}" in
  --self-test) self_test ;;
  --_internal-test) [ $# -eq 4 ] || exit 2; check_ratchet "$2" "$3" "$4" ;;
  --print-baseline) measure_dir "$ROOT/.github/workflows" | awk '{print $2}' ;;
  "") check_ratchet "$ROOT/.github/workflows" "$ROOT/scripts/thin_workflows_baseline.txt" "__GIT_ORIGIN_MAIN__" ;;
  *) echo "usage: $0 [--self-test | --print-baseline]" >&2; exit 2 ;;
esac
