#!/usr/bin/env bash
# Shrink-only budget hygiene ratchet on literal inline `run:` lines across `.github/workflows/**/*.{yml,yaml,json}`
# and `.github/actions/**/action.y*ml`. Out of scope (disclosed): docker://, Dockerfile RUN, github-script JS,
# dynamic shell indirection (secrets/vars/matrix/format()/env['X']/quoted env.X/body env.X+flag/eval/bash -c), flow uses:, `- - run:`.
set -euo pipefail
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES GIT_COMMON_DIR
ROOT="${THIN_WF_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"

count_run_lines() {
  local f="$1"
  [ -f "$f" ] && [ -r "$f" ] || { echo "FAIL: unreadable or dangling YAML: $f" >&2; return 1; }
  tr '\r' '\n' < "$f" | awk -v fname="$f" '
    BEGIN { in_run = 0; base = -1; total = 0; bad = 0 }
    {
      line = $0
      if (in_run) {
        if (line ~ /^[[:space:]]*$/) { next }
        match(line, /^[[:space:]]*/)
        if (RLENGTH > base) {
          if (line ~ /^[[:space:]]*\$\{\{[[:space:]]*(env|inputs)\.[^}]*\}\}[[:space:]]*$/) { bad = 1 }
          total++; next
        }
        in_run = 0; base = -1
      }
      if (line ~ /^[[:space:]]*#/) { next }
      if (line ~ /"[^"]*\\[^"]*"[[:space:]]*:/ ||
          line ~ /^[[:space:]]*(-[[:space:]]+)?(&[^[:space:]]+[[:space:]]+)?![^[:space:]]+[[:space:]]+[^:]+:/ ||
          line ~ /^[[:space:]]*(-[[:space:]]+)?(\?|\*[^[:space:]]+[[:space:]]*:|<<[[:space:]]*:)/ ||
          line ~ /^[[:space:]]*(-[[:space:]]+)?steps[[:space:]]*:[[:space:]]*\[/ ||
          (line !~ /^[[:space:]]*(-[[:space:]]+)?(&[^[:space:]]+[[:space:]]+)*["'\'']?run["'\'']?[[:space:]]*:/ &&
           line ~ /(^|[[:space:],\[{])["'\'']?run["'\'']?[[:space:]]*:/) ||
          (line ~ /^[[:space:]]*(-[[:space:]]+)?(&[^[:space:]]+[[:space:]]+)*["'\'']?uses["'\'']?[[:space:]]*:[[:space:]]*["'\'']?[[:space:]]*\.\// &&
           (line ~ /\.\./ || line !~ /^[[:space:]]*(-[[:space:]]+)?(&[^[:space:]]+[[:space:]]+)*["'\'']?uses["'\'']?[[:space:]]*:[[:space:]]*["'\'']?\.\/\.github\/(workflows|actions)\//))) {
        bad = 1
      }
      if (line ~ /^[[:space:]]*(-[[:space:]]+)?(&[^[:space:]]+[[:space:]]+)*["'\'']?run["'\'']?[[:space:]]*:/) {
        match(line, /^[[:space:]]*/); ind = RLENGTH
        rest = substr(line, ind + 1)
        if (rest ~ /^-[[:space:]]+/) { match(rest, /^-[[:space:]]+/); ind += RLENGTH; rest = substr(rest, RLENGTH + 1) }
        sub(/^(&[^[:space:]]+[[:space:]]+)*["'\'']?run["'\'']?[[:space:]]*:[[:space:]]*/, "", rest)
        if (rest ~ /^\*/ || rest ~ /\$\{\{[[:space:]]*(env|inputs)\./) { bad = 1 }
        in_run = 1; base = ind
        if (rest != "" && rest !~ /^#/ && rest !~ /^[|>]([+-]?[1-9]?|[1-9]?[+-]?)([[:space:]]*(#.*)?)?$/) { total++ }
      }
    }
    END { if (bad) { print "FAIL: disallowed YAML/run construct in " fname > "/dev/stderr"; exit 3 }; print total + 0 }
  '
}

read_ceiling() {
  local file="$1" val="" n=0 line
  [ -f "$file" ] && [ -r "$file" ] || { echo "FAIL: missing/unreadable baseline: $file" >&2; return 1; }
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    case "$line" in ""|\#*) continue ;; esac
    n=$((n + 1)); val="$line"
  done < "$file"
  [ "$n" -eq 1 ] || { echo "FAIL: baseline must have 1 integer line (got $n): $file" >&2; return 1; }
  printf '%s\n' "$val" | grep -qE '^(0|[1-9][0-9]{0,5})$' || { echo "FAIL: bad ceiling '$val'" >&2; return 1; }
  printf '%s\n' "$val"
}

measure_dir() {
  local wf_dir="$1" act_dir list_tmp syms asyms n=0 total=0 f c
  [ -d "$wf_dir" ] || { echo "FAIL: missing workflows dir: $wf_dir" >&2; return 1; }
  act_dir="$(dirname "$wf_dir")/actions"
  syms="$(find "$wf_dir" -type l)" || return 1
  if [ -d "$act_dir" ]; then asyms="$(find "$act_dir" -type l)" || return 1; syms="${syms}${asyms}"; fi
  [ -z "$syms" ] || { echo "FAIL: symlinks forbidden in workflow/action dirs: $syms" >&2; return 1; }
  list_tmp="$(mktemp "${TMPDIR:-/tmp}/thin-wf-files-XXXXXX")"
  if ! find "$wf_dir" \( -name '*.yml' -o -name '*.yaml' -o -name '*.json' \) > "$list_tmp"; then
    rm -f "$list_tmp"; return 1
  fi
  if [ -d "$act_dir" ] && ! find "$act_dir" \( -name 'action.yml' -o -name 'action.yaml' \) >> "$list_tmp"; then
    rm -f "$list_tmp"; return 1
  fi
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    n=$((n + 1))
    if ! c="$(count_run_lines "$f")"; then
      rm -f "$list_tmp"; return 1
    fi
    total=$((total + c))
  done < "$list_tmp"
  rm -f "$list_tmp"
  [ "$n" -gt 0 ] || { echo "FAIL: anti-vacuity: 0 workflow/action files in $wf_dir" >&2; return 1; }
  printf '%s %s\n' "$n" "$total"
}

check_ratchet() {
  local wf_dir="$1" baseline="$2" prev_baseline="$3"
  local cur_lim prev_lim measured n_files total
  cur_lim="$(read_ceiling "$baseline")" || return 1
  if [ "$prev_baseline" = "__GIT_ORIGIN_MAIN__" ]; then
    git -C "$ROOT" rev-parse --verify --quiet origin/main >/dev/null 2>&1 || { echo "FAIL: origin/main missing" >&2; return 1; }
    if git -C "$ROOT" rev-parse --verify --quiet origin/main:scripts/thin_workflows_baseline.txt >/dev/null 2>&1; then
      local prev_tmp; prev_tmp="$(mktemp "${TMPDIR:-/tmp}/thin-wf-prev-XXXXXX")"
      git -C "$ROOT" show origin/main:scripts/thin_workflows_baseline.txt > "$prev_tmp"
      prev_lim="$(read_ceiling "$prev_tmp")" || { rm -f "$prev_tmp"; return 1; }
      rm -f "$prev_tmp"
    else
      local base_tmp base_m base_n
      base_tmp="$(mktemp -d "${TMPDIR:-/tmp}/thin-wf-base-XXXXXX")"
      git -C "$ROOT" archive origin/main .github | tar -x -C "$base_tmp" || { rm -rf "${base_tmp:?}"; return 1; }
      base_m="$(measure_dir "$base_tmp/.github/workflows")" || { rm -rf "${base_tmp:?}"; return 1; }
      rm -rf "${base_tmp:?}"
      read -r base_n prev_lim <<<"$base_m"
      [ "$base_n" -gt 0 ] || return 1
    fi
  else
    prev_lim="$(read_ceiling "$prev_baseline")" || return 1
  fi
  [ "$cur_lim" -le "$prev_lim" ] || { echo "FAIL: ceiling raised ($prev_lim -> $cur_lim)" >&2; return 1; }
  measured="$(measure_dir "$wf_dir")" || return 1
  read -r n_files total <<<"$measured"
  [ "$total" -le "$cur_lim" ] || { echo "FAIL: inline run: lines grew ($total > $cur_lim)" >&2; return 1; }
  echo "PASS: thin-workflows ratchet ($n_files files, $total <= ceiling $cur_lim)"
}

self_test() {
  local td; td="$(mktemp -d "${TMPDIR:-/tmp}/thin-wf-st-XXXXXX")"
  trap 'rm -rf "${td:-}"' RETURN
  local pass=0 expected=71
  run_row() {
    local nm="$1" want="$2" d="$3" b="$4" prev="$5" rc=0
    bash "$0" --_internal-test "$d" "$b" "$prev" >/dev/null 2>&1 || rc=$?
    [ "$rc" -eq "$want" ] || { echo "SELF-TEST FAIL [$nm]: rc=$rc want=$want" >&2; return 1; }
    pass=$((pass + 1))
  }
  wf_row() {
    local nm="$1" want="$2" body="$3" b="$4" prev="$5" d="$td/$1/workflows"
    mkdir -p "$d"; printf -- '%b' "$body" > "$d/a.yml"
    run_row "$nm" "$want" "$d" "$b" "$prev"
  }
  mkdir -p "$td/ok/workflows" "$td/empty/workflows" "$td/sym/workflows" "$td/realsym/workflows" "$td/realsym/actions" "$td/act/workflows" "$td/act/actions/x/y"
  printf 'jobs:\n  a:\n    steps:\n      - run: echo one\n      - name: b\n        run: |\n          echo two\n\n          echo three\n' > "$td/ok/workflows/a.yml"
  printf '3\n' > "$td/b3.txt"; printf '5\n' > "$td/b5.txt"; printf '2\n' > "$td/b2.txt"; printf '1\n' > "$td/b1.txt"; printf '0\n' > "$td/b0.txt"; printf '100000\n' > "$td/b100k.txt"; printf '1000000\n' > "$td/b1m.txt"
  printf '03\n' > "$td/b03.txt"; printf '3\n4\n' > "$td/bdup.txt"; printf '3\n4' > "$td/bunterm.txt"; printf '# c\r\n3\r\n' > "$td/bcrlf.txt"; : > "$td/bempty.txt"; printf '3 extra\n' > "$td/bextra.txt"
  run_row "exact-ceiling" 0 "$td/ok/workflows" "$td/b3.txt" "$td/b3.txt"; run_row "shrink-ok" 0 "$td/ok/workflows" "$td/b5.txt" "$td/b5.txt"; run_row "six-digit-ceiling-ok" 0 "$td/ok/workflows" "$td/b100k.txt" "$td/b100k.txt"; run_row "seven-digit-ceiling-fails" 1 "$td/ok/workflows" "$td/b1m.txt" "$td/b1m.txt"; run_row "unterm-baseline-fails" 1 "$td/ok/workflows" "$td/bunterm.txt" "$td/b3.txt"; run_row "comment-crlf-baseline-ok" 0 "$td/ok/workflows" "$td/bcrlf.txt" "$td/bcrlf.txt"
  run_row "grow-fails" 1 "$td/ok/workflows" "$td/b2.txt" "$td/b2.txt"; run_row "anti-vacuity-empty-dir" 1 "$td/empty/workflows" "$td/b3.txt" "$td/b3.txt"
  run_row "missing-wf-dir" 1 "$td/no-dir" "$td/b3.txt" "$td/b3.txt"; run_row "missing-baseline" 1 "$td/ok/workflows" "$td/no-file.txt" "$td/b3.txt"
  run_row "missing-prev-baseline" 1 "$td/ok/workflows" "$td/b3.txt" "$td/no-prev.txt"; run_row "leading-zero-ceiling" 1 "$td/ok/workflows" "$td/b03.txt" "$td/b3.txt"
  run_row "multi-line-baseline" 1 "$td/ok/workflows" "$td/bdup.txt" "$td/b3.txt"; run_row "vacuous-baseline" 1 "$td/ok/workflows" "$td/bempty.txt" "$td/b3.txt"
  run_row "malformed-extra-col" 1 "$td/ok/workflows" "$td/bextra.txt" "$td/b3.txt"
  wf_row "cr-only-grow" 1 'jobs:\ra:\r  steps:\r    - run: |\r        echo 1\r        echo 2\r' "$td/b1.txt" "$td/b1.txt"; wf_row "list-dash-run-block" 1 'jobs:\n  a:\n    steps:\n      - run: |\n          echo 1\n          echo 2\n' "$td/b1.txt" "$td/b1.txt"
  wf_row "hash-in-quoted-body" 1 'jobs:\n  a:\n    steps:\n      - run: |\n          echo "\n          # $(touch pwn)\n          "\n' "$td/b2.txt" "$td/b2.txt"; wf_row "block-indent-2" 1 'jobs:\n  a:\n    steps:\n      - run: |-2\n          echo 1\n          echo 2\n' "$td/b1.txt" "$td/b1.txt"
  wf_row "flow-map-refused" 1 'jobs:\n  a:\n    steps: [{run: echo 1}]\n' "$td/b5.txt" "$td/b5.txt"; wf_row "flow-seq-refused" 1 'jobs:\n  a:\n    steps: [run: echo 1]\n' "$td/b5.txt" "$td/b5.txt"
  wf_row "flow-hash-refused" 1 'jobs:\n  a:\n    steps: [{name: "x#y", run: echo 1}]\n' "$td/b5.txt" "$td/b5.txt"; wf_row "flow-multiline-refused" 1 'jobs:\n  a:\n    steps: [\n      {\n        run: echo 1\n      }\n    ]\n' "$td/b5.txt" "$td/b5.txt"
  wf_row "flow-multiline-midline-refused" 1 'jobs:\n  a:\n    steps: [\n      {\n        name: x, run: echo hi\n      }\n    ]\n' "$td/b5.txt" "$td/b5.txt"; wf_row "flow-quoted-bracket-refused" 1 'jobs:\n  a:\n    steps: [\n      {\n        name: "]]}",\n        run: echo hi\n      }\n    ]\n' "$td/b5.txt" "$td/b5.txt"
  wf_row "flow-multiline-dq-bracket-refused" 1 'jobs:\n  a:\n    steps: [ "x\n      ]",\n      name: y, run: echo 1\n    ]\n' "$td/b5.txt" "$td/b5.txt"; wf_row "flow-multiline-sq-bracket-refused" 1 'jobs:\n  a:\n    steps: [\n      '\'']'\'',\n      name: x, run: echo hi\n    ]\n' "$td/b5.txt" "$td/b5.txt"
  wf_row "flow-plain-apostrophe-refused" 1 'jobs:\n  a:\n    steps: [\n      { name: don'\''t, id: '\''}}'\'',\n      , run: echo 1 }\n    ]\n' "$td/b5.txt" "$td/b5.txt"; wf_row "multi-anchor-run-counted" 1 'jobs:\n  a:\n    steps:\n      - &a &b run: echo 1\n      - &c &d run: echo 2\n' "$td/b1.txt" "$td/b1.txt"
  wf_row "unbalanced-sq-then-flow-refused" 1 'jobs:\n  a:\n    name: foo'\''bar\n    steps: [{name: y, run: echo 1}]\n' "$td/b5.txt" "$td/b5.txt"; wf_row "unbalanced-dq-then-flow-refused" 1 'jobs:\n  a:\n    name: say "\n    steps: [{name: y, run: echo 1}]\n' "$td/b5.txt" "$td/b5.txt"
  wf_row "comment-run-ignored-and-ws-blank" 0 '# run: echo 1\njobs:\n  a:\n    steps:\n      - run: |\n          echo 1\n          \n' "$td/b1.txt" "$td/b1.txt"
  wf_row "indent-boundary-sibling-ok" 0 'jobs:\n  a:\n    steps:\n      - name: a\n        run: |\n          echo 1\n        if: always()\n' "$td/b1.txt" "$td/b1.txt"; wf_row "multi-anchor-uses-refused" 1 'jobs:\n  a:\n    steps:\n      - &a &b uses: ./ci/act\n' "$td/b5.txt" "$td/b5.txt"
  wf_row "run-alias-value-refused" 1 'x: &sh |\n  echo 1\n  echo 2\njobs:\n  a:\n    steps:\n      - run: *sh\n' "$td/b5.txt" "$td/b5.txt"; wf_row "run-env-expr-refused" 1 'jobs:\n  a:\n    env:\n      X: |\n        echo 1\n    steps:\n      - run: ${{ env.X }}\n' "$td/b5.txt" "$td/b5.txt"
  wf_row "run-inputs-expr-refused" 1 'jobs:\n  a:\n    steps:\n      - run: ${{ inputs.cmd }}\n' "$td/b5.txt" "$td/b5.txt"; wf_row "run-inline-inputs-refused" 1 'jobs:\n  a:\n    steps:\n      - run: echo ${{ inputs.cmd }}\n' "$td/b5.txt" "$td/b5.txt"; wf_row "zero-ceiling-ok" 0 'jobs:\n  a:\n    steps:\n      - uses: actions/checkout@v4\n' "$td/b0.txt" "$td/b0.txt"; wf_row "run-body-env-expr-refused" 1 'jobs:\n  a:\n    steps:\n      - run: |\n          ${{ env.X }}\n' "$td/b5.txt" "$td/b5.txt"
  wf_row "local-uses-outside-github-refused" 1 'jobs:\n  a:\n    steps:\n      - uses: ./ci/act\n' "$td/b5.txt" "$td/b5.txt"; wf_row "local-uses-traversal-refused" 1 'jobs:\n  a:\n    steps:\n      - uses: ./.github/actions/../../ci/act\n' "$td/b5.txt" "$td/b5.txt"
  wf_row "anchored-uses-refused" 1 'jobs:\n  a:\n    steps:\n      - &a uses: ./ci/act\n' "$td/b5.txt" "$td/b5.txt"; wf_row "anchored-quoted-uses-refused" 1 'jobs:\n  a:\n    steps:\n      - &a "uses": ./ci/act\n' "$td/b5.txt" "$td/b5.txt"
  wf_row "scalar-cont" 1 'jobs:\n  a:\n    steps:\n      - run: echo 1 &&\n          echo 2\n' "$td/b1.txt" "$td/b1.txt"; wf_row "next-line-val" 1 'jobs:\n  a:\n    steps:\n      - run:\n          echo 1\n          echo 2\n' "$td/b1.txt" "$td/b1.txt"
  ln -s "$td/nonexistent.yml" "$td/sym/workflows/broken.yml"; run_row "dangling-symlink-refused" 1 "$td/sym/workflows" "$td/b3.txt" "$td/b3.txt"; ln -s "$td/ok/workflows/a.yml" "$td/realsym/workflows/live.yml"; run_row "live-symlink-refused" 1 "$td/realsym/workflows" "$td/b3.txt" "$td/b3.txt"
  wf_row "hex-escape-refused" 1 'jobs:\n  a:\n    steps:\n      - "\\x72un": echo hi\n' "$td/b3.txt" "$td/b3.txt"; wf_row "unicode-escape-refused" 1 'jobs:\n  a:\n    steps:\n      - "\\u0072un": echo hi\n' "$td/b3.txt" "$td/b3.txt"
  wf_row "hex-mid-refused" 1 'jobs:\n  a:\n    steps:\n      - "r\\x75n": echo hi\n' "$td/b3.txt" "$td/b3.txt"; wf_row "tagged-key-refused" 1 'jobs:\n  a:\n    steps:\n      - !foo run: echo hi\n' "$td/b3.txt" "$td/b3.txt"
  wf_row "anchor-tag-refused" 1 'jobs:\n  a:\n    steps:\n      - &a !foo run: echo hi\n' "$td/b3.txt" "$td/b3.txt"; wf_row "tag-anchor-refused" 1 'jobs:\n  a:\n    steps:\n      - !foo &a run: echo hi\n' "$td/b3.txt" "$td/b3.txt"
  wf_row "tag-unicode-refused" 1 'jobs:\n  a:\n    steps:\n      - !foo "\\u0072un": echo hi\n' "$td/b3.txt" "$td/b3.txt"; wf_row "explicit-key-refused" 1 'jobs:\n  a:\n    steps:\n      - ? run\n        : echo hi\n' "$td/b3.txt" "$td/b3.txt"
  wf_row "alias-key-refused" 1 'jobs:\n  a:\n    steps:\n      - &k run: echo 1\n      - *k : echo 2\n' "$td/b5.txt" "$td/b5.txt"; wf_row "merge-key-refused" 1 'jobs:\n  a:\n    steps:\n      - <<: *base\n' "$td/b5.txt" "$td/b5.txt"
  wf_row "anchored-counted" 1 'jobs:\n  a:\n    steps:\n      - &a run: echo 1\n      - &b run: echo 2\n' "$td/b1.txt" "$td/b1.txt"; wf_row "spaced-counted" 1 'jobs:\n  a:\n    steps:\n      - run : echo 1\n      - run : echo 2\n' "$td/b1.txt" "$td/b1.txt"
  wf_row "quoted-counted" 1 'jobs:\n  a:\n    steps:\n      - "run": echo 1\n      - '\''run'\'': echo 2\n' "$td/b1.txt" "$td/b1.txt"
  cp "$td/ok/workflows/a.yml" "$td/act/workflows/a.yml"; printf 'runs:\n  using: composite\n  steps:\n    - run: echo action\n' > "$td/act/actions/x/y/action.yml"; run_row "composite-action-nested-counted" 1 "$td/act/workflows" "$td/b3.txt" "$td/b3.txt"
  mkdir -p "$td/gitrepo/.github/workflows" "$td/gitrepo/scripts/ci" "$td/badfind"; cp "$td/ok/workflows/a.yml" "$td/gitrepo/.github/workflows/a.yml"; cp "$0" "$td/gitrepo/scripts/ci/thin_workflows_ratchet.sh"
  printf '#!/usr/bin/env bash\ncase "$*" in *-type\\ l*) [ "${FAIL_TYPE:-}" = "l" ] && [ "$1" = "${FAIL_DIR:-}" ] && exit 1; exit 0;; esac\n[ "${FAIL_TYPE:-}" != "l" ] && [ "$1" = "${FAIL_DIR:-}" ] && { echo "$1/a.yml"; exit 1; }\nexec /usr/bin/find "$@"\n' > "$td/badfind/find"; chmod +x "$td/badfind/find"
  local rc=0; for _fcase in "w:$td/act/workflows:" "a:$td/act/actions:" "sw:$td/act/workflows:l" "sa:$td/act/actions:l"; do IFS=: read -r _fn _fd _ft <<<"$_fcase"; rc=0; FAIL_DIR="$_fd" FAIL_TYPE="$_ft" PATH="$td/badfind:$PATH" bash "$0" --_internal-test "$td/act/workflows" "$td/b5.txt" "$td/b5.txt" >/dev/null 2>&1 || rc=$?; [ "$rc" -eq 1 ] || { echo "SELF-TEST FAIL [find-$_fn]: rc=$rc" >&2; return 1; }; pass=$((pass + 1)); done
  _g() { git -C "$td/gitrepo" -c commit.gpgsign=false -c core.hooksPath=/dev/null -c user.email=t@t -c user.name=t "$@"; }; _g init -q && _g add .github/workflows/a.yml && _g commit -qm base && _g update-ref refs/remotes/origin/main HEAD
  printf '3\n' > "$td/gitrepo/scripts/thin_workflows_baseline.txt"; rc=0; bash "$td/gitrepo/scripts/ci/thin_workflows_ratchet.sh" >/dev/null 2>&1 || rc=$?; [ "$rc" -eq 0 ] || { echo "SELF-TEST FAIL [bootstrap-ok]: rc=$rc" >&2; return 1; }; pass=$((pass + 1)); printf '4\n' > "$td/gitrepo/scripts/thin_workflows_baseline.txt"; rc=0; bash "$td/gitrepo/scripts/ci/thin_workflows_ratchet.sh" >/dev/null 2>&1 || rc=$?; [ "$rc" -eq 1 ] || { echo "SELF-TEST FAIL [bootstrap-raise]: rc=$rc" >&2; return 1; }; pass=$((pass + 1))
  printf '2\n' > "$td/gitrepo/scripts/thin_workflows_baseline.txt"; _g add scripts/thin_workflows_baseline.txt && _g commit -qm base2 && _g update-ref refs/remotes/origin/main HEAD; printf '3\n' > "$td/gitrepo/scripts/thin_workflows_baseline.txt"; rc=0; bash "$td/gitrepo/scripts/ci/thin_workflows_ratchet.sh" >/dev/null 2>&1 || rc=$?; [ "$rc" -eq 1 ] || { echo "SELF-TEST FAIL [origin-baseline-beats-archive]: rc=$rc" >&2; return 1; }; pass=$((pass + 1))
  printf '3\n' > "$td/gitrepo/scripts/thin_workflows_baseline.txt"; _g add scripts/thin_workflows_baseline.txt scripts/ci/thin_workflows_ratchet.sh && _g commit -qm base3 && _g update-ref refs/remotes/origin/main HEAD; printf '4\n' > "$td/gitrepo/scripts/thin_workflows_baseline.txt"; rc=0; bash "$td/gitrepo/scripts/ci/thin_workflows_ratchet.sh" >/dev/null 2>&1 || rc=$?; [ "$rc" -eq 1 ] || { echo "SELF-TEST FAIL [post-bootstrap-raise]: rc=$rc" >&2; return 1; }; pass=$((pass + 1))
  printf '3\n' > "$td/gitrepo/scripts/thin_workflows_baseline.txt"; sed 's/total++/total += 0/g' "$td/gitrepo/scripts/ci/thin_workflows_ratchet.sh" > "$td/gitrepo/scripts/ci/thin_workflows_ratchet.sh.tmp" && mv "$td/gitrepo/scripts/ci/thin_workflows_ratchet.sh.tmp" "$td/gitrepo/scripts/ci/thin_workflows_ratchet.sh"; printf 'jobs:\n  a:\n    steps:\n      - run: echo 1\n      - run: echo 2\n      - run: echo 3\n      - run: echo 4\n' > "$td/gitrepo/.github/workflows/a.yml"; rc=0; bash "$td/gitrepo/scripts/ci/thin_workflows_ratchet.sh" >/dev/null 2>&1 || rc=$?; [ "$rc" -eq 0 ] || { echo "SELF-TEST FAIL [tampered-head-evades]: rc=$rc" >&2; return 1; }; rc=0; (set -o pipefail; git -C "$td/gitrepo" show origin/main:scripts/ci/thin_workflows_ratchet.sh | THIN_WF_ROOT="$td/gitrepo" bash -s) >/dev/null 2>&1 || rc=$?; [ "$rc" -eq 1 ] || { echo "SELF-TEST FAIL [counter-tamper-origin-main]: rc=$rc" >&2; return 1; }; pass=$((pass + 1))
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
