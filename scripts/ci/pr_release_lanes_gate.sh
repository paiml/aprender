#!/usr/bin/env bash
# pr_release_lanes_gate.sh -- the release_lanes.sh gates and the bashrs gate, on a PR that touches what they read (ruling N38).
#
# WHY: the guards that judge scripts/release/*.sh (guard-cargo m16 bashrs, m28 mutants) skip on
# pull_request events, so #6529 (SEC001) failed only in merge_group. The bashrs gate reads every shell
# script and Makefile, so a change of any of them asks it. pr-light calls this script;
# it is a plain blocking step (C324 rule 6: no continue-on-error, no advisory state).
#
# WHAT: diff the PR against the base ref (a deleted file and both names of a rename count), then
#   scripts/release/release_lanes.sh changed -> release_lanes.sh --self-test and --mutants
#   any *.sh, *.bash, Makefile or tools.toml -> scripts/check_bashrs_gate.sh --root REPO (the release's bashrs verdict, whole repo)
#   neither                                  -> print "not triggered" and exit 0
#
# Usage: pr_release_lanes_gate.sh [BASE_REF]   (default origin/main; uses BASE...HEAD)
#        pr_release_lanes_gate.sh --plan       (reads changed paths on stdin, a NUL after each, prints the plan)
#        pr_release_lanes_gate.sh --self-test
# Exit: 0 green or not triggered, 1 a gate is red, 2 environment (bashrs absent or vacuous, git failed).
set -euo pipefail

PROG=pr_release_lanes_gate.sh
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

# plan: changed paths on stdin, a NUL after each -> lines "lanes" and/or "bashrs". "bashrs" for every file check_bashrs_gate.sh reads
# (its git ls-files surface) and for tools.toml, which pins the linter; the gate has no per-file mode.
plan() {
  local p lanes=0 sh=0
  while IFS= read -r -d '' p; do
    case "$p" in
      scripts/release/release_lanes.sh) lanes=1; sh=1 ;;
      *.sh | *.bash | Makefile | */Makefile | tools.toml) sh=1 ;;
    esac
  done
  [ "$lanes" = 1 ] && echo lanes
  [ "$sh" = 1 ] && echo bashrs
  return 0
}

# changed_paths <repo> <what git diff compares>...: the paths that differ, a NUL after each. --no-renames lists a rename
# as a delete and an add, so the old name is there. Without -z git quotes a name that holds a quote, a tab, a line break
# or a non-ASCII letter, and a quoted name does not end in .sh.
changed_paths() { git -C "$1" diff -z --no-renames --name-only "${@:2}"; }

self_test() {
  local bad=0
  check() { # NAME EXPECTED GOT
    if [ "$3" = "$2" ]; then echo "  ok    $1"; else echo "  BAD   $1: got '$3' want '$2'"; bad=$((bad + 1)); fi
  }
  expect() { # NAME EXPECTED INPUT, one path on a line
    check "$1" "$2" "$(printf '%b' "$3" | tr '\n' '\0' | plan | tr '\n' ',')"
  }
  expect triggers_on_release_lanes "lanes,bashrs," 'scripts/release/release_lanes.sh\n'
  expect gates_other_release_script "bashrs," 'scripts/release/promote_rc.sh\n'
  expect lanes_plus_sibling "lanes,bashrs," 'a.rs\nscripts/release/release_lanes.sh\nscripts/release/x.sh\n'
  expect gate_script_itself "bashrs," 'scripts/check_bashrs_gate.sh\n'
  expect script_in_crate_folder "bashrs," 'crates/x/tests/run.sh\n'
  expect bash_extension "bashrs," 'a/b.bash\n'
  expect makefile_at_root "bashrs," 'Makefile\n'
  expect makefile_in_crate "bashrs," 'crates/x/Makefile\n'
  expect pinned_versions_file "bashrs," 'tools.toml\n'
  expect lanes_only_for_its_own_path "bashrs," 'xscripts/release/release_lanes.sh\n'
  expect silent_on_unrelated "" 'src/lib.rs\n.github/workflows/ci.yml\ncrates/x/tools.toml\n'
  expect silent_on_non_shell_release_file "" 'scripts/release/ledger.py\nscripts/release/fleet-waivers.tsv\n'
  expect silent_on_shell_like_names "" 'scripts/release/sub/dir.sh.txt\nMakefile.bak\ncrates/x/GNUmakefile\nsrc/Makefile.rs\n'
  expect silent_on_empty "" ''
  # WHICH paths a request touches, read by git from two trees. With rename detection on, a name-only diff lists only the
  # new name, so a script renamed away from .sh would be silent; and git quotes a non-ASCII name unless told not to.
  local fx t0 odd=$'crates/x/\xc3\xa9.sh' quoted=$'crates/x/a"\tb.sh'
  fx="$(mktemp -d)" || { echo "$PROG: mktemp failed" >&2; return 1; }
  git init -q "$fx"
  git -C "$fx" config diff.renames true
  git -C "$fx" config core.quotePath true
  mkdir -p "$fx/crates/x"
  printf 'echo gone\n' > "$fx/crates/x/gone.sh"
  printf 'echo moved\n' > "$fx/crates/x/moved.sh"
  printf 'echo odd\n' > "$fx/$odd"
  printf 'echo quoted\n' > "$fx/$quoted"
  git -C "$fx" add -A
  t0="$(git -C "$fx" write-tree)"
  touched() { # the plan of the index changes against the base tree; the index goes back after
    changed_paths "$fx" "$t0" "$(git -C "$fx" write-tree)" | plan | tr '\n' ','
    git -C "$fx" read-tree "$t0"
  }
  git -C "$fx" rm -q --cached crates/x/gone.sh
  check deleted_script "bashrs," "$(touched)"
  git -C "$fx" rm -q --cached "$odd"
  check deleted_script_with_non_ascii_name "bashrs," "$(touched)"
  git -C "$fx" mv crates/x/moved.sh crates/x/moved.txt
  check script_renamed_to_another_name "bashrs," "$(touched)"
  git -C "$fx" rm -q --cached "$quoted"
  check deleted_script_with_quote_and_tab_in_name "bashrs," "$(touched)"
  rm -rf "${fx:?}"
  # wiring: pr-light must call this script (a gate nobody calls is theatre)
  local wf="$ROOT/.github/workflows/ci.yml" n
  n="$(awk '/^  pr-light:/{j=1;next} /^  [a-z0-9-]+:$/{j=0} j && /pr_release_lanes_gate\.sh/{c++} END{print c+0}' "$wf")"
  if [ "$n" -ge 1 ]; then echo "  ok    wired_into_pr_light"; else echo "  BAD   wired_into_pr_light: no call in pr-light"; bad=$((bad + 1)); fi
  wfctx="$(grep -A3 'pr_release_lanes_gate\.sh' "$wf")"; if grep -q 'continue-on-error' <<<"$wfctx"; then echo "  BAD   no_continue_on_error"; bad=$((bad + 1)); else echo "  ok    no_continue_on_error"; fi
  # the bashrs verdict is check_bashrs_gate.sh's, never bashrs's raw exit, and the pinned bashrs is asserted first
  local raw_re='(^|[;&|(] *)(command +)?(bashrs|"?[$][{]?BASHRS[}]?"?) +lint' c
  for c in 'bashrs lint x' 'x && bashrs lint x' 'command bashrs lint x' '"$BASHRS" lint x' '$BASHRS lint x' '${BASHRS} lint x'; do
    if grep -Eq "$raw_re" <<<"$c"; then echo "  ok    raw_re_matches[$c]"; else echo "  BAD   raw_re_matches[$c]"; bad=$((bad + 1)); fi
  done
  for c in 'echo bashrs lint x' 'bashrs_lint x' 'x=bashrs lintel' 'bash scripts/check_bashrs_gate.sh --root r'; do
    if grep -Eq "$raw_re" <<<"$c"; then echo "  BAD   raw_re_ignores[$c]"; bad=$((bad + 1)); else echo "  ok    raw_re_ignores[$c]"; fi
  done
  self_nc="$(grep -Ev '^[[:space:]]*#|for c in' "$HERE/pr_release_lanes_gate.sh")"; if grep -Eq "$raw_re" <<<"$self_nc"; then echo "  BAD   no_raw_bashrs_exit: a bashrs lint call is back"; bad=$((bad + 1)); else echo "  ok    no_raw_bashrs_exit"; fi
  self_ne="$(grep -Ev '^[[:space:]]*(#|echo|printf)' "$HERE/pr_release_lanes_gate.sh")"; if grep -q 'scripts/check_bashrs_gate[.]sh --root "[$]ROOT"' <<<"$self_ne"; then echo "  ok    calls_check_bashrs_gate"; else echo "  BAD   calls_check_bashrs_gate: not called"; bad=$((bad + 1)); fi
  if grep -q 'changed_paths "[$]ROOT" "[$]base"[.][.][.]HEAD' <<<"$self_ne"; then echo "  ok    reads_paths_with_changed_paths"; else echo "  BAD   reads_paths_with_changed_paths: the diff is read another way"; bad=$((bad + 1)); fi
  n="$(awk '/^  pr-light:/{j=1;next} /^  [a-z0-9-]+:$/{j=0} j && /check_tool_versions\.sh/ && !t{t=NR} j && /pr_release_lanes_gate\.sh/ && !g{g=NR} END{print (t && g && t < g) ? 1 : 0}' "$wf")"
  if [ "$n" = 1 ]; then echo "  ok    pr_light_asserts_pinned_bashrs_before_gate"; else echo "  BAD   pr_light_asserts_pinned_bashrs_before_gate: no check_tool_versions.sh step before the gate"; bad=$((bad + 1)); fi
  echo "$PROG self-test: $bad broke"
  [ "$bad" = 0 ]
}

case "${1:-}" in
  --self-test) self_test; exit $? ;;
  --plan) plan; exit 0 ;;
esac

base="${1:-origin/main}"
cd "$ROOT"
steps="$(changed_paths "$ROOT" "$base"...HEAD | plan)" || { echo "$PROG: git diff $base...HEAD failed" >&2; exit 2; }
if [ -z "$steps" ]; then echo "$PROG: not triggered (no *.sh, *.bash, Makefile or tools.toml in the diff)"; exit 0; fi

rc=0
if grep -qx lanes <<<"$steps"; then
  bash scripts/release/release_lanes.sh --self-test || rc=1
  bash scripts/release/release_lanes.sh --mutants || rc=1
fi
if grep -qx bashrs <<<"$steps"; then
  # The release's own bashrs verdict (SEC/DET/IDEM gating, positive control, receipt count), never bashrs's raw exit
  # (0/1/2 are overloaded). Whole repo: the gate has no per-file mode. Its exit 2 (bashrs absent, silent control, receipt
  # mismatch) is an environment failure and stays 2: a gate that did not run is not a pass.
  grc=0
  bash scripts/check_bashrs_gate.sh --root "$ROOT" || grc=$?
  case "$grc" in
    0) ;;
    1) rc=1 ;;
    *) echo "$PROG: check_bashrs_gate.sh exited $grc (environment or vacuity, not a pass)" >&2; exit 2 ;;
  esac
fi
exit "$rc"
