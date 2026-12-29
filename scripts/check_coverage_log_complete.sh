#!/usr/bin/env bash
# scripts/check_coverage_log_complete.sh -- refuse a coverage verdict when a test binary was KILLED.
#
# `make coverage` runs the llvm-cov test phase with --ignore-run-fail so one failing TEST cannot
# blank the number (#3839). But --ignore-run-fail also swallows a test BINARY that died by
# signal, and llvm-cov writes a binary's profile only when it exits: a killed binary's crate
# is then (mostly) absent from lcov.info, and the recipe used to print that partial total as a
# verdict. Measured on coverage-nightly run 35868368976 (yoga, 2026-09-23): earlyoom SIGTERMed
# `realizar` (aprender-serve --lib, VmRSS 25.7 GB of 28 GB) after 15,950 of 16,022 tests, and
# the job reported "76% ... REGRESSION" -- a number with the largest crate missing.
#
# Usage:  check_coverage_log_complete.sh <cargo-llvm-cov test log>   exit 0 complete, 1 killed
#         check_coverage_log_complete.sh --self-test                  the case table below
# A sourced-library-free, option-setting script: it is executed, never sourced.
set -euo pipefail

# The build tool prints this for a test binary that did not exit normally; `(signal: N, ...)` is the
# killed case. A plain failing test exits with a status (`exit status: 101`), not a signal.
KILLED_RE="process didn't exit successfully: .*\(signal: [0-9]+"

check() {
  local log=$1
  if [ ! -r "$log" ]; then
    echo "check_coverage_log_complete: cannot read $log" >&2
    return 2
  fi
  local killed
  killed=$(grep -aE "$KILLED_RE" "$log" | sed -E 's/.*deps\/([^ `]+).*(\(signal: [^)]*\)).*/\1 \2/' || true)
  if [ -n "$killed" ]; then
    echo "coverage DID NOT MEASURE: test binary(ies) were KILLED by a signal, so their crates' profiles"
    echo "are missing from lcov.info and any total would be partial. No coverage verdict."
    printf '   %s\n' "$killed"
    return 1
  fi
  return 0
}

self_test() {
  local dir rc fails=0
  dir=$(mktemp -d)
  trap 'rm -rf "${dir:?}"' RETURN
  # must_flag: the measured SIGTERM line (run 35868368976), and a SIGKILL variant
  printf '%s\n' "warning: process didn't exit successfully: \`/w/target/llvm-cov-target/debug/deps/realizar-5fd3723e2da2d1b3 --exact --skip 'x'\` (signal: 15, SIGTERM: termination signal)" > "$dir/sigterm.log"
  printf '%s\n' "error: process didn't exit successfully: \`/w/target/llvm-cov-target/debug/deps/probador-c099 --exact\` (signal: 9, SIGKILL: kill)" > "$dir/sigkill.log"
  # must_pass: an ordinary failing test (exit status, no signal) and a clean log
  printf '%s\n' "warning: process didn't exit successfully: \`/w/target/llvm-cov-target/debug/deps/probador-c099 --exact\` (exit status: 101)" > "$dir/exit101.log"
  printf '%s\n' "test result: ok. 405 passed; 0 failed" > "$dir/clean.log"
  # a test may print a NUL byte: grep then calls the log binary and prints no line unless told -a
  { printf 'test a \0 b\n'; cat "$dir/sigterm.log"; } > "$dir/nul.log"
  for c in sigterm sigkill nul; do
    rc=0; check "$dir/$c.log" > /dev/null || rc=$?
    [ "$rc" -eq 1 ] || { echo "SELF-TEST FAIL: $c must be flagged (rc=$rc)"; fails=$((fails + 1)); }
  done
  for c in exit101 clean; do
    rc=0; check "$dir/$c.log" > /dev/null || rc=$?
    [ "$rc" -eq 0 ] || { echo "SELF-TEST FAIL: $c must pass (rc=$rc)"; fails=$((fails + 1)); }
  done
  recipe_test "$dir" || fails=$((fails + 1))
  if [ "$fails" -eq 0 ]; then echo "check_coverage_log_complete self-test: 5/5 lines and 5/5 runs of the recipe OK"; return 0; fi
  return 1
}

# recipe_test <dir>: the REAL `make coverage` of this tree, with a stand-in for `cargo` that kills one part.
# The run must be red, name the killed program and start no part after it.
recipe_test() {
  local root d=$1/run bad=0 got rc want kill name all ran
  root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
  mkdir -p "$d/bin" && ln -s "$root/scripts" "$d/scripts" && ln -s "$root/Makefile" "$d/Makefile"
  # Every entry of coverage-solo.txt must be a listed test; two more modules make two shards.
  { sed -e '/^#/d' -e '/^[[:space:]]*$/d' "$root/scripts/coverage-solo.txt"
    awk 'BEGIN { for (i = 0; i < 1000; i++) printf "one::t%d\ntwo::t%d\n", i, i }'; } | sed 's/$/: test/' > "$d/list"
  cat > "$d/bin/cargo" <<'STUB'
#!/usr/bin/env bash
case " $* " in
  *" show-env "*) ;;
  *" --list "*) cat list ;;
  *" report "*) while [ $# -gt 0 ]; do [ "$1" = --output-path ] && printf 'LF:100\nLH:95\n' > "$2"; shift; done ;;
  *" --no-report "*)
    n=$(($(cat parts) + 1)); echo "$n" > parts
    if [ "$n" = "$KILL" ]; then
      echo "warning: process didn't exit successfully: \`/w/deps/part$n-5fd3 --exact\` (signal: 15, SIGTERM: termination signal)"
    else echo "test result: ok. 1 passed; 0 failed"; fi ;;
esac
STUB
  cp "$d/bin/cargo" "$d/bin/cargo-llvm-cov"; chmod +x "$d/bin/cargo" "$d/bin/cargo-llvm-cov"
  # run <number of the part to kill, 0 for none> -> the recipe's output, its exit code and the parts started
  run() {
    echo 0 > "$d/parts"; rm -rf "${d:?}/target"
    rc=0; got=$(cd "$d" && env -u MAKEFLAGS -u MAKELEVEL KILL="$1" CARGO_HOME="$d" PATH="$d/bin:$PATH" make coverage COV_TARGET_DIR= 2>&1) || rc=$?
  }
  run 0; all=$(cat "$d/parts")
  if [ "$rc" -ne 0 ] || ! grep -q '^TOTAL: 95/100' <<< "$got" || [ "$all" -lt 4 ]; then
    echo "SELF-TEST FAIL: a run without a kill must give its number (rc=$rc, $all parts): $(tail -n 3 <<< "$got")"; return 1
  fi
  # the workspace part, the first test on its own, the first module group, the last one
  for kill in "1 workspace" "2 solo" "$((all - 1)) group" "$all last"; do
    read -r want name <<< "$kill"; run "$want"; read -r ran < "$d/parts"
    if [ "$rc" -eq 0 ] || [ "$ran" != "$want" ] || grep -q '^TOTAL' <<< "$got" || ! grep -q "part$want-5fd3 (signal: 15" <<< "$got"; then
      echo "SELF-TEST FAIL: $name part $want of $all killed: want red, named, nothing after it; got rc=$rc, $ran parts, $(grep '^TOTAL' <<< "$got" || echo 'no total')"; bad=1
    fi
  done
  return "$bad"
}

case "${1:-}" in
  --help|-h) echo "usage: $0 <cargo-llvm-cov test log> | --self-test   (no args: run the self-test case table)" ;;
  --self-test) self_test ;;
  # No log to judge (guard_tree.sh dispatches every check_*.sh with no argument): the
  # honest check is the case table, not a vacuous pass. make coverage passes the log.
  "") self_test ;;
  *) check "$1" ;;
esac
