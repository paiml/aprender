#!/usr/bin/env bash
# ORDER 222 pr-fast, step 2 (inside the sovereign-ci container): lint, build and test what the plan owes.
#
#   bash scripts/ci/pr_fast_cargo.sh PLANDIR      (mode.txt and crates.txt from scripts/ci/pr_fast_plan.sh)
#
# ALL:  clippy --workspace --lib --bins -D warnings (without aprender-gpu, aprender-cuda-edge);
#       check --workspace --all-targets (compile-only: every lib, bin, test, example and bench target);
#       nextest --workspace --lib --bins (also without aprender-compute); cargo test -p aprender-compute --lib;
#       cargo test -p aprender --tests (root e2e). Other integration tests run on push to main and nightly.
# SOME: over the planned packages, clippy --lib --bins -D warnings; nextest --lib --bins (aprender-compute:
#       cargo test --lib; a selection with no unit test passes nextest); compile-only check --all-targets
#       (every target, examples and benches included); compile every test target (--tests --no-run); run the
#       integration tests of the DIRECTLY changed packages.
# NONE: nothing.
# set -e and no pipes around cargo: the first non-zero exit is the script's. stdin is /dev/null for every cargo call.
set -euo pipefail
plan="${1:?usage: $0 PLANDIR}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
stats="$here/build_perf_stats.sh"
tmp_marks=""
if [ -n "${BUILD_PERF_MARKS_FILE:-}" ]; then
  marks_file="$BUILD_PERF_MARKS_FILE"
else
  tmp_marks="$(mktemp)"
  marks_file="$tmp_marks"
fi
report_stats() {
  local rc=$?
  bash "$stats" report "$marks_file" || true
  if [ -n "${BUILD_PERF_REPORTED_FLAG:-}" ]; then
    : > "$BUILD_PERF_REPORTED_FLAG" 2>/dev/null || true
  fi
  if [ -n "$tmp_marks" ]; then
    rm -f -- "$tmp_marks"
  fi
  exit "$rc"
}
trap report_stats EXIT
# `docker run` does not inherit the runner's CI variable and workspace-test's job container has it. Without it
# aprender-orchestrate's test_find_apr_binary demands a host-installed `apr`.
export CI=true
[ -f "$plan/mode.txt" ] && [ -f "$plan/crates.txt" ] || { echo "::error::no plan in $plan" >&2; exit 1; }
IFS= read -r mode < "$plan/mode.txt"
run() { echo "== cargo $*"; cargo "$@" </dev/null; }
mark() { bash "$stats" mark "$1" "$marks_file"; }
run_phase() { local phase="$1"; shift; mark "${phase}_start"; run "$@"; mark "${phase}_end"; }
# strip_row RAW: REPLY = RAW without any trailing carriage returns (a CRLF file may end `\r\r\n` after an editor)
strip_row() { REPLY="$1"; while [ "${REPLY%$'\r'}" != "$REPLY" ]; do REPLY="${REPLY%$'\r'}"; done; }
# every field of every plan row is validated against a whitelist before any cargo call; anything else fails closed
plan_fail() { echo "::error::$plan/$1 line $2: $3" >&2; exit 1; }
name_ok() { [[ "$1" =~ ^[A-Za-z0-9_][A-Za-z0-9_-]*$ ]]; }              # a cargo package or target name; never a leading `-` (a flag)
kinds_ok() { [[ "$1" =~ ^(lib|bin|test)(,(lib|bin|test))*$ ]]; }        # comma-joined, no empty token, no CR
gpu=(--exclude aprender-gpu --exclude aprender-cuda-edge)
case "$mode" in
  NONE) echo "pr-fast cargo: nothing to compile" ;;
  ALL)
    run_phase clippy clippy --workspace "${gpu[@]}" --lib --bins --locked -- -D warnings
    run_phase check check --workspace "${gpu[@]}" --all-targets --locked
    run_phase nextest_run nextest run --profile ci --workspace "${gpu[@]}" --exclude aprender-compute --lib --bins --locked
    run_phase compute_test test -p aprender-compute --lib --locked
    run_phase integration_tests test -p aprender --tests --locked
    ;;
  SOME)
    all=() unit=() integ=()
    lib=0 bin=0 ulib=0 ubin=0 compute=0 clib=0 cbin=0
    # every row counts: `|| [ -n "$raw" ]` keeps an unterminated last line; strip_row drops every trailing \r; every
    # field is checked (plan_fail names file and line). Format: "<package> direct|dep <lib,bin,test>", planner-written.
    lineno=0
    declare -A seen_c=()
    while IFS= read -r raw || [ -n "$raw" ]; do
      lineno=$((lineno + 1))
      strip_row "$raw"
      [ -n "$REPLY" ] || continue   # a blank line holds no row (the planner never writes one)
      read -r c role kinds extra <<< "$REPLY" || true
      name_ok "$c" || plan_fail crates.txt "$lineno" "bad package name '$c'"
      [ -z "${seen_c[$c]+x}" ] || plan_fail crates.txt "$lineno" "duplicate package '$c' (it would be compiled twice)"
      seen_c[$c]=1
      case "$role" in direct|dep) ;; *) plan_fail crates.txt "$lineno" "unknown role '$role'" ;; esac
      kinds_ok "$kinds" || plan_fail crates.txt "$lineno" "kinds '$kinds' are not comma-joined lib|bin|test"
      [ -z "$extra" ] || plan_fail crates.txt "$lineno" "extra field '$extra' (kinds are one comma-joined field)"
      all+=(-p "$c")
      case ",$kinds," in *,lib,*) lib=1 ;; esac
      case ",$kinds," in *,bin,*) bin=1 ;; esac
      if [ "$c" = aprender-compute ]; then
        # its unit targets run in the compute call below, each only when the row lists it
        compute=1
        case ",$kinds," in *,lib,*) clib=1 ;; esac
        case ",$kinds," in *,bin,*) cbin=1 ;; esac
      else
        unit+=(-p "$c")
        case ",$kinds," in *,lib,*) ulib=1 ;; esac
        case ",$kinds," in *,bin,*) ubin=1 ;; esac
      fi
      if [ "$role" = direct ]; then case ",$kinds," in *,test,*) integ+=("$c") ;; esac; fi
    done < "$plan/crates.txt"
    [ "${#all[@]}" -gt 0 ] || { echo "::error::mode SOME with no package" >&2; exit 1; }
    # tests.txt is read once, whole, before any cargo call: every row is "<package> <test>" and is validated even when
    # no crate needs an integration test
    tests_c=() tests_t=() tests_l=()
    if [ -e "$plan/tests.txt" ]; then
      lineno=0
      declare -A seen_t=()
      while IFS= read -r raw || [ -n "$raw" ]; do
        lineno=$((lineno + 1))
        strip_row "$raw"
        [ -n "$REPLY" ] || continue   # a blank line holds no row
        read -r pc tn extra <<< "$REPLY" || true
        name_ok "$pc" || plan_fail tests.txt "$lineno" "bad package name '$pc'"
        name_ok "$tn" || plan_fail tests.txt "$lineno" "bad test name '$tn'"
        [ -z "$extra" ] || plan_fail tests.txt "$lineno" "extra field '$extra'"
        [ -z "${seen_t[$pc $tn]+x}" ] || plan_fail tests.txt "$lineno" "duplicate test '$tn' of '$pc' (it would run twice)"
        seen_t[$pc $tn]=1
        tests_c+=("$pc") tests_t+=("$tn") tests_l+=("$lineno")
      done < "$plan/tests.txt"
    fi
    targets=() utargets=()
    [ "$lib" = 0 ] || targets+=(--lib)
    [ "$bin" = 0 ] || targets+=(--bins)
    [ "$ulib" = 0 ] || utargets+=(--lib)
    [ "$ubin" = 0 ] || utargets+=(--bins)
    [ "${#targets[@]}" -eq 0 ] || run_phase clippy clippy "${all[@]}" "${targets[@]}" --locked -- -D warnings
    # BUILD-PERF-002: nextest names the SAME package set as every other compile call (aprender-compute included) and
    # filters aprender-compute's tests out, which its own call below runs. A different -p set is a different feature
    # unification, so nextest used to rebuild the test profile that the next call had just built (measured, run 48496575166).
    nx=()
    [ "$compute" = 0 ] || nx=(-E 'not package(aprender-compute)')
    [ "${#utargets[@]}" -eq 0 ] || run_phase nextest_run nextest run --profile ci "${all[@]}" "${utargets[@]}" ${nx[@]+"${nx[@]}"} --locked --no-tests=pass
    ctargs=()
    [ "$clib" = 0 ] || ctargs+=(--lib)
    [ "$cbin" = 0 ] || ctargs+=(--bins)
    [ "${#ctargs[@]}" -eq 0 ] || run_phase compute_test test -p aprender-compute "${ctargs[@]}" --locked
    run_phase check check "${all[@]}" --all-targets --locked
    run_phase integration_build test "${all[@]}" --tests --no-run --locked
    # The plan's list (targets WITHOUT required-features; `--test '*'` also matches gated targets, which cargo refuses
    # while their features are off). Per crate, ONE cargo call holds every listed target as --test <name>; a crate with
    # none gets a skip line, never a silent pass. A missing list is an error.
    if [ "${#integ[@]}" -gt 0 ] && [ ! -f "$plan/tests.txt" ]; then echo "::error::no test list in $plan" >&2; exit 1; fi
    # every tests.txt row is consumed exactly once or the run fails: a row whose package is not a planned direct+test
    # crate is never handed to a call, and would otherwise be dropped in silence
    tused=()
    if [ "${#integ[@]}" -gt 0 ]; then
      mark integration_tests_start
      for c in "${integ[@]}"; do
        targs=()
        for i in "${!tests_c[@]}"; do
          if [ "${tests_c[$i]}" = "$c" ]; then targs+=(--test "${tests_t[$i]}"); tused[$i]=1; fi
        done
        if [ "${#targs[@]}" -eq 0 ]; then echo "skip $c: every test target needs features that are off"; else run test -p "$c" "${targs[@]}" --locked; fi
      done
      mark integration_tests_end
    fi
    for i in "${!tests_c[@]}"; do
      [ -n "${tused[$i]+x}" ] || plan_fail tests.txt "${tests_l[$i]}" "package '${tests_c[$i]}' is not a planned direct crate with a test target; its row '${tests_t[$i]}' would be dropped"
    done
    ;;
  *) echo "::error::unknown plan mode '$mode'" >&2; exit 1 ;;
esac
echo "pr-fast cargo: $mode done"
