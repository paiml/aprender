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
# `docker run` does not inherit the runner's CI variable and workspace-test's job container has it. Without it
# aprender-orchestrate's test_find_apr_binary demands a host-installed `apr`.
export CI=true
[ -f "$plan/mode.txt" ] && [ -f "$plan/crates.txt" ] || { echo "::error::no plan in $plan" >&2; exit 1; }
IFS= read -r mode < "$plan/mode.txt"
run() { echo "== cargo $*"; cargo "$@" </dev/null; }
# strip_row RAW: REPLY = RAW without any trailing carriage returns (a CRLF file may end `\r\r\n` after an editor)
strip_row() { REPLY="$1"; while [ "${REPLY%$'\r'}" != "$REPLY" ]; do REPLY="${REPLY%$'\r'}"; done; }
gpu=(--exclude aprender-gpu --exclude aprender-cuda-edge)
case "$mode" in
  NONE) echo "pr-fast cargo: nothing to compile" ;;
  ALL)
    run clippy --workspace "${gpu[@]}" --lib --bins --locked -- -D warnings
    run check --workspace "${gpu[@]}" --all-targets --locked
    run nextest run --profile ci --workspace "${gpu[@]}" --exclude aprender-compute --lib --bins --locked
    run test -p aprender-compute --lib --locked
    run test -p aprender --tests --locked
    ;;
  SOME)
    all=() unit=() integ=()
    lib=0 bin=0 ulib=0 ubin=0 compute=0
    # every row counts: `|| [ -n "$raw" ]` keeps an unterminated last line; strip_row drops every trailing \r. A row
    # this loop cannot read (unknown role, no kinds) fails closed with its file and line, never a silent drop.
    lineno=0
    while IFS= read -r raw || [ -n "$raw" ]; do
      lineno=$((lineno + 1))
      strip_row "$raw"
      read -r c role kinds <<< "$REPLY" || true
      [ -n "$c" ] || continue
      case "$role" in direct|dep) ;; *) echo "::error::$plan/crates.txt line $lineno: unknown role '$role'" >&2; exit 1 ;; esac
      [ -n "$kinds" ] || { echo "::error::$plan/crates.txt line $lineno: no kinds for $c" >&2; exit 1; }
      all+=(-p "$c")
      case ",$kinds," in *,lib,*) lib=1 ;; esac
      case ",$kinds," in *,bin,*) bin=1 ;; esac
      if [ "$c" = aprender-compute ]; then
        compute=1
      else
        unit+=(-p "$c")
        case ",$kinds," in *,lib,*) ulib=1 ;; esac
        case ",$kinds," in *,bin,*) ubin=1 ;; esac
      fi
      if [ "$role" = direct ]; then case ",$kinds," in *,test,*) integ+=("$c") ;; esac; fi
    done < "$plan/crates.txt"
    [ "${#all[@]}" -gt 0 ] || { echo "::error::mode SOME with no package" >&2; exit 1; }
    targets=() utargets=()
    [ "$lib" = 0 ] || targets+=(--lib)
    [ "$bin" = 0 ] || targets+=(--bins)
    [ "$ulib" = 0 ] || utargets+=(--lib)
    [ "$ubin" = 0 ] || utargets+=(--bins)
    [ "${#targets[@]}" -eq 0 ] || run clippy "${all[@]}" "${targets[@]}" --locked -- -D warnings
    # BUILD-PERF-002: nextest names the SAME package set as every other compile call (aprender-compute included) and
    # filters aprender-compute's tests out, which its own call below runs. A different -p set is a different feature
    # unification, so nextest used to rebuild the test profile that the next call had just built (measured, run 48496575166).
    nx=()
    [ "$compute" = 0 ] || nx=(-E 'not package(aprender-compute)')
    [ "${#utargets[@]}" -eq 0 ] || run nextest run --profile ci "${all[@]}" "${utargets[@]}" ${nx[@]+"${nx[@]}"} --locked --no-tests=pass
    [ "$compute" = 0 ] || run test -p aprender-compute --lib --locked
    run check "${all[@]}" --all-targets --locked
    run test "${all[@]}" --tests --no-run --locked
    # The plan's list (targets WITHOUT required-features; `--test '*'` also matches gated targets, which cargo refuses
    # while their features are off). Per crate, ONE cargo call holds every listed target as --test <name>; a crate with
    # none gets a skip line, never a silent pass. A missing list is an error.
    if [ "${#integ[@]}" -gt 0 ] && [ ! -f "$plan/tests.txt" ]; then echo "::error::no test list in $plan" >&2; exit 1; fi
    for c in "${integ[@]+"${integ[@]}"}"; do
      targs=()
      lineno=0
      while IFS= read -r raw || [ -n "$raw" ]; do
        lineno=$((lineno + 1))
        strip_row "$raw"
        read -r pc tn <<< "$REPLY" || true
        [ -n "$pc" ] || continue
        [ -n "$tn" ] || { echo "::error::$plan/tests.txt line $lineno: no test name for $pc" >&2; exit 1; }
        if [ "$pc" = "$c" ]; then targs+=(--test "$tn"); fi
      done < "$plan/tests.txt"
      if [ "${#targs[@]}" -eq 0 ]; then echo "skip $c: every test target needs features that are off"; else run test -p "$c" "${targs[@]}" --locked; fi
    done
    ;;
  *) echo "::error::unknown plan mode '$mode'" >&2; exit 1 ;;
esac
echo "pr-fast cargo: $mode done"
