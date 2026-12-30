#!/usr/bin/env bash
# ORDER 222 pr-fast, step 2 (inside the sovereign-ci container): lint, build and test what the plan owes.
#
#   bash scripts/ci/pr_fast_cargo.sh PLANDIR      (mode.txt and crates.txt from scripts/ci/pr_fast_plan.sh)
#
# ALL:  clippy --workspace --lib --bins -D warnings (without aprender-gpu, aprender-cuda-edge);
#       check --workspace --all-targets (compile-only: every lib, bin, test, example and bench target);
#       nextest --workspace --lib --bins (without aprender-gpu, aprender-cuda-edge; includes aprender-compute);
#       cargo test -p aprender --tests (root e2e), plus `cargo test -p aprender-core --test monorepo_invariants`
#       when `.github/workflows/` changed. A push to main also runs the integration tests of the touched
#       crates and their direct normal-dependency users (scripts/ci_test_tier.sh). A full-tier push (e.g. a
#       Cargo.lock change) runs only the integration targets listed in ci/explicit-test-commands.d.
# SOME: over the planned packages, clippy --lib --bins -D warnings; nextest --lib --bins (includes
#       aprender-compute; a selection with no unit test passes nextest); compile-only check of the examples
#       and benches (--all-targets when the plan has no bench list, or no lib or bin for clippy to
#       type-check); compile every test target (--tests --no-run); run the integration tests of the DIRECTLY changed packages; a direct apr-cli also runs the root e2e tests, as in ALL.
# NONE: nothing.
# ALL and SOME: the check runs BESIDE the steps after it. ALL reads it before the first test, SOME after
# the unit tests: where it stood in each.
# set -e and no pipes around cargo: the first non-zero exit is the script's. stdin is /dev/null for every cargo call.
set -euo pipefail
plan="${1:?usage: $0 PLANDIR}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
stats="$here/build_perf_stats.sh"; ranker="$here/../test-time-rank.sh"
tmp_marks=""; tmp_integ="$(mktemp)"; nx_emitted=0; integ_emitted=0
side_pid=""; brake_pid=""; check_args=(); side_log="$(mktemp)"
mem_pid=""; phase_file="$(mktemp)"; mem_log="$(mktemp)"; beside_flag="$(mktemp)"
memstat="${PR_FAST_MEMSTAT:-/sys/fs/cgroup/memory.stat}"
printf 'init\n' > "$phase_file"; printf '0\n' > "$beside_flag"
if [ -n "${BUILD_PERF_MARKS_FILE:-}" ]; then marks_file="$BUILD_PERF_MARKS_FILE"
else tmp_marks="$(mktemp)"; marks_file="$tmp_marks"; fi
emit_executed() { printf 'BUILD-PERF-002 executed-tests step=%s count=%s\n' "$1" "$2"; }
report_phase_mem() {
  printf 'BUILD-PERF-002 phase-anon-peak begin\n'
  if [ -s "$mem_log" ]; then
    awk '{
      p=$1; a=$2+0; f=$3+0; b=$4+0
      if (!(p in n)) order[++k]=p
      n[p]++; if (a>ap[p]) ap[p]=a; if (f>fp[p]) fp[p]=f; if (b>bm[p]) bm[p]=b
      tn++; if (a>oa) oa=a; if (f>of) of=f
    } END {
      for (i=1; i<=k; i++) { p=order[i]; printf "  %s: anon_peak=%.0f file_peak=%.0f samples=%d beside_max=%d\n", p, ap[p], fp[p], n[p], bm[p] }
      printf "  overall: anon_peak=%.0f file_peak=%.0f samples=%d\n", oa, of, tn
    }' "$mem_log"
  else
    printf '  not_measured (anon unavailable in %s)\n' "$memstat"
  fi
  printf 'BUILD-PERF-002 phase-anon-peak end\n'
}
report_stats() {
  local rc=$?
  if [ -n "$side_pid" ]; then   # an earlier step failed while the check ran beside: stop it, show what it said
    kill -TERM -- "-$side_pid" 2>/dev/null || kill -TERM "$side_pid" 2>/dev/null || true
    atomic_write "$beside_flag" 0
    echo "== output of the check so far (an earlier step failed)"; cat -- "$side_log" || true
  fi
  [ -z "$brake_pid" ] || { kill -TERM "$brake_pid" 2>/dev/null || true; wait "$brake_pid" 2>/dev/null || true; }
  [ -z "$mem_pid" ] || { kill -TERM "$mem_pid" 2>/dev/null || true; wait "$mem_pid" 2>/dev/null || true; }
  [ "$nx_emitted" -ne 0 ] || emit_executed nextest_run not_measured
  [ "$integ_emitted" -ne 0 ] || emit_executed integration_tests not_measured
  bash "$stats" report "$marks_file" || true
  report_phase_mem || true
  [ -z "${BUILD_PERF_REPORTED_FLAG:-}" ] || : > "$BUILD_PERF_REPORTED_FLAG" 2>/dev/null || true
  rm -f -- "$tmp_integ" "$side_log" "$phase_file" "$phase_file.tmp" "$mem_log" "$beside_flag" "$beside_flag.tmp" ${tmp_marks:+"$tmp_marks"}
  exit "$rc"
}
trap report_stats EXIT
# `docker run` does not inherit the runner's CI variable and workspace-test's job container has it. Without it
# aprender-orchestrate's test_find_apr_binary demands a host-installed `apr`.
export CI=true
# Cap Rayon's thread pool inside the cgroup-limited container: host nproc is 48 while
# pr-fast runs under --cpus 8 with NEXTEST_TEST_THREADS=8, so an unset RAYON_NUM_THREADS
# spawns 48 threads per test binary x 8 concurrent binaries (384 threads, 2,966s
# cpu.stat.throttled_usec measured in run 50669664409). Default to 2; honor caller override.
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-2}"
# The tests this script starts call jq (apr-cli's canary tests: without it they report an empty command surface). An image
# without it is refused here, by name, before any build.
jq --version > /dev/null 2>&1 || { echo "::error::no jq in this container, and the tests pr-fast runs call it; the pr-fast image must carry it" >&2; exit 1; }
[ -f "$plan/mode.txt" ] && [ -f "$plan/crates.txt" ] || { echo "::error::no plan in $plan" >&2; exit 1; }
IFS= read -r mode < "$plan/mode.txt"
# CI runs this script on a `cp -a` copy of the checkout (ci.yml). Every file of a copy looks changed to git until the
# index is refreshed, so each test that runs git reads the whole tree again. Refresh once, in that copy only: the index
# is named outright, and a `.git` file (a linked worktree) points into another repository and is left alone.
refresh_copy_index() {
  local copy="${PR_FAST_COPY_DIR:-/tmp/workspace}" top
  top="$(pwd -P)"
  if [ "$top" != "$copy" ] || [ ! -d .git ] || [ -L .git ] || [ -L .git/index ]; then
    echo "pr-fast: git index not refreshed: $top is not the copy $copy with its own .git folder"
  elif GIT_INDEX_FILE="$top/.git/index" git --git-dir="$top/.git" --work-tree="$top" update-index -q --refresh; then
    echo "pr-fast: git index of the copy refreshed"
  else
    echo "::warning::pr-fast: git could not refresh the index of the copy; the run goes on, and tests that run git take longer"
  fi
}
[ "$mode" = NONE ] || refresh_copy_index
atomic_write() { printf '%s\n' "$2" > "$1.tmp" 2>/dev/null && mv -f -- "$1.tmp" "$1" 2>/dev/null || true; }
run() { echo "== cargo $*"; cargo "$@" </dev/null; }
mark() {
  case "$1" in
    *_start) atomic_write "$phase_file" "${1%_start}"; mem_sample_once ;;
    *_end) mem_sample_once; atomic_write "$phase_file" idle ;;
  esac
  bash "$stats" mark "$1" "$marks_file"
}
run_phase() { local phase="$1"; shift; mark "${phase}_start"; run "$@"; mark "${phase}_end"; }
# Cap test-binary compile+link parallelism to fit a 16 GiB container: in measured ALL runs
# (51931950473, 51935993936), test_build peaked at 16.44-17.74 GiB anon under CARGO_BUILD_JOBS=8
# while clippy (<=5.85 GiB), nextest_run (<=5.85 GiB) and integration_tests (<=3.89 GiB) stayed
# well below 16 GiB. Honor PR_FAST_TEST_BUILD_JOBS (default 4, clamped <= CARGO_BUILD_JOBS).
test_build_jobs="${PR_FAST_TEST_BUILD_JOBS:-4}"
[[ "$test_build_jobs" =~ ^[1-9][0-9]{0,5}$ ]] || test_build_jobs=4
if [[ "${CARGO_BUILD_JOBS:-}" =~ ^[1-9][0-9]{0,5}$ ]] && [ "$test_build_jobs" -gt "$CARGO_BUILD_JOBS" ]; then
  test_build_jobs="$CARGO_BUILD_JOBS"
fi
run_phase_jobs() {
  local phase="$1" jobs="$2"; shift 2
  mark "${phase}_start"
  echo "== cargo (CARGO_BUILD_JOBS=$jobs) $*"
  CARGO_BUILD_JOBS="$jobs" cargo "$@" </dev/null
  mark "${phase}_end"
}
# The check is front-end work, and clippy plus the test build leave most of the container's processors idle. It has its
# own target dir (in one dir, cargo's build lock would line the two up again) and 4 jobs, so the build keeps the lead.
# THE BRAKE: keep combined anon memory under a 16 GiB container budget (~6 GiB headroom). clippy + check_beside peaked
# at 5.68-5.85 GiB, so 10 GB lets check_beside finish alongside clippy and stops it promptly if test_build pushes above.
side_limit="${PR_FAST_SIDE_LIMIT:-10000000000}"
[[ "$side_limit" =~ ^[1-9][0-9]{0,17}$ ]] || side_limit=10000000000
side_dir="${CARGO_TARGET_DIR:-target}/pr-fast-check"
anon_bytes() { awk '$1 == "anon" && $2 ~ /^[0-9]+$/ { print $2; exit }' "$memstat" 2>/dev/null || true; }
mem_sample_once() {
  local ph="" bs="0" pair=""
  [ -r "$memstat" ] || return 0
  pair="$(awk '$1=="anon"{a=$2} $1=="file"{f=$2} END{if(a~/^[0-9]+$/) printf "%s %s", a, (f~/^[0-9]+$/?f:0)}' "$memstat" 2>/dev/null || true)"
  [ -n "$pair" ] || return 0
  IFS= read -r ph < "$phase_file" 2>/dev/null || ph="init"
  IFS= read -r bs < "$beside_flag" 2>/dev/null || bs="0"
  printf '%s %s %s\n' "${ph:-init}" "$pair" "${bs:-0}" >> "$mem_log" 2>/dev/null || true
}
mem_sampler() {
  local parent="$1" secs="${PR_FAST_MEM_SAMPLE_SECS:-1}"
  [[ "$secs" =~ ^[1-9][0-9]*$ ]] || secs=1
  trap 'local jp; jp="$(jobs -p 2>/dev/null || true)"; [ -z "$jp" ] || { kill $jp 2>/dev/null || true; wait $jp 2>/dev/null || true; }; exit 0' TERM INT
  while kill -0 "$parent" 2>/dev/null; do
    mem_sample_once
    sleep "$secs" </dev/null >/dev/null 2>&1 &
    wait "$!" 2>/dev/null || true
  done
}
start_mem_sampler() {
  [ -z "$mem_pid" ] || return 0
  [ -n "$(anon_bytes)" ] || return 0
  mem_sample_once
  mem_sampler "$$" </dev/null >/dev/null 2>&1 &
  mem_pid=$!
}
brake() { # $1 the check's process group. A kill that hits nothing (before setsid has run) is tried again.
  local used said=0
  trap 'local jp; jp="$(jobs -p 2>/dev/null || true)"; [ -z "$jp" ] || { kill $jp 2>/dev/null || true; wait $jp 2>/dev/null || true; }; exit 0' TERM INT
  while kill -0 "$1" 2>/dev/null || kill -0 -- "-$1" 2>/dev/null; do
    if [ "$said" -eq 0 ] && [ -r "/proc/$1/status" ] && awk '$1=="State:"{z=($2=="Z"); exit} END{exit !z}' "/proc/$1/status" 2>/dev/null; then
      atomic_write "$beside_flag" 0
      break
    fi
    used="$(anon_bytes)"
    if [ "$said" -eq 0 ] && [ "${used:-0}" -gt "$side_limit" ]; then
      said=1; echo "brake: $used bytes of anonymous memory, the check beside is stopped"
      atomic_write "$beside_flag" 0
    fi
    [ "$said" -eq 0 ] || kill -TERM -- "-$1" 2>/dev/null || true   # again each time, until the group is gone
    sleep 1 </dev/null >/dev/null 2>&1 &
    wait "$!" 2>/dev/null || true
  done
  atomic_write "$beside_flag" 0
}
# Two cargo calls start in check_beside's callers. Where the pinned toolchain is missing both install it and collide (job
# 160045497563), so one call installs it first, before any other cargo call.
install_toolchain() {
  mark rustup_start; cargo --version </dev/null || { echo "::error::rustup could not install the toolchain of rust-toolchain.toml; nothing was compiled" >&2; exit 1; }; mark rustup_end
}
check_beside() {
  check_args=("$@")
  mark check_start
  [ -n "$(anon_bytes)" ] || { echo "no anon figure in $memstat: the check does not run beside"; return 0; }
  echo "== cargo check $* (runs beside the next steps; its output follows)"
  CARGO_TARGET_DIR="$side_dir" setsid cargo check "$@" --jobs 4 </dev/null > "$side_log" 2>&1 &
  side_pid=$!
  atomic_write "$beside_flag" 1
  brake "$side_pid" &
  brake_pid=$!
}
check_read() { # the check's output and exit code; a second call does nothing
  local rc=0 alone=1
  [ "${#check_args[@]}" -gt 0 ] || return 0
  if [ -n "$side_pid" ]; then
    wait "$side_pid" || rc=$?
    side_pid=""
    if [ -n "$brake_pid" ]; then kill -TERM "$brake_pid" 2>/dev/null || true; wait "$brake_pid" 2>/dev/null || true; brake_pid=""; fi
    atomic_write "$beside_flag" 0
    echo "== output of the check"; cat -- "$side_log"
    [ "$rc" -ge 128 ] || { [ "$rc" -ne 0 ] && grep -qE 'sccache: Compile(r killed| terminated) by signal 9|\(signal: 9, SIGKILL' "$side_log"; } || alone=0   # brake, or the kernel (cargo, or a compiler of it): no verdict yet
  fi
  if [ "$alone" -eq 1 ]; then rc=0; mark check_alone_start; CARGO_TARGET_DIR="$side_dir" run check "${check_args[@]}" || rc=$?; mark check_alone_end; fi
  check_args=()
  [ "$rc" -eq 0 ] || { echo "::error::cargo check failed (exit $rc)" >&2; exit "$rc"; }
  mark check_end
}
count_nextest_junit() {
  local j="$1" out cnt=""
  if [ -s "$j" ] && [ -f "$ranker" ] && out="$(bash "$ranker" "$j" 2>/dev/null)"; then
    cnt="$(awk -F': ' '/^executed_count: /{print $2; exit}' <<< "$out")"
    case "$cnt" in ''|*[!0-9]*) ;; *) printf '%s' "$cnt"; return 0 ;; esac
  fi
  printf 'not_measured'
}
count_cargo_test_log() {
  awk '{sub(/\r$/,"")} /^test result: (ok|FAILED)\. [0-9]+ passed; [0-9]+ failed(;|$)/{t+=$4+$6; s++} END{print (s>0 ? t : "not_measured")}' "$1"
}
run_nextest() {
  # nextest's store is <workspace>/target/nextest, even when CARGO_TARGET_DIR is set (only
  # build artifacts move). The script runs from the workspace root (ci.yml cd's to it), so
  # this path is where the JUnit report actually lands (#8495).
  local rc=0 j="target/nextest/ci/junit.xml"
  mark nextest_run_start; run "$@" || rc=$?
  [ "$rc" -ne 0 ] || mark nextest_run_end
  [ -z "${BUILD_PERF_MARKS_FILE:-}" ] || [ ! -s "$j" ] || cp -f -- "$j" "$(dirname -- "$BUILD_PERF_MARKS_FILE")/junit.xml" 2>/dev/null || true
  emit_executed nextest_run "$(count_nextest_junit "$j")"; nx_emitted=1; return "$rc"
}
run_integ_cmd() {
  local rc=0
  echo "== cargo $*"
  set +e; cargo "$@" </dev/null 2>&1 | tee -a "$tmp_integ"; rc=${PIPESTATUS[0]}; set -e
  return "$rc"
}
finish_integ() {
  local rc="$1" ran="$2" cnt=not_measured
  if [ "$rc" -eq 0 ]; then mark integration_tests_end; [ "$ran" -eq 0 ] || cnt="$(count_cargo_test_log "$tmp_integ")"; fi
  emit_executed integration_tests "$cnt"; integ_emitted=1; [ "$rc" -eq 0 ] || exit "$rc"
}
# strip_row RAW: REPLY = RAW without any trailing carriage returns (a CRLF file may end `\r\r\n` after an editor)
strip_row() { REPLY="$1"; while [ "${REPLY%$'\r'}" != "$REPLY" ]; do REPLY="${REPLY%$'\r'}"; done; }
# every field of every plan row is validated against a whitelist before any cargo call; anything else fails closed
plan_fail() { echo "::error::$plan/$1 line $2: $3" >&2; exit 1; }
name_ok() { [[ "$1" =~ ^[A-Za-z0-9_][A-Za-z0-9_-]*$ ]]; }              # a cargo package or target name; never a leading `-` (a flag)
kinds_ok() { [[ "$1" =~ ^(lib|bin|test)(,(lib|bin|test))*$ ]]; }        # comma-joined, no empty token, no CR
# Set check_targets to the examples and every bench of benches.txt that --all-targets would compile. A bench whose
# required-features are off is skipped by --all-targets and refused by --bench <name>, so cargo is asked which features
# the planned set has on (defaults and unification included). When it does not say, or when a name is on in one crate
# and off in another, check_targets stays --all-targets.
bench_targets() {
  local raw lineno=0 c b need extra f names=() rows=() on
  local -A feats=() on_n=() off_n=()
  while IFS= read -r raw || [ -n "$raw" ]; do
    lineno=$((lineno + 1))
    strip_row "$raw"
    [ -n "$REPLY" ] || continue
    read -r c b need extra <<< "$REPLY" || true
    name_ok "$c" || plan_fail benches.txt "$lineno" "bad package name '$c'"
    name_ok "$b" || plan_fail benches.txt "$lineno" "bad bench name '$b'"
    [ -z "$extra" ] || plan_fail benches.txt "$lineno" "extra field '$extra'"
    rows+=("$c $b $need")
  done < "$plan/benches.txt"
  if grep -qE '^[^ ]+ [^ ]+ [^ ]' "$plan/benches.txt"; then
    raw="$(cargo tree "${all[@]}" --locked --depth 0 --prefix none -f '{p}|{f}' </dev/null)" || return 0
    while IFS='|' read -r c f; do [ -z "$c" ] || feats["${c%% *}"]=",$f,"; done <<< "$raw"
  fi
  for raw in ${rows[@]+"${rows[@]}"}; do
    read -r c b need <<< "$raw" || true
    on=1
    if [ -n "$need" ]; then
      [ -n "${feats[$c]+x}" ] || return 0
      for f in ${need//,/ }; do
        # "dep/feature" is not in cargo's list for the package
        case "$f" in */*) return 0 ;; esac
        case "${feats[$c]}" in *",$f,"*) ;; *) on=0 ;; esac
      done
    fi
    if [ "$on" = 1 ]; then [ -n "${on_n[$b]+x}" ] || names+=(--bench "$b"); on_n[$b]=1; else off_n[$b]=1; fi
  done
  for b in "${!off_n[@]}"; do [ -z "${on_n[$b]+x}" ] || return 0; done
  check_targets=(--examples ${names[@]+"${names[@]}"})
}
gpu=(--exclude aprender-gpu --exclude aprender-cuda-edge)
case "$mode" in
  NONE) echo "pr-fast cargo: nothing to compile" ;;
  ALL)
    install_toolchain
    start_mem_sampler
    check_beside --workspace "${gpu[@]}" --all-targets --locked
    run_phase clippy clippy --workspace "${gpu[@]}" --lib --bins --locked -- -D warnings
    run_phase_jobs test_build "$test_build_jobs" test --workspace "${gpu[@]}" --lib --bins --locked --no-run   # what nextest runs next, built meanwhile
    check_read
    run_nextest nextest run --profile ci --workspace "${gpu[@]}" --lib --bins --locked
    mark integration_tests_start; integ_rc=0
    run_integ_cmd test -p aprender --tests --locked || integ_rc=$?
    if [ "$integ_rc" -eq 0 ] && [ -s "$plan/changed.txt" ] && grep -qE '^\.github/workflows/' "$plan/changed.txt"; then
      run_integ_cmd test -p aprender-core --test monorepo_invariants --locked || integ_rc=$?
    fi
    finish_integ "$integ_rc" 1
    ;;
  SOME)
    all=() integ=()
    lib=0 bin=0 e2e=0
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
      if [ "$role" = direct ]; then case ",$kinds," in *,test,*) integ+=("$c") ;; esac; fi
      # the root e2e tests start the built `apr`, so a changed apr-cli owes them. The planner cannot list them:
      # tests.txt drops every target with required-features.
      if [ "$c $role" = "apr-cli direct" ]; then e2e=1; fi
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
    targets=()
    [ "$lib" = 0 ] || targets+=(--lib)
    [ "$bin" = 0 ] || targets+=(--bins)
    install_toolchain
    start_mem_sampler
    # Type-check what no other phase compiles: the examples and the benches. clippy below type-checks every lib and
    # bin, nextest builds their unit tests, and integration_build compiles every test target, all for this same
    # package set, so --all-targets checked those a second time. The plan names the benches (--benches would pull every
    # lib and bin back in, in test mode); without that list, or when clippy will not run, check everything.
    check_targets=(--all-targets)
    if [ -f "$plan/benches.txt" ] && [ "${#targets[@]}" -ne 0 ]; then bench_targets; fi
    check_beside "${all[@]}" "${check_targets[@]}" --locked
    if [ "${#targets[@]}" -ne 0 ]; then
      run_phase clippy clippy "${all[@]}" "${targets[@]}" --locked -- -D warnings
      # BUILD-PERF-002 (BP-36): nextest names the SAME package set and target flags as every other compile call
      # (aprender-compute included, no filter and no separate compute call). A different -p set is a different
      # feature unification, so nextest used to rebuild the test profile (measured, run 48496575166).
      run_phase_jobs test_build "$test_build_jobs" test "${all[@]}" "${targets[@]}" --locked --no-run
      run_nextest nextest run --profile ci "${all[@]}" "${targets[@]}" --locked --no-tests=pass
    fi
    check_read   # where the check stood in a partial plan: after the unit tests (ALL reads it before them)
    CARGO_BUILD_JOBS="$test_build_jobs" run_phase integration_build test "${all[@]}" --tests --no-run --locked
    # The plan's list (targets WITHOUT required-features; `--test '*'` also matches gated targets, which cargo refuses
    # while their features are off). Per crate, ONE cargo call holds every listed target as --test <name>; a crate with
    # none gets a skip line, never a silent pass. A missing list is an error.
    if [ "${#integ[@]}" -gt 0 ] && [ ! -f "$plan/tests.txt" ]; then echo "::error::no test list in $plan" >&2; exit 1; fi
    # every tests.txt row is consumed exactly once or the run fails: a row whose package is not a planned direct+test
    # crate is never handed to a call, and would otherwise be dropped in silence
    tused=()
    if [ "${#integ[@]}" -gt 0 ] || [ "$e2e" = 1 ]; then
      mark integration_tests_start; integ_rc=0; integ_ran=0
      for c in "${integ[@]}"; do
        targs=(); for i in "${!tests_c[@]}"; do if [ "${tests_c[$i]}" = "$c" ]; then targs+=(--test "${tests_t[$i]}"); tused[$i]=1; fi; done
        if [ "${#targs[@]}" -eq 0 ]; then echo "skip $c: every test target needs features that are off"
        else integ_ran=1; run_integ_cmd test -p "$c" "${targs[@]}" --locked || { integ_rc=$?; break; }; fi
      done
      if [ "$e2e" = 1 ] && [ "$integ_rc" -eq 0 ]; then integ_ran=1; run_integ_cmd test -p aprender --tests --locked || integ_rc=$?; fi
      finish_integ "$integ_rc" "$integ_ran"
    fi
    for i in "${!tests_c[@]}"; do
      [ -n "${tused[$i]+x}" ] || plan_fail tests.txt "${tests_l[$i]}" "package '${tests_c[$i]}' is not a planned direct crate with a test target; its row '${tests_t[$i]}' would be dropped"
    done
    ;;
  *) echo "::error::unknown plan mode '$mode'" >&2; exit 1 ;;
esac
echo "pr-fast cargo: $mode done"
