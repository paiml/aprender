#!/usr/bin/env bash
# Hermetic offline tests for scripts/ci/build_perf_stats.sh (BUILD-PERF-002 / #8483).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUT="$HERE/build_perf_stats.sh"
TD="$(mktemp -d "${TMPDIR:-/tmp}/build-perf-stats-test.XXXXXX")"
trap 'rm -rf -- "${TD:?}"' EXIT

fail=0
check() {
  local name="$1"; shift
  if "$@"; then printf 'ok   %s\n' "$name"
  else printf 'FAIL %s\n' "$name" >&2; fail=1; fi
}

REQUIRED=("BUILD-PERF-002 begin" "BUILD-PERF-002 end" "sccache" "usage_usec" "throttled_usec" "memory.peak" "nproc" "linker" "clippy_start")
assert_all_fields() {
  local file="$1" tok
  for tok in "${REQUIRED[@]}"; do grep -qF -- "$tok" "$file" || return 1; done
  awk '/^BUILD-PERF-002 begin$/{b=NR} /^BUILD-PERF-002 end$/{e=NR} END{exit !(b>0 && e>b)}' "$file"
}

CG="$TD/cgroup"; BIN="$TD/bin"; MARKS="$TD/marks.txt"
mkdir -p "$CG" "$BIN"
printf 'usage_usec 123456\nthrottled_usec 789\n' > "$CG/cpu.stat"
printf '987654321\n' > "$CG/memory.peak"
printf '#!/usr/bin/env bash\nprintf "Compile requests\\t10\\nCache hits\\t8\\n"\n' > "$BIN/sccache"
printf '#!/usr/bin/env bash\nexit 0\n' > "$BIN/ld.lld"
chmod +x "$BIN/sccache" "$BIN/ld.lld"

rc=0
BUILD_PERF_MARKS_FILE="$MARKS" bash "$SUT" mark clippy_start || rc=$?
check "mark clippy_start exits 0" test "$rc" -eq 0
BUILD_PERF_MARKS_FILE="$MARKS" bash "$SUT" mark clippy_end || rc=$?
check "mark clippy_end exits 0" test "$rc" -eq 0
check "mark line has UTC timestamp" grep -qE '^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z clippy_start$' "$MARKS"

PATH="$BIN:$PATH" CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="" RUSTFLAGS="-C linker=ld.lld" \
  BUILD_PERF_CGROUP_DIR="$CG" BUILD_PERF_MARKS_FILE="$MARKS" bash "$SUT" report > "$TD/good.txt" || rc=$?
check "happy report exits 0" test "$rc" -eq 0
check "happy report has all required fields" assert_all_fields "$TD/good.txt"
check "happy report usage_usec" grep -qF 'cpu.stat.usage_usec: 123456' "$TD/good.txt"
check "happy report throttled_usec" grep -qF 'cpu.stat.throttled_usec: 789' "$TD/good.txt"
check "happy report memory.peak" grep -qF 'memory.peak: 987654321' "$TD/good.txt"
check "happy report stub linker" grep -qF "linker: $BIN/ld.lld" "$TD/good.txt"
check "happy report stub sccache" grep -qF 'Compile requests' "$TD/good.txt"
check "happy report clippy_end" grep -qF 'clippy_end' "$TD/good.txt"

for tok in "${REQUIRED[@]}"; do
  grep -vF -- "$tok" "$TD/good.txt" > "$TD/mut.txt" || true
  if assert_all_fields "$TD/mut.txt"; then printf 'FAIL mutant [%s] stayed green\n' "$tok" >&2; fail=1
  else printf 'ok   mutant [%s] turns red\n' "$tok"; fi
done

SCCACHE_BIN="absent-sccache-xyz" BUILD_PERF_CGROUP_DIR="$TD/no-cgroup" BUILD_PERF_MARKS_FILE="$TD/no-marks" \
  bash "$SUT" report > "$TD/missing.txt" || rc=$?
check "missing cgroup/sccache/marks exits 0" test "$rc" -eq 0
check "missing sccache prints absent" grep -qF 'sccache: absent' "$TD/missing.txt"
check "missing usage_usec not_measured" grep -qF 'cpu.stat.usage_usec: not_measured' "$TD/missing.txt"
check "missing throttled_usec not_measured" grep -qF 'cpu.stat.throttled_usec: not_measured' "$TD/missing.txt"
check "missing memory.peak not_measured" grep -qF 'memory.peak: not_measured' "$TD/missing.txt"
check "missing marks not_measured" grep -qF 'marks: not_measured' "$TD/missing.txt"

mkdir -p "$TD/empty-cg"
BUILD_PERF_CGROUP_DIR="$TD/empty-cg" bash "$SUT" report "$TD/no-marks" > "$TD/empty.txt" || rc=$?
check "empty cgroup dir exits 0" test "$rc" -eq 0
check "empty cgroup dir memory.peak not_measured" grep -qF 'memory.peak: not_measured' "$TD/empty.txt"
BUILD_PERF_MARKS_FILE="/dev/null/bad/marks.txt" bash "$SUT" mark unwriteable 2>"$TD/err.txt" || rc=$?
check "unwritable mark exits 0" test "$rc" -eq 0
check "unwritable mark warns not_measured" grep -qF 'not_measured' "$TD/err.txt"
bash "$SUT" --help >/dev/null || rc=$?
check "--help exits 0" test "$rc" -eq 0

# --- BP-25 (#8488): pr-fast and pr-light wiring, no continue-on-error, and mutation proofs ---
REPO="$(cd "$HERE/../.." && pwd)"
CI_YML="${BUILD_PERF_CI_YML:-$REPO/.github/workflows/ci.yml}"
CARGO_SH="${BUILD_PERF_CARGO_SH:-$HERE/pr_fast_cargo.sh}"

extract_job() {
  awk -v job="$1" '
    $0 ~ "^  " job ":" { in_j=1; print; next }
    in_j && /^  [A-Za-z0-9_-]+:/ { exit }
    in_j { print }
  ' "$2"
}

check_job_wiring() {
  local job="$1" yf="$2" block
  block="$(extract_job "$job" "$yf")"
  [ -n "$block" ] || { printf 'FAIL missing job %s\n' "$job" >&2; return 1; }
  if grep -qE '^[[:space:]]*continue-on-error:' <<< "$block"; then
    printf 'FAIL %s uses continue-on-error\n' "$job" >&2; return 1
  fi
  grep -qE 'build_perf_stats\.sh[[:space:]]+mark[[:space:]]' <<< "$block" || {
    printf 'FAIL %s missing build_perf_stats.sh mark\n' "$job" >&2; return 1
  }
  awk '
    /^[[:space:]]*-/ { in_always=0 }
    /^[[:space:]]*if:[[:space:]]*always\(\)/ { in_always=1 }
    in_always && /build_perf_stats\.sh[[:space:]]+report/ { ok=1 }
    END { exit !ok }
  ' <<< "$block" || {
    printf 'FAIL %s missing if: always() step running build_perf_stats.sh report\n' "$job" >&2; return 1
  }
}

check_wiring() {
  local yf="$1" cf="$2" pf pl
  check_job_wiring "pr-fast" "$yf" || return 1
  check_job_wiring "pr-light" "$yf" || return 1
  pf="$(extract_job "pr-fast" "$yf")"
  pl="$(extract_job "pr-light" "$yf")"
  grep -qF 'BUILD_PERF_MARKS_FILE=' <<< "$pf" || { printf 'FAIL pr-fast missing BUILD_PERF_MARKS_FILE\n' >&2; return 1; }
  grep -qE 'build_perf_stats(_test\.sh|\.sh[[:space:]]+--self-test)' <<< "$pl" || {
    printf 'FAIL pr-light does not run build_perf_stats self-test\n' >&2; return 1
  }
  grep -qE '^trap[[:space:]]+report_stats[[:space:]]+EXIT' "$cf" || {
    printf 'FAIL pr_fast_cargo.sh missing EXIT trap for report\n' >&2; return 1
  }
  grep -qF 'build_perf_stats.sh' "$cf" || { printf 'FAIL pr_fast_cargo.sh missing build_perf_stats.sh\n' >&2; return 1; }
  for ph in clippy nextest_run check integration_build integration_tests; do
    grep -qF "run_phase $ph " "$cf" || grep -qF "${ph}_start" "$cf" || {
      printf 'FAIL pr_fast_cargo.sh missing phase mark %s\n' "$ph" >&2; return 1
    }
  done
}

check "BP-25 live ci.yml + pr_fast_cargo.sh wiring passes" check_wiring "$CI_YML" "$CARGO_SH"

# Mutants removing BUILD-PERF-002 from either job or pr_fast_cargo.sh MUST turn red.
expect_mut_red() {
  local name="$1" yf="$2" cf="$3"
  if check_wiring "$yf" "$cf" 2>/dev/null; then
    printf 'FAIL BP-25 mutant [%s] stayed green\n' "$name" >&2; fail=1
  else
    printf 'ok   BP-25 mutant [%s] turns red\n' "$name"
  fi
}

awk '/^  pr-fast:/{in_j=1} in_j && /^  pr-light:/{in_j=0} !(in_j && /build_perf_stats/){print}' "$CI_YML" > "$TD/no-pf.yml"
expect_mut_red "remove build_perf_stats from pr-fast" "$TD/no-pf.yml" "$CARGO_SH"

awk '/^  pr-light:/{in_j=1} in_j && /^  x86-main:/{in_j=0} !(in_j && /build_perf_stats/){print}' "$CI_YML" > "$TD/no-pl.yml"
expect_mut_red "remove build_perf_stats from pr-light" "$TD/no-pl.yml" "$CARGO_SH"

awk '/^  pr-light:/{in_j=1} in_j && /^  x86-main:/{in_j=0} in_j && /if:[[:space:]]*always\(\)/{next} {print}' "$CI_YML" > "$TD/no-pl-always.yml"
expect_mut_red "remove if: always() from pr-light" "$TD/no-pl-always.yml" "$CARGO_SH"

awk '/^  pr-fast:/{in_j=1} in_j && /^  pr-light:/{in_j=0} in_j && /Print build performance stats/{print; print "        continue-on-error: true"; next} {print}' "$CI_YML" > "$TD/coe.yml"
expect_mut_red "add continue-on-error to pr-fast" "$TD/coe.yml" "$CARGO_SH"

grep -vF 'build_perf_stats' "$CARGO_SH" | grep -vF 'report_stats' > "$TD/no-cargo-stats.sh"
expect_mut_red "remove build_perf_stats from pr_fast_cargo.sh" "$CI_YML" "$TD/no-cargo-stats.sh"

# Behavioral proof: pr_fast_cargo.sh prints BUILD-PERF-002 + phase marks on green AND red, preserving exit code.
mkdir -p "$TD/cbin" "$TD/cplan" "$TD/cscc"
cat > "$TD/cbin/cargo" <<'STUB'
#!/usr/bin/env bash
case "$*" in *"${CARGO_FAIL:-@never@}"*) exit 7 ;; esac
STUB
chmod +x "$TD/cbin/cargo"
export PR_FAST_MEMSTAT="$TD/memstat"; printf 'anon 1\n' > "$PR_FAST_MEMSTAT" # planted: never this machine's own memory
printf 'SOME\n' > "$TD/cplan/mode.txt"
printf 'leaf direct lib,test\n' > "$TD/cplan/crates.txt"
printf 'leaf plain\n' > "$TD/cplan/tests.txt"

: > "$TD/pf-marks.txt"
rm -f "$TD/pf-reported"
rc=0
PATH="$TD/cbin:$BIN:$PATH" CARGO_FAIL="@never@" BUILD_PERF_MARKS_FILE="$TD/pf-marks.txt" BUILD_PERF_REPORTED_FLAG="$TD/pf-reported" \
  BUILD_PERF_CGROUP_DIR="$CG" bash "$CARGO_SH" "$TD/cplan" > "$TD/pf-green.out" 2>&1 || rc=$?
check "pr_fast_cargo.sh green exits 0" test "$rc" -eq 0
check "pr_fast_cargo.sh green prints BUILD-PERF-002 block" grep -qF 'BUILD-PERF-002 begin' "$TD/pf-green.out"
check "pr_fast_cargo.sh green touches reported flag" test -f "$TD/pf-reported"
for tok in clippy_start clippy_end nextest_run_start nextest_run_end check_start check_end integration_build_start integration_build_end integration_tests_start integration_tests_end; do
  check "pr_fast_cargo.sh green marks $tok" grep -qF "$tok" "$TD/pf-green.out"
done

: > "$TD/pf-marks-red.txt"
rm -f "$TD/pf-reported-red"
rc=0
PATH="$TD/cbin:$BIN:$PATH" CARGO_FAIL="check " BUILD_PERF_MARKS_FILE="$TD/pf-marks-red.txt" BUILD_PERF_REPORTED_FLAG="$TD/pf-reported-red" \
  BUILD_PERF_CGROUP_DIR="$CG" bash "$CARGO_SH" "$TD/cplan" > "$TD/pf-red.out" 2>&1 || rc=$?
check "pr_fast_cargo.sh red preserves failing exit code 7" test "$rc" -eq 7
check "pr_fast_cargo.sh red still prints BUILD-PERF-002 block" grep -qF 'BUILD-PERF-002 begin' "$TD/pf-red.out"
check "pr_fast_cargo.sh red records check_start before failure" grep -qF 'check_start' "$TD/pf-red.out"
check "pr_fast_cargo.sh red touches reported flag" test -f "$TD/pf-reported-red"

# --- BP-26 (#8489): JUnit upload, print-only test-time-rank, and executed-tests lines ---
check_bp26_wiring() {
  local yf="$1" cf="$2" pf
  pf="$(extract_job "pr-fast" "$yf")"
  [ -n "$pf" ] || { printf 'FAIL missing pr-fast job\n' >&2; return 1; }
  awk '
    /^[[:space:]]*-/ { in_always=0 }
    /^[[:space:]]*if:[[:space:]]*always\(\)/ { in_always=1 }
    in_always && /scripts\/test-time-rank\.sh/ && /\|\|[[:space:]]*true/ { rank_line=NR }
    in_always && /actions\/upload-artifact@/ { in_up=1 }
    in_up && /junit\.xml/ { up_line=NR }
    /free_own_target_dir\.sh/ { if (!free_line) free_line=NR }
    END { exit !(rank_line && up_line && free_line && rank_line < free_line && up_line < free_line) }
  ' <<< "$pf" || return 1
  grep -qF 'if-no-files-found: ignore' <<< "$pf" && grep -qF 'BUILD-PERF-002 executed-tests step=%s count=%s' "$cf"
}
check "BP-26 live ci.yml + pr_fast_cargo.sh wiring passes" check_bp26_wiring "$CI_YML" "$CARGO_SH"
expect_bp26_mut_red() {
  if check_bp26_wiring "$2" "$3" 2>/dev/null; then printf 'FAIL BP-26 mutant [%s] stayed green\n' "$1" >&2; fail=1
  else printf 'ok   BP-26 mutant [%s] turns red\n' "$1"; fi
}
awk '/^  pr-fast:/{in_j=1} in_j && /^  pr-light:/{in_j=0} !(in_j && /test-time-rank\.sh/){print}' "$CI_YML" > "$TD/bp26-no-rank.yml"
expect_bp26_mut_red "remove test-time-rank.sh from pr-fast" "$TD/bp26-no-rank.yml" "$CARGO_SH"
awk '/^  pr-fast:/{in_j=1} in_j && /^  pr-light:/{in_j=0} !(in_j && /junit\.xml/){print}' "$CI_YML" > "$TD/bp26-no-up.yml"
expect_bp26_mut_red "remove junit upload from pr-fast" "$TD/bp26-no-up.yml" "$CARGO_SH"
sed 's/test-time-rank\.sh "$junit" || true/test-time-rank.sh "$junit"/' "$CI_YML" > "$TD/bp26-rank-fail.yml"
expect_bp26_mut_red "make test-time-rank.sh non-print-only" "$TD/bp26-rank-fail.yml" "$CARGO_SH"
awk '/^  pr-fast:/{in_j=1} in_j && /^  pr-light:/{in_j=0} in_j && /Rank slowest tests/{print "      - run: bash scripts/ci/free_own_target_dir.sh"} !(in_j && /free_own_target_dir\.sh/){print}' "$CI_YML" > "$TD/bp26-free-early.yml"
expect_bp26_mut_red "free target dir before rank/upload" "$TD/bp26-free-early.yml" "$CARGO_SH"

mkdir -p "$TD/bp26bin" "$TD/bp26all"
cat > "$TD/bp26bin/cargo" <<'STUB'
#!/usr/bin/env bash
case "$*" in
  "nextest run "*)
    # real nextest writes its JUnit under <workspace>/target/nextest even when CARGO_TARGET_DIR is set (#8495)
    if [ -n "${STUB_JUNIT_SRC:-}" ]; then
      mkdir -p "target/nextest/ci"
      if [ "$STUB_JUNIT_SRC" = "EMPTY" ]; then : > "target/nextest/ci/junit.xml"
      else cp "$STUB_JUNIT_SRC" "target/nextest/ci/junit.xml"; fi
    fi ;;
  "test "*"--no-run"*) ;;
  "test "*) [ -z "${STUB_CARGO_OUT:-}" ] || printf '%b\n' "$STUB_CARGO_OUT" ;;
esac
case "$*" in *"${CARGO_FAIL:-@never@}"*) exit "${CARGO_FAIL_RC:-7}" ;; esac
STUB
chmod +x "$TD/bp26bin/cargo"

FIX_XML="$REPO/scripts/fixtures/test-time-rank/conforming.xml"
BAD_XML="$REPO/scripts/fixtures/test-time-rank/malformed.xml"
printf 'ALL\n' > "$TD/bp26all/mode.txt"; : > "$TD/bp26all/crates.txt"
run_bp26() { # id plan junit_src cargo_out fail_pat fail_rc want_rc want_nx want_int
  local id="$1" plan="$2" js="$3" co="$4" fp="$5" fr="$6" wrc="$7" wnx="$8" wint="$9" rc=0
  mkdir -p "$TD/$id/tgt" "$TD/$id/ws"
  # run from a workspace root, as ci.yml does: the stub writes nextest's JUnit under $PWD/target
  ( cd "$TD/$id/ws" && PATH="$TD/bp26bin:$BIN:$PATH" CARGO_TARGET_DIR="$TD/$id/tgt" STUB_JUNIT_SRC="$js" STUB_CARGO_OUT="$co" \
    CARGO_FAIL="$fp" CARGO_FAIL_RC="$fr" BUILD_PERF_MARKS_FILE="$TD/$id/marks.txt" BUILD_PERF_CGROUP_DIR="$CG" \
    bash "$CARGO_SH" "$plan" > "$TD/$id.out" 2>&1 ) || rc=$?
  check "BP-26 $id rc=$wrc" test "$rc" -eq "$wrc"
  check "BP-26 $id nextest=$wnx" grep -qxF "BUILD-PERF-002 executed-tests step=nextest_run count=$wnx" "$TD/$id.out"
  check "BP-26 $id integ=$wint" grep -qxF "BUILD-PERF-002 executed-tests step=integration_tests count=$wint" "$TD/$id.out"
}
run_bp26 green-some "$TD/cplan" "$FIX_XML" 'test result: ok. 3 passed; 0 failed; 1 ignored\ntest result: ok. 4 passed; 0 failed; 0 ignored' '@never@' 0 0 55 7
check "BP-26 green-some single begin/end" test "$(grep -cxF 'BUILD-PERF-002 begin' "$TD/green-some.out")$(grep -cxF 'BUILD-PERF-002 end' "$TD/green-some.out")" = "11"
check "BP-26 green-some stages junit" test -s "$TD/green-some/junit.xml"
run_bp26 missing-junit "$TD/cplan" '' '' '@never@' 0 0 not_measured not_measured
run_bp26 empty-junit "$TD/cplan" EMPTY '' '@never@' 0 0 not_measured not_measured
run_bp26 malformed-junit "$TD/cplan" "$BAD_XML" '' '@never@' 0 0 not_measured not_measured
run_bp26 red-nextest "$TD/cplan" "$FIX_XML" '' 'nextest run' 100 100 55 not_measured
check "BP-26 red-nextest still stages junit" test -s "$TD/red-nextest/junit.xml"
run_bp26 cut-nextest "$TD/cplan" '' '' 'nextest run' 7 7 not_measured not_measured
run_bp26 red-integ "$TD/cplan" "$FIX_XML" 'test result: FAILED. 2 passed; 1 failed' '--test plain' 9 9 55 not_measured
run_bp26 green-all "$TD/bp26all" "$FIX_XML" 'test result: ok. 12 passed; 0 failed; 0 ignored\ntest result: ok. 8 passed; 0 failed; 0 ignored' '@never@' 0 0 55 20

rc=0; bash "$REPO/scripts/test-time-rank.sh" "$TD/green-some/junit.xml" > "$TD/rank-ok.out" 2>&1 || rc=$?
check "BP-26 ranker staged junit rc=0" test "$rc" -eq 0
check "BP-26 ranker executed_count=55" grep -qxF 'executed_count: 55' "$TD/rank-ok.out"
rc=0; { bash "$REPO/scripts/test-time-rank.sh" "$BAD_XML" > "$TD/rank-bad.out" 2>&1 || true; } || rc=$?
check "BP-26 print-only ranker malformed rc=0" test "$rc" -eq 0
check "BP-26 print-only ranker malformed not_measured" grep -qF 'not_measured' "$TD/rank-bad.out"

exit "$fail"
