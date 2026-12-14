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
exit "$fail"
