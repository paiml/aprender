#!/usr/bin/env bash
# nightly_verb_canary_selftest.sh — Mandatory 6-trap self-test for nightly_verb_canary.sh (CAN-03)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CANARY="${CANARY_BIN:-$SCRIPT_DIR/nightly_verb_canary.sh}"
WORK_ROOT="${TMPDIR:-/mnt/nvme-raid0/tmp}"
install -d "$WORK_ROOT"
WORK="$(mktemp -d "$WORK_ROOT/canary-selftest-XXXXXX")"
cleanup() {
  if [ -n "${WORK:-}" ] && [ "$WORK" != "/" ] && [ -d "$WORK" ]; then
    find "$WORK" -mindepth 1 -delete 2>/dev/null || true
    rmdir "$WORK" 2>/dev/null || true
  fi
}
trap cleanup EXIT

FAKE_APR="$WORK/fake_apr.sh"
cat > "$FAKE_APR" <<'EOF'
#!/usr/bin/env bash
case "${1:-}" in
  --version) echo "apr 1.0.0 (${FAKE_SHA:-abcdef1})"; exit 0 ;;
  surface) [ "${FAKE_EMPTY_SURFACE:-0}" = "1" ] && echo '[]' || echo '[{"name":"run","category":"ModelExecute"},{"name":"inspect","category":"ModelExecute"}]'; exit 0 ;;
  embed|rerank) echo "NOT_SUPPORTED" >&2; exit 1 ;;
  *) [ "${2:-}" = "--gpu" ] && exit "${FAKE_PROBE_RC:-14}"; [ -n "${FAKE_VERB_RC:-}" ] && exit "$FAKE_VERB_RC"; echo "[apr] ok" >&2; echo "ok"; exit 0 ;;
esac
EOF
chmod +x "$FAKE_APR"

OUT="$WORK/out"; PROBE="$WORK/qwen4exp.gguf"; : > "$PROBE"; TRAPS=0
run_trap() {
  local name="$1"; shift
  if "$@" >/dev/null 2>&1; then echo "HARNESS_BROKEN: trap '$name' unexpectedly passed!" >&2; exit 1; fi
  TRAPS=$((TRAPS + 1))
}

BASE_ENV=(env APR_BIN="$FAKE_APR" CANARY_HEAD_SHA="abcdef1" CANARY_SCOPE_MODE="direct" CANARY_DISK_FREE_PCT="50" CANARY_DISK_FREE_KB="1048576" CANARY_SCRATCH_ROOT="$WORK")

# 1. Empty surface (0 verbs — anti-vacuity)
run_trap "0-verb-surface" "${BASE_ENV[@]}" FAKE_EMPTY_SURFACE=1 bash "$CANARY" --host jetson --out "$OUT"
# 2. Simulated cgroup oom_kill=1 / rc=137
printf 'oom_kill 1\n' > "$WORK/memory.events"
run_trap "oom-kill" "${BASE_ENV[@]}" CANARY_CGROUP_EVENTS="$WORK/memory.events" FAKE_VERB_RC=137 bash "$CANARY" --host jetson --out "$OUT"
# 3. Simulated timeout rc=124
run_trap "timeout-124" "${BASE_ENV[@]}" FAKE_VERB_RC=124 bash "$CANARY" --host jetson --out "$OUT"
# 4. Wrong exit code (5 instead of 14 on oversize --gpu probe)
run_trap "wrong-exit-5" "${BASE_ENV[@]}" FAKE_PROBE_RC=5 bash "$CANARY" --host jetson --probe-35b "$PROBE" --out "$OUT"
# 5. Stale binary SHA
run_trap "stale-sha" "${BASE_ENV[@]}" FAKE_SHA="deadbee" bash "$CANARY" --host jetson --out "$OUT"
# 6. Unreachable host / <10% free disk + EXIT trap scratch cleanup proof
TRACE="$WORK/scratch.trace"
run_trap "low-disk-and-cleanup" "${BASE_ENV[@]}" CANARY_DISK_FREE_PCT="5" CANARY_SCRATCH_TRACE="$TRACE" bash "$CANARY" --host jetson --out "$OUT"
SCRATCH_CREATED="$(cat "$TRACE")"
if [ -z "$SCRATCH_CREATED" ] || [ -d "$SCRATCH_CREATED" ]; then echo "HARNESS_BROKEN: EXIT trap leaked '$SCRATCH_CREATED'" >&2; exit 1; fi
if "${BASE_ENV[@]}" CANARY_HOST_CHECK_CMD="false" bash "$CANARY" --host jetson --out "$OUT" >/dev/null 2>&1; then
  echo "HARNESS_BROKEN: unreachable host trap unexpectedly passed!" >&2; exit 1
fi

# Positive control: clean run must exit 0 and emit receipt + sha256
"${BASE_ENV[@]}" bash "$CANARY" --host jetson --probe-35b "$PROBE" --out "$OUT" >/dev/null
test -s "$OUT/canary-jetson.json" && sha256sum -c "$OUT/canary-jetson.json.sha256" >/dev/null
echo "SELF-TEST PASS (${TRAPS}/6 traps rejected)"
