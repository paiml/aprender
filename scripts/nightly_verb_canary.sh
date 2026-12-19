#!/usr/bin/env bash
# nightly_verb_canary.sh — Zero-Python 3-host nightly exhaustive verb canary (F-UMD-06 / CAN-02)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST=""; MODEL=""; PROBE_35B=""; OUT_DIR="${TMPDIR:-/mnt/nvme-raid0/tmp}/canary-out"
APR_BIN="${APR_BIN:-apr}"; SCOPE_MODE="${CANARY_SCOPE_MODE:-systemd}"

while [ $# -gt 0 ]; do
  case "$1" in
    --self-test) exec bash "$SCRIPT_DIR/nightly_verb_canary_selftest.sh" ;;
    --host) HOST="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --probe-35b) PROBE_35B="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    *) echo "ERROR: unknown arg: $1" >&2; exit 2 ;;
  esac
done

case "$HOST" in
  jetson) MEM_CAP="6G" ;;
  lambda-labs) MEM_CAP="20G" ;;
  gx10) MEM_CAP="96G" ;;
  *) echo "ERROR: --host must be jetson|lambda-labs|gx10 (got '$HOST')" >&2; exit 2 ;;
esac

case "$OUT_DIR" in ""|*..*) echo "ERROR: invalid --out path" >&2; exit 2 ;; esac
SCRATCH_ROOT="${CANARY_SCRATCH_ROOT:-${TMPDIR:-/mnt/nvme-raid0/tmp}}"
case "$SCRATCH_ROOT" in ""|*..*) echo "ERROR: invalid scratch root" >&2; exit 2 ;; esac
install -d "$OUT_DIR" "$SCRATCH_ROOT"
SCRATCH_DIR="$(mktemp -d "$SCRATCH_ROOT/canary-${HOST}-XXXXXX")"
if [ -n "${CANARY_SCRATCH_TRACE:-}" ]; then printf '%s\n' "$SCRATCH_DIR" > "$CANARY_SCRATCH_TRACE"; fi
cleanup() {
  if [ -n "${SCRATCH_DIR:-}" ] && [ "$SCRATCH_DIR" != "/" ] && [ -d "$SCRATCH_DIR" ]; then
    find "$SCRATCH_DIR" -mindepth 1 -delete 2>/dev/null || true
    rmdir "$SCRATCH_DIR" 2>/dev/null || true
  fi
}
trap cleanup EXIT

fail() { echo "FAIL [$HOST] $1" >&2; exit 1; }

if [ -n "${CANARY_HOST_CHECK_CMD:-}" ]; then
  bash -c "$CANARY_HOST_CHECK_CMD" >/dev/null 2>&1 || fail "UNREACHABLE_HOST"
fi

HEAD_SHA="${CANARY_HEAD_SHA:-$(git rev-parse --short HEAD 2>/dev/null || echo unknown)}"
BIN_VER="$("$APR_BIN" --version 2>&1 || true)"
BIN_SHA="$(printf '%s\n' "$BIN_VER" | awk '{for(i=1;i<=NF;i++){t=$i; gsub(/[^0-9a-f]/,"",t); if(t ~ /^[0-9a-f]{7,40}$/ && length(t)>=7){print t; exit}}}')"
if [ -z "$BIN_SHA" ] || [ "$BIN_SHA" != "$HEAD_SHA" ]; then
  fail "STALE_BINARY: binary_sha='${BIN_SHA:-none}' != head_sha='$HEAD_SHA'"
fi

disk_free_pct() { [ -n "${CANARY_DISK_FREE_PCT:-}" ] && printf '%s\n' "$CANARY_DISK_FREE_PCT" || df -Pk "$OUT_DIR" | awk 'NR==2{gsub(/%/,"",$5); print 100-$5}'; }
disk_free_kb() { [ -n "${CANARY_DISK_FREE_KB:-}" ] && printf '%s\n' "$CANARY_DISK_FREE_KB" || df -Pk "$OUT_DIR" | awk 'NR==2{print $4}'; }

PRE_PCT="$(disk_free_pct)"; PRE_KB="$(disk_free_kb)"
if [ "$PRE_PCT" -lt 10 ]; then fail "LOW_DISK: free_pct=${PRE_PCT}% < 10%"; fi

SURFACE_JSON="$("$APR_BIN" surface --json 2>"$SCRATCH_DIR/surface.err" || true)"
VERBS="$(printf '%s\n' "$SURFACE_JSON" | awk '{gsub(/\},\{/,"}\n{"); n=split($0,a,"\n"); for(i=1;i<=n;i++) if(a[i] ~ /"ModelExecute"/ && match(a[i],/"name"[[:space:]]*:[[:space:]]*"[^"]+"/)){v=substr(a[i],RSTART,RLENGTH); sub(/^"name"[[:space:]]*:[[:space:]]*"/,"",v); sub(/"$/,"",v); if(v!="") print v}}')"
VERB_COUNT="$(printf '%s\n' "$VERBS" | awk 'NF{c++} END{print c+0}')"
if [ "$VERB_COUNT" -eq 0 ]; then fail "VACUOUS_SURFACE: 0 ModelExecute verbs"; fi

check_oom_events() {
  local ev="${CANARY_CGROUP_EVENTS:-}"
  if [ -n "$ev" ] && [ -f "$ev" ] && [ "$(awk '$1=="oom_kill"{print $2+0}' "$ev")" -gt 0 ]; then return 1; fi
  return 0
}

run_scoped() {
  local out_f="$1" err_f="$2" rc=0; shift 2
  if [ "$SCOPE_MODE" = "systemd" ]; then
    systemd-run --user --scope --collect -p "MemoryMax=$MEM_CAP" -p MemorySwapMax=0 -p RuntimeMaxSec=900 -- "$@" >"$out_f" 2>"$err_f" || rc=$?
  else
    "$@" >"$out_f" 2>"$err_f" || rc=$?
  fi
  return "$rc"
}

VERBS_RUN=0; OOM_KILLS=0
while IFS= read -r verb; do
  [ -n "$verb" ] || continue
  out_f="$SCRATCH_DIR/${verb}.out"; err_f="$SCRATCH_DIR/${verb}.err"; rc=0
  run_scoped "$out_f" "$err_f" "$APR_BIN" "$verb" ${MODEL:+"$MODEL"} || rc=$?
  if ! check_oom_events || [ "$rc" -eq 137 ]; then OOM_KILLS=$((OOM_KILLS + 1)); fail "OOM_KILLED: verb=$verb rc=$rc"; fi
  if [ "$rc" -eq 124 ]; then fail "TIMEOUT: verb=$verb rc=124"; fi
  if [ "$rc" -ne 0 ]; then fail "VERB_FAILED: verb=$verb rc=$rc"; fi
  if grep -q "=== APR Run ===" "$out_f"; then fail "STDOUT_POLLUTION: verb=$verb"; fi
  if grep -Eq "Flag ignored|not yet implemented\. Flag ignored\." "$out_f" "$err_f"; then fail "FLAG_IGNORED: verb=$verb"; fi
  if [ -n "$PROBE_35B" ]; then
    t0="$(awk '{printf "%d\n", $1*1000}' /proc/uptime)"; prc=0
    run_scoped "$SCRATCH_DIR/${verb}_p.out" "$SCRATCH_DIR/${verb}_p.err" "$APR_BIN" "$verb" --gpu "$PROBE_35B" || prc=$?
    elapsed=$(( $(awk '{printf "%d\n", $1*1000}' /proc/uptime) - t0 ))
    if [ "$prc" -ne 14 ]; then fail "WRONG_EXIT_CODE: verb=$verb probe_rc=$prc expected=14"; fi
    if [ "$elapsed" -ge 100 ]; then fail "SLOW_REFUSAL: verb=$verb elapsed_ms=$elapsed >= 100"; fi
  fi
  VERBS_RUN=$((VERBS_RUN + 1))
done <<< "$VERBS"

for unsup in embed rerank; do
  u_out="$SCRATCH_DIR/${unsup}.out"; u_err="$SCRATCH_DIR/${unsup}.err"
  run_scoped "$u_out" "$u_err" "$APR_BIN" "$unsup" ${MODEL:+"$MODEL"} || true
  if ! grep -q "NOT_SUPPORTED" "$u_out" "$u_err"; then fail "MISSING_NOT_SUPPORTED: $unsup"; fi
  if grep -q "Flag ignored" "$u_out" "$u_err"; then fail "FLAG_IGNORED: $unsup"; fi
done

POST_KB="$(disk_free_kb)"
DISK_DELTA_MB=$(( (PRE_KB - POST_KB) / 1024 ))
if [ "$DISK_DELTA_MB" -gt 50 ]; then fail "DISK_DELTA_EXCEEDED: ${DISK_DELTA_MB}MB > 50MB"; fi

RECEIPT="$OUT_DIR/canary-${HOST}.json"
printf '{"host":"%s","binary_build_sha":"%s","git_head_sha":"%s","verbs_run":%d,"not_measured":0,"oom_kill":%d,"disk_delta_mb":%d,"status":"PASS"}\n' \
  "$HOST" "$BIN_SHA" "$HEAD_SHA" "$VERBS_RUN" "$OOM_KILLS" "$DISK_DELTA_MB" > "$RECEIPT"
sha256sum "$RECEIPT" > "${RECEIPT}.sha256"
echo "CANARY PASS [$HOST] verbs_run=$VERBS_RUN sha=$BIN_SHA disk_delta_mb=$DISK_DELTA_MB"
