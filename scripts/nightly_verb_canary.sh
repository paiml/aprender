#!/usr/bin/env bash
# nightly_verb_canary.sh — Zero-Python 3-host nightly exhaustive verb canary (F-UMD-06 / CAN-02a1)
set -euo pipefail
if [ "${1:-}" = "--self-test" ]; then
  bash -n "$0"
  _st() { local want=$1 pat=$2 rc=0 o; shift 2; o="$("$@" 2>&1)" || rc=$?; [ "$rc" -eq "$want" ] && grep -Fq -- "$pat" <<<"$o" || { echo "SELF-TEST FAIL (rc=$rc want=$want pat=$pat): $o" >&2; exit 1; }; }
  if ( _st 0 "IMPOSSIBLE_PAT" true ) 2>/dev/null; then echo "SELF-TEST META FAIL (pat)" >&2; exit 1; fi
  if ( _st 2 "ok" echo ok ) 2>/dev/null; then echo "SELF-TEST META FAIL (rc)" >&2; exit 1; fi
  _st 2 "CANARY_ALLOW_TEST_HOOKS=1" env -u CANARY_ALLOW_TEST_HOOKS CANARY_HEAD_SHA=1 bash "$0" --host jetson
  _st 2 "--min-verbs must be >= 1" bash "$0" --host jetson --model "$0" --min-verbs 00
  _st 2 "unknown arg: --bogus" bash "$0" --bogus
  _st 2 "--host must be jetson|gpu-ada|lambda-labs|gx10" bash "$0" --host bogus --model "$0"
  _st 2 "--model file is required" bash "$0" --host jetson --out rel_out --model /nonexistent
  _st 2 "invalid --out path" bash "$0" --host jetson --out /tmp/a/../b --model "$0"
  _st 2 "invalid --out path" bash "$0" --host jetson --out "" --model "$0"
  _self="$(cd -- "$(dirname -- "$0")" && pwd)/$(basename -- "$0")"
  _td="$(mktemp -d "${TMPDIR:-/var/tmp}/nvc-st.XXXXXX")"; trap 'rm -rf "${_td:?}"' EXIT
  printf 'x\n' > "$_td/rel_file"
  printf 'x\n' > "$_td/abs_file"
  ( cd "$_td" && _st 1 "$_td/rel_file" env CANARY_ALLOW_TEST_HOOKS=1 CANARY_SCRATCH_ROOT="$_td/scr" bash "$_self" --host jetson --out rel_file --model "$_self" )
  ( cd "$_td" && _st 1 "$_td/abs_file" env CANARY_ALLOW_TEST_HOOKS=1 CANARY_SCRATCH_ROOT="$_td/scr" bash "$_self" --host jetson --out "$_td/abs_file" --model "$_self" )
  printf '#!/usr/bin/env bash\ncase "${1:-}" in --version) echo 1234567;; surface) echo "${STUB_SURF}";; esac\n' > "$_td/apr"
  printf '#!/usr/bin/env bash\necho "$*" > "${SRUN_LOG}"; exit 1\n' > "$_td/srun"; chmod +x "$_td/apr" "$_td/srun"
  _mk_surf() { printf '{"schema":"apr-cli-surface/v1","commands":['; local s="" v; for v in $1; do printf '%s{"key":"%s","leaf":true,"hidden":false,"foreign":false,"path":["%s"],"args":[{"role":"model","long":"gpu"}]}' "$s" "$v" "$v"; s=","; done; printf ']}\n'; }
  _all="$(printf '%s' "run,inspect,validate,lint,bench,eval,qa,profile,check" | tr ',' ' ')"
  for _h in "jetson:6G" "gpu-ada:20G" "lambda-labs:20G" "gx10:96G"; do
    _st 1 "FAIL [${_h%%:*}] UNREACHABLE_HOST" env CANARY_ALLOW_TEST_HOOKS=1 CANARY_SCRATCH_ROOT="$_td/scr" CANARY_HOST_CHECK_CMD=false bash "$_self" --host "${_h%%:*}" --out "$_td/o" --model "$_self"
    : > "$_td/srun.log"
    _st 1 "VERB_FAILED" env CANARY_ALLOW_TEST_HOOKS=1 CANARY_SCRATCH_ROOT="$_td/scr" CANARY_HEAD_SHA=1234567 CANARY_DISK_FREE_PCT=90 CANARY_DISK_FREE_KB=999999 CANARY_SYSTEMD_RUN_BIN="$_td/srun" SRUN_LOG="$_td/srun.log" APR_BIN="$_td/apr" STUB_SURF="$(_mk_surf "$_all")" bash "$_self" --host "${_h%%:*}" --out "$_td/o" --model "$_self"
    grep -Fq "MemoryMax=${_h##*:}" "$_td/srun.log" || { echo "SELF-TEST FAIL: bad MemoryMax for $_h" >&2; exit 1; }
  done
  for _drop in $_all; do
    _sub="$(printf '%s\n' $_all | grep -vx "$_drop" | tr '\n' ' ')"
    _st 1 "MISSING_REQUIRED_VERB: $_drop" env CANARY_ALLOW_TEST_HOOKS=1 CANARY_SCRATCH_ROOT="$_td/scr" CANARY_HEAD_SHA=1234567 CANARY_DISK_FREE_PCT=90 CANARY_DISK_FREE_KB=999999 APR_BIN="$_td/apr" STUB_SURF="$(_mk_surf "$_sub")" bash "$_self" --host jetson --out "$_td/o" --model "$_self"
  done
  echo "SELF-TEST PASS"; exit 0
fi
if [ "${CANARY_ALLOW_TEST_HOOKS:-0}" != "1" ]; then
  for _v in APR_BIN CANARY_JQ_BIN CANARY_SCOPE_MODE CANARY_SYSTEMD_RUN_BIN CANARY_NOW_MS_CMD CANARY_SCRATCH_ROOT CANARY_SCRATCH_TRACE CANARY_HOST_CHECK_CMD CANARY_HEAD_SHA CANARY_DISK_FREE_PCT CANARY_DISK_FREE_KB CANARY_DISK_FREE_KB_CMD CANARY_CGROUP_EVENTS; do
    [ -z "${!_v+x}" ] || { echo "ERROR: $_v requires CANARY_ALLOW_TEST_HOOKS=1" >&2; exit 2; }
  done
fi
HOST=""; MODEL=""; PROBE_35B=""; MIN_VERBS=1; OUT_DIR="${TMPDIR:-/var/tmp}/canary-out"; WROTE_RECEIPT=0; CAN_CLEAR=0; SCRATCH_DIR=""; ARG_ERR=""; RESTORE_DIR=""; RESTORE_MODE=""
APR_BIN="${APR_BIN:-$([ -x target/release/apr ] && echo target/release/apr || echo apr)}"; JQ_BIN="${CANARY_JQ_BIN:-jq}"; SCOPE_MODE="${CANARY_SCOPE_MODE:-systemd}"; SYSTEMD_RUN_BIN="${CANARY_SYSTEMD_RUN_BIN:-systemd-run}"
fail() { echo "FAIL [$HOST] $1" >&2; exit 1; }
safe_rmdir() { [ -n "${1:-}" ] && [ "$1" != "/" ] && [ -d "$1" ] && { find "$1" -mindepth 1 -delete 2>/dev/null || true; rmdir "$1" 2>/dev/null || true; }; }
now_ms() { if [ -n "${CANARY_NOW_MS_CMD:-}" ]; then bash -c "$CANARY_NOW_MS_CMD"; else awk '{printf "%d\n", $1*1000}' /proc/uptime; fi; }
on_exit() { safe_rmdir "${SCRATCH_DIR:-}" || true; [ "$WROTE_RECEIPT" -eq 1 ] || [ "$CAN_CLEAR" -ne 1 ] || rm -f "$OUT_DIR/canary-${HOST}.json" "$OUT_DIR/canary-${HOST}.json.sha256" "$OUT_DIR/canary-${HOST}.json.tmp" "$OUT_DIR/canary-${HOST}.json.sha256.tmp" 2>/dev/null || true; [ -z "${RESTORE_DIR:-}" ] || [ -z "${RESTORE_MODE:-}" ] || chmod "$RESTORE_MODE" "$RESTORE_DIR" 2>/dev/null || true; }
trap on_exit EXIT; trap 'exit 130' INT; trap 'exit 143' TERM; trap 'exit 129' HUP
while [ $# -gt 0 ]; do
  case "$1" in
    --host|--model|--probe-35b|--out|--min-verbs|--apr-bin)
      [ $# -ge 2 ] || { ARG_ERR="${ARG_ERR:-missing value for $1}"; break; }
      case "$1" in --host) HOST="$2" ;; --model) MODEL="$2" ;; --probe-35b) PROBE_35B="$2" ;; --out) OUT_DIR="$2" ;; --min-verbs) MIN_VERBS="$2" ;; --apr-bin) APR_BIN="$2" ;; esac; shift 2 ;;
    *) ARG_ERR="${ARG_ERR:-unknown arg: $1}"; shift ;;
  esac
done
case "$HOST" in jetson|gpu-ada|lambda-labs|gx10) case "$OUT_DIR" in ""|*..*) ;; *) CAN_CLEAR=1 ;; esac ;; esac
[ -z "$ARG_ERR" ] || { echo "ERROR: $ARG_ERR" >&2; exit 2; }
case "$HOST" in jetson) HOST="jetson"; MEM_CAP="6G" ;; gpu-ada) HOST="gpu-ada"; MEM_CAP="20G" ;; lambda-labs) HOST="lambda-labs"; MEM_CAP="20G" ;; gx10) HOST="gx10"; MEM_CAP="96G" ;; *) echo "ERROR: --host must be jetson|gpu-ada|lambda-labs|gx10 (got '$HOST')" >&2; exit 2 ;; esac
case "$OUT_DIR" in ""|*..*) echo "ERROR: invalid --out path" >&2; exit 2 ;; /*) ;; *) OUT_DIR="$PWD/$OUT_DIR" ;; esac
[ -n "$MODEL" ] && [ -f "$MODEL" ] || { echo "ERROR: --model file is required (got '$MODEL')" >&2; exit 2; }
case "$MIN_VERBS" in ""|*[!0-9]*|0*) echo "ERROR: --min-verbs must be >= 1 (got '$MIN_VERBS')" >&2; exit 2 ;; esac
SCRATCH_ROOT="${CANARY_SCRATCH_ROOT:-${TMPDIR:-/var/tmp}}"; case "$SCRATCH_ROOT" in ""|*..*) echo "ERROR: invalid scratch root" >&2; exit 2 ;; esac
if [ -d "$OUT_DIR" ] && [ ! -w "$OUT_DIR" ]; then
  _m="$(stat -c %a "$OUT_DIR" 2>/dev/null || true)"
  if [ -n "$_m" ]; then RESTORE_DIR="$OUT_DIR"; RESTORE_MODE="$_m"; chmod u+w "$OUT_DIR" 2>/dev/null || true; rm -f "$OUT_DIR/canary-${HOST}.json" "$OUT_DIR/canary-${HOST}.json.sha256" 2>/dev/null || true; chmod "$RESTORE_MODE" "$RESTORE_DIR" 2>/dev/null || true; RESTORE_DIR=""; RESTORE_MODE=""; fi
  rm -f "$OUT_DIR/canary-${HOST}.json" "$OUT_DIR/canary-${HOST}.json.sha256" 2>/dev/null || true; CAN_CLEAR=0
  if [ -e "$OUT_DIR/canary-${HOST}.json" ] || [ -e "$OUT_DIR/canary-${HOST}.json.sha256" ]; then echo "FAIL [$HOST] STALE_RECEIPT_UNREMOVABLE: $OUT_DIR" >&2; exit 3; fi
  echo "FAIL [$HOST] UNWRITABLE_OUT_DIR: $OUT_DIR" >&2; exit 3
fi
rm -f "$OUT_DIR/canary-${HOST}.json" "$OUT_DIR/canary-${HOST}.json.sha256" 2>/dev/null || true; if [ -e "$OUT_DIR/canary-${HOST}.json" ] || [ -e "$OUT_DIR/canary-${HOST}.json.sha256" ]; then CAN_CLEAR=0; echo "FAIL [$HOST] STALE_RECEIPT_UNREMOVABLE: $OUT_DIR" >&2; exit 3; fi
install -d "$OUT_DIR" "$SCRATCH_ROOT"; SCRATCH_DIR="$(mktemp -d "$SCRATCH_ROOT/canary-${HOST}-XXXXXX")"
[ -n "${CANARY_SCRATCH_TRACE:-}" ] && printf '%s\n' "$SCRATCH_DIR" > "$CANARY_SCRATCH_TRACE"
if [ -n "${CANARY_HOST_CHECK_CMD:-}" ]; then bash -c "$CANARY_HOST_CHECK_CMD" >/dev/null 2>&1 || fail "UNREACHABLE_HOST"; fi
APR_BIN_PATH="$(command -v "$APR_BIN" 2>/dev/null || true)"; [ -n "$APR_BIN_PATH" ] && [ -f "$APR_BIN_PATH" ] && [ -x "$APR_BIN_PATH" ] || fail "MISSING_APR_BIN: '$APR_BIN'"
HEAD_SHA="${CANARY_HEAD_SHA:-$(git rev-parse --short HEAD 2>/dev/null || echo unknown)}"
BIN_SHA="$("$APR_BIN_PATH" --version 2>&1 | awk '{for(i=1;i<=NF;i++){t=$i; gsub(/[^0-9a-f]/,"",t); if(t ~ /^[0-9a-f]+$/ && length(t)>=7 && length(t)<=40){print t; exit}}}' || true)"
[ -n "$BIN_SHA" ] && [ "$BIN_SHA" = "$HEAD_SHA" ] || fail "STALE_BINARY: binary_sha='${BIN_SHA:-none}' != head_sha='$HEAD_SHA'"
disk_free_pct() { [ -n "${CANARY_DISK_FREE_PCT:-}" ] && printf '%s\n' "$CANARY_DISK_FREE_PCT" || df -Pk "$OUT_DIR" | awk 'NR==2{gsub(/%/,"",$5); print 100-$5}'; }
disk_free_kb() { if [ -n "${CANARY_DISK_FREE_KB_CMD:-}" ]; then bash -c "$CANARY_DISK_FREE_KB_CMD"; elif [ -n "${CANARY_DISK_FREE_KB:-}" ]; then printf '%s\n' "$CANARY_DISK_FREE_KB"; else df -Pk "$OUT_DIR" | awk 'NR==2{print $4}'; fi; }
PRE_PCT="$(disk_free_pct)"; PRE_KB="$(disk_free_kb)"; [ "$PRE_PCT" -ge 10 ] || fail "LOW_DISK: free_pct=${PRE_PCT}% < 10%"
SURFACE_JSON="$("$APR_BIN_PATH" surface --json 2>"$SCRATCH_DIR/surface.err" || true)"
VERBS="$(printf '%s\n' "$SURFACE_JSON" | "$JQ_BIN" -er 'select((.schema | type == "string" and startswith("apr-cli-surface/")) and all(.commands[]?; (.leaf | type == "boolean") and (.hidden | type == "boolean") and (.foreign | type == "boolean"))) | .commands[]? | select(.leaf == true and .hidden == false and .foreign == false and (.path | length == 1) and any(.args[]?; .role == "model") and (.key | IN("chat","code","tui","cbtop","rm","embed","rerank") | not)) | .key' 2>/dev/null | sort -u || true)"
GPU_VERBS="$(printf '%s\n' "$SURFACE_JSON" | "$JQ_BIN" -er 'select((.schema | type == "string" and startswith("apr-cli-surface/")) and all(.commands[]?; (.leaf | type == "boolean") and (.hidden | type == "boolean") and (.foreign | type == "boolean"))) | .commands[]? | select(.leaf == true and .hidden == false and .foreign == false and (.path | length == 1) and any(.args[]?; .role == "model") and any(.args[]?; .long == "gpu") and (.key | IN("chat","code","tui","cbtop","rm","embed","rerank") | not)) | .key' 2>/dev/null | sort -u || true)"
VERB_COUNT="$(printf '%s\n' "$VERBS" | awk 'NF{c++} END{print c+0}')"; [ "$VERB_COUNT" -ge "$MIN_VERBS" ] || fail "VACUOUS_SURFACE: verbs=$VERB_COUNT < min=$MIN_VERBS"
while IFS= read -r _r; do grep -Fqx "$_r" <<<"$VERBS" || fail "MISSING_REQUIRED_VERB: $_r"; done < <(printf '%s\n' "run,inspect,validate,lint,bench,eval,qa,profile,check" | tr ',' '\n')
[ -n "$GPU_VERBS" ] || fail "NO_GPU_VERBS"
check_oom_events() { local ev="${CANARY_CGROUP_EVENTS:-}"; [ -n "$ev" ] && [ -f "$ev" ] && [ "$(awk '$1=="oom_kill"{print $2+0}' "$ev")" -gt 0 ] && return 1; return 0; }
run_scoped() { local out_f="$1" err_f="$2" rc=0; shift 2; if [ "$SCOPE_MODE" = "systemd" ]; then "$SYSTEMD_RUN_BIN" --user --scope --collect -p "MemoryMax=$MEM_CAP" -p MemorySwapMax=0 -p RuntimeMaxSec=900 -- "$@" </dev/null >"$out_f" 2>"$err_f" || rc=$?; else "$@" </dev/null >"$out_f" 2>"$err_f" || rc=$?; fi; return "$rc"; }
VERBS_RUN=0; OOM_KILLS=0; NOT_MEASURED=0
while IFS= read -r verb; do
  [ -n "$verb" ] || continue; out_f="$SCRATCH_DIR/${verb}.out"; err_f="$SCRATCH_DIR/${verb}.err"; rc=0
  run_scoped "$out_f" "$err_f" "$APR_BIN_PATH" "$verb" "$MODEL" || rc=$?
  if ! check_oom_events || [ "$rc" -eq 137 ]; then OOM_KILLS=$((OOM_KILLS + 1)); fail "OOM_KILLED: verb=$verb rc=$rc"; fi
  [ "$rc" -eq 124 ] && fail "TIMEOUT: verb=$verb rc=124"; [ "$rc" -eq 0 ] || fail "VERB_FAILED: verb=$verb rc=$rc"; [ -s "$out_f" ] || fail "EMPTY_STDOUT: verb=$verb"
  grep -q "=== APR Run ===" "$out_f" "$err_f" && fail "STDOUT_POLLUTION: verb=$verb"; grep -Eq "Flag ignored|not yet implemented\. Flag ignored\." "$out_f" "$err_f" && fail "FLAG_IGNORED: verb=$verb"; grep -Eiq "panicked at|^error:|failed|fatal:" "$out_f" "$err_f" && fail "ERROR_OR_PANIC_OUTPUT: verb=$verb"
  if grep -Fqx "$verb" <<<"$GPU_VERBS"; then if [ -n "$PROBE_35B" ]; then t0="$(now_ms)"; prc=0; run_scoped "$SCRATCH_DIR/${verb}_p.out" "$SCRATCH_DIR/${verb}_p.err" "$APR_BIN_PATH" "$verb" --gpu "$PROBE_35B" || prc=$?; elapsed=$(( $(now_ms) - t0 )); grep -iq "panicked at" "$SCRATCH_DIR/${verb}_p.out" "$SCRATCH_DIR/${verb}_p.err" && fail "PROBE_PANIC: verb=$verb"; [ "$prc" -eq 14 ] || fail "WRONG_EXIT_CODE: verb=$verb probe_rc=$prc expected=14"; grep -Eiq "VRAM|memory|OOM|exceeds|refus|too large|GPU_OOM" "$SCRATCH_DIR/${verb}_p.out" "$SCRATCH_DIR/${verb}_p.err" || fail "MISSING_REFUSAL_MARKER: verb=$verb"; [ "$elapsed" -lt 100 ] || fail "SLOW_REFUSAL: verb=$verb elapsed_ms=$elapsed >= 100"; else NOT_MEASURED=$((NOT_MEASURED + 1)); fi; fi
  VERBS_RUN=$((VERBS_RUN + 1))
done <<< "$VERBS"
[ "$VERBS_RUN" -ge "$MIN_VERBS" ] || fail "VACUOUS_SWEEP: verbs_run=$VERBS_RUN < min=$MIN_VERBS"; [ "$NOT_MEASURED" -eq 0 ] || fail "VACUOUS_UNMEASURED: not_measured=$NOT_MEASURED > 0"
for unsup in embed rerank; do u_out="$SCRATCH_DIR/${unsup}.out"; u_err="$SCRATCH_DIR/${unsup}.err"; urc=0; run_scoped "$u_out" "$u_err" "$APR_BIN_PATH" "$unsup" "$MODEL" || urc=$?; { ! check_oom_events || [ "$urc" -eq 137 ]; } && { OOM_KILLS=$((OOM_KILLS + 1)); fail "OOM_KILLED: verb=$unsup rc=$urc"; }; [ "$urc" -eq 124 ] && fail "TIMEOUT: verb=$unsup rc=124"; grep -iq "panicked at" "$u_out" "$u_err" && fail "ERROR_OR_PANIC_OUTPUT: verb=$unsup"; [ "$urc" -eq 6 ] || fail "WRONG_UNSUPPORTED_RC: $unsup rc=$urc expected=6"; grep -q "NOT_SUPPORTED" "$u_out" "$u_err" || fail "MISSING_NOT_SUPPORTED: $unsup"; grep -q "Flag ignored" "$u_out" "$u_err" && fail "FLAG_IGNORED: $unsup"; done
POST_KB="$(disk_free_kb)"; DISK_DELTA_MB=$(( (PRE_KB - POST_KB) / 1024 )); [ "$DISK_DELTA_MB" -le 50 ] || fail "DISK_DELTA_EXCEEDED: ${DISK_DELTA_MB}MB > 50MB"
RECEIPT="$OUT_DIR/canary-${HOST}.json"
rm -f "${RECEIPT}.tmp" "${RECEIPT}.sha256.tmp"
printf '{"host":"%s","binary_build_sha":"%s","git_head_sha":"%s","verbs_run":%d,"not_measured":%d,"oom_kill":%d,"disk_delta_mb":%d,"status":"PASS"}\n' "$HOST" "$BIN_SHA" "$HEAD_SHA" "$VERBS_RUN" "$NOT_MEASURED" "$OOM_KILLS" "$DISK_DELTA_MB" > "${RECEIPT}.tmp"
mv -f "${RECEIPT}.tmp" "$RECEIPT"; sha256sum "$RECEIPT" > "${RECEIPT}.sha256.tmp"; mv -f "${RECEIPT}.sha256.tmp" "${RECEIPT}.sha256"; WROTE_RECEIPT=1; echo "CANARY PASS [$HOST] verbs_run=$VERBS_RUN not_measured=$NOT_MEASURED sha=$BIN_SHA"
