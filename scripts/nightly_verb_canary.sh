#!/usr/bin/env bash
# nightly_verb_canary.sh — Zero-Python 3-host nightly exhaustive verb canary (F-UMD-06 / CAN-02)
set -euo pipefail
SELF="$0"; HOST=""; MODEL=""; PROBE_35B=""; OUT_DIR="${TMPDIR:-/mnt/nvme-raid0/tmp}/canary-out"
APR_BIN="${APR_BIN:-apr}"; SCOPE_MODE="${CANARY_SCOPE_MODE:-systemd}"
fail() { echo "FAIL [$HOST] $1" >&2; exit 1; }
safe_rmdir() { [ -n "${1:-}" ] && [ "$1" != "/" ] && [ -d "$1" ] && { find "$1" -mindepth 1 -delete 2>/dev/null || true; rmdir "$1" 2>/dev/null || true; }; }
run_selftest() {
  local wr="${TMPDIR:-/mnt/nvme-raid0/tmp}" w fa out p tr=0
  install -d "$wr"; w="$(mktemp -d "$wr/canary-st-XXXXXX")"; trap 'safe_rmdir "${w:-}"' EXIT
  fa="$w/apr.sh"; out="$w/out"; p="$w/qwen4exp.gguf"; : > "$p"
  cat > "$fa" <<'EOF'
#!/usr/bin/env bash
case "${1:-}" in
  --version) echo "apr 1.0.0 (${FAKE_SHA:-abcdef1})"; exit 0 ;;
  surface) [ "${FAKE_EMPTY_SURFACE:-0}" = "1" ] && echo '[]' || echo '[{"name":"run","category":"ModelExecute"},{"name":"inspect","category":"ModelExecute"}]'; exit 0 ;;
  embed|rerank) echo "NOT_SUPPORTED" >&2; exit "${FAKE_UNSUP_RC:-6}" ;;
  *) if [ "${2:-}" = "--gpu" ]; then [ -n "${FAKE_PROBE_SLEEP:-}" ] && sleep "$FAKE_PROBE_SLEEP"; exit "${FAKE_PROBE_RC:-14}"; fi; [ -n "${FAKE_VERB_RC:-}" ] && exit "$FAKE_VERB_RC"; echo "[apr] ok" >&2; echo "ok"; exit 0 ;;
esac
EOF
  chmod +x "$fa"
  local be=(env APR_BIN="$fa" CANARY_HEAD_SHA=abcdef1 CANARY_SCOPE_MODE=direct CANARY_DISK_FREE_PCT=50 CANARY_DISK_FREE_KB=1048576 CANARY_SCRATCH_ROOT="$w")
  rt() { local nm="$1" ex="$2" o="" rc=0; shift 2; o="$("${be[@]}" "$@" 2>&1)" || rc=$?; [ "$rc" -ne 0 ] && grep -q "$ex" <<<"$o" || { echo "HARNESS_BROKEN: $nm rc=$rc ex=$ex o=$o" >&2; exit 1; }; tr=$((tr + 1)); }
  rt "0-verb" "VACUOUS_SURFACE" env FAKE_EMPTY_SURFACE=1 bash "$SELF" --host jetson --out "$out"; printf 'oom_kill 1\n' > "$w/me"; rt "oom-cg" "OOM_KILLED" env CANARY_CGROUP_EVENTS="$w/me" bash "$SELF" --host jetson --out "$out"
  rt "oom-137" "OOM_KILLED" env FAKE_VERB_RC=137 bash "$SELF" --host jetson --out "$out"; rt "timeout" "TIMEOUT" env FAKE_VERB_RC=124 bash "$SELF" --host jetson --out "$out"
  rt "exit5" "WRONG_EXIT_CODE" env FAKE_PROBE_RC=5 bash "$SELF" --host jetson --probe-35b "$p" --out "$out"; rt "slow" "SLOW_REFUSAL" env FAKE_PROBE_SLEEP=0.15 bash "$SELF" --host jetson --probe-35b "$p" --out "$out"
  rt "stale" "STALE_BINARY" env FAKE_SHA=deadbee bash "$SELF" --host jetson --out "$out"; rt "unsup137" "OOM_KILLED" env FAKE_UNSUP_RC=137 bash "$SELF" --host jetson --out "$out"
  local trace="$w/tr"; rt "lowdisk9" "LOW_DISK" env CANARY_DISK_FREE_PCT=9 CANARY_SCRATCH_TRACE="$trace" bash "$SELF" --host jetson --out "$out"
  local sc; sc="$(cat "$trace")"; [ -n "$sc" ] && [ ! -d "$sc" ] || { echo "HARNESS_BROKEN: leaked $sc" >&2; exit 1; }
  rt "unreach" "UNREACHABLE_HOST" env CANARY_HOST_CHECK_CMD=false bash "$SELF" --host jetson --out "$out"
  rt "diskdelta" "DISK_DELTA_EXCEEDED" env CANARY_DISK_FREE_KB_CMD="if [ -f '$w/dk' ]; then echo 990000; else : > '$w/dk'; echo 1048576; fi" bash "$SELF" --host jetson --out "$out"
  "${be[@]}" CANARY_DISK_FREE_PCT=10 bash "$SELF" --host jetson --probe-35b "$p" --out "$out" >/dev/null
  if ! grep -q '"not_measured":0' "$out/canary-jetson.json"; then echo "HARNESS_BROKEN: not_measured!=0" >&2; exit 1; fi; if ! sha256sum -c "$out/canary-jetson.json.sha256" >/dev/null; then echo "HARNESS_BROKEN: bad sha256" >&2; exit 1; fi
  "${be[@]}" bash "$SELF" --host jetson --out "$w/out2" >/dev/null; if ! grep -q '"not_measured":2' "$w/out2/canary-jetson.json"; then echo "HARNESS_BROKEN: not_measured!=2" >&2; exit 1; fi; echo "SELF-TEST PASS (${tr}/11 traps rejected)"; exit 0
}
while [ $# -gt 0 ]; do
  case "$1" in --self-test) run_selftest ;; --host) HOST="$2"; shift 2 ;; --model) MODEL="$2"; shift 2 ;; --probe-35b) PROBE_35B="$2"; shift 2 ;; --out) OUT_DIR="$2"; shift 2 ;; *) echo "ERROR: unknown arg: $1" >&2; exit 2 ;; esac
done
case "$HOST" in jetson) MEM_CAP="6G" ;; lambda-labs) MEM_CAP="20G" ;; gx10) MEM_CAP="96G" ;; *) echo "ERROR: --host must be jetson|lambda-labs|gx10" >&2; exit 2 ;; esac
case "$OUT_DIR" in ""|*..*) echo "ERROR: invalid --out path" >&2; exit 2 ;; esac
SCRATCH_ROOT="${CANARY_SCRATCH_ROOT:-${TMPDIR:-/mnt/nvme-raid0/tmp}}"
case "$SCRATCH_ROOT" in ""|*..*) echo "ERROR: invalid scratch root" >&2; exit 2 ;; esac
install -d "$OUT_DIR" "$SCRATCH_ROOT"
SCRATCH_DIR="$(mktemp -d "$SCRATCH_ROOT/canary-${HOST}-XXXXXX")"
[ -n "${CANARY_SCRATCH_TRACE:-}" ] && printf '%s\n' "$SCRATCH_DIR" > "$CANARY_SCRATCH_TRACE"
trap 'safe_rmdir "${SCRATCH_DIR:-}"' EXIT
if [ -n "${CANARY_HOST_CHECK_CMD:-}" ]; then bash -c "$CANARY_HOST_CHECK_CMD" >/dev/null 2>&1 || fail "UNREACHABLE_HOST"; fi
HEAD_SHA="${CANARY_HEAD_SHA:-$(git rev-parse --short HEAD 2>/dev/null || echo unknown)}"
BIN_SHA="$("$APR_BIN" --version 2>&1 | awk '{for(i=1;i<=NF;i++){t=$i; gsub(/[^0-9a-f]/,"",t); if(t ~ /^[0-9a-f]{7,40}$/ && length(t)>=7){print t; exit}}}' || true)"
[ -n "$BIN_SHA" ] && [ "$BIN_SHA" = "$HEAD_SHA" ] || fail "STALE_BINARY: binary_sha='${BIN_SHA:-none}' != head_sha='$HEAD_SHA'"
disk_free_pct() { [ -n "${CANARY_DISK_FREE_PCT:-}" ] && printf '%s\n' "$CANARY_DISK_FREE_PCT" || df -Pk "$OUT_DIR" | awk 'NR==2{gsub(/%/,"",$5); print 100-$5}'; }
disk_free_kb() { if [ -n "${CANARY_DISK_FREE_KB_CMD:-}" ]; then bash -c "$CANARY_DISK_FREE_KB_CMD"; elif [ -n "${CANARY_DISK_FREE_KB:-}" ]; then printf '%s\n' "$CANARY_DISK_FREE_KB"; else df -Pk "$OUT_DIR" | awk 'NR==2{print $4}'; fi; }
PRE_PCT="$(disk_free_pct)"; PRE_KB="$(disk_free_kb)"; [ "$PRE_PCT" -ge 10 ] || fail "LOW_DISK: free_pct=${PRE_PCT}% < 10%"
SURFACE_JSON="$("$APR_BIN" surface --json 2>"$SCRATCH_DIR/surface.err" || true)"
VERBS="$(printf '%s\n' "$SURFACE_JSON" | awk '{gsub(/\},\{/,"}\n{"); n=split($0,a,"\n"); for(i=1;i<=n;i++) if(a[i] ~ /"ModelExecute"/ && match(a[i],/"name"[[:space:]]*:[[:space:]]*"[^"]+"/)){v=substr(a[i],RSTART,RLENGTH); sub(/^"name"[[:space:]]*:[[:space:]]*"/,"",v); sub(/"$/,"",v); if(v!="") print v}}')"
VERB_COUNT="$(printf '%s\n' "$VERBS" | awk 'NF{c++} END{print c+0}')"
[ "$VERB_COUNT" -gt 0 ] || fail "VACUOUS_SURFACE: 0 ModelExecute verbs"
check_oom_events() { local ev="${CANARY_CGROUP_EVENTS:-}"; [ -n "$ev" ] && [ -f "$ev" ] && [ "$(awk '$1=="oom_kill"{print $2+0}' "$ev")" -gt 0 ] && return 1; return 0; }
run_scoped() {
  local out_f="$1" err_f="$2" rc=0; shift 2
  if [ "$SCOPE_MODE" = "systemd" ]; then systemd-run --user --scope --collect -p "MemoryMax=$MEM_CAP" -p MemorySwapMax=0 -p RuntimeMaxSec=900 -- "$@" >"$out_f" 2>"$err_f" || rc=$?
  else "$@" >"$out_f" 2>"$err_f" || rc=$?; fi
  return "$rc"
}
VERBS_RUN=0; OOM_KILLS=0; NOT_MEASURED=0
while IFS= read -r verb; do
  [ -n "$verb" ] || continue
  out_f="$SCRATCH_DIR/${verb}.out"; err_f="$SCRATCH_DIR/${verb}.err"; rc=0
  run_scoped "$out_f" "$err_f" "$APR_BIN" "$verb" ${MODEL:+"$MODEL"} || rc=$?
  if ! check_oom_events || [ "$rc" -eq 137 ]; then OOM_KILLS=$((OOM_KILLS + 1)); fail "OOM_KILLED: verb=$verb rc=$rc"; fi
  [ "$rc" -eq 124 ] && fail "TIMEOUT: verb=$verb rc=124"; [ "$rc" -eq 0 ] || fail "VERB_FAILED: verb=$verb rc=$rc"
  grep -q "=== APR Run ===" "$out_f" && fail "STDOUT_POLLUTION: verb=$verb"; grep -Eq "Flag ignored|not yet implemented\. Flag ignored\." "$out_f" "$err_f" && fail "FLAG_IGNORED: verb=$verb"
  if [ -n "$PROBE_35B" ]; then
    t0="$(awk '{printf "%d\n", $1*1000}' /proc/uptime)"; prc=0
    run_scoped "$SCRATCH_DIR/${verb}_p.out" "$SCRATCH_DIR/${verb}_p.err" "$APR_BIN" "$verb" --gpu "$PROBE_35B" || prc=$?
    elapsed=$(( $(awk '{printf "%d\n", $1*1000}' /proc/uptime) - t0 ))
    [ "$prc" -eq 14 ] || fail "WRONG_EXIT_CODE: verb=$verb probe_rc=$prc expected=14"
    [ "$elapsed" -lt 100 ] || fail "SLOW_REFUSAL: verb=$verb elapsed_ms=$elapsed >= 100"
  else NOT_MEASURED=$((NOT_MEASURED + 1)); fi
  VERBS_RUN=$((VERBS_RUN + 1))
done <<< "$VERBS"
for unsup in embed rerank; do
  u_out="$SCRATCH_DIR/${unsup}.out"; u_err="$SCRATCH_DIR/${unsup}.err"; urc=0
  run_scoped "$u_out" "$u_err" "$APR_BIN" "$unsup" ${MODEL:+"$MODEL"} || urc=$?
  if ! check_oom_events || [ "$urc" -eq 137 ]; then OOM_KILLS=$((OOM_KILLS + 1)); fail "OOM_KILLED: verb=$unsup rc=$urc"; fi
  [ "$urc" -eq 124 ] && fail "TIMEOUT: verb=$unsup rc=124"; [ "$urc" -eq 6 ] || fail "WRONG_UNSUPPORTED_RC: $unsup rc=$urc expected=6"
  grep -q "NOT_SUPPORTED" "$u_out" "$u_err" || fail "MISSING_NOT_SUPPORTED: $unsup"; grep -q "Flag ignored" "$u_out" "$u_err" && fail "FLAG_IGNORED: $unsup"
done
POST_KB="$(disk_free_kb)"; DISK_DELTA_MB=$(( (PRE_KB - POST_KB) / 1024 ))
[ "$DISK_DELTA_MB" -le 50 ] || fail "DISK_DELTA_EXCEEDED: ${DISK_DELTA_MB}MB > 50MB"
RECEIPT="$OUT_DIR/canary-${HOST}.json"
printf '{"host":"%s","binary_build_sha":"%s","git_head_sha":"%s","verbs_run":%d,"not_measured":%d,"oom_kill":%d,"disk_delta_mb":%d,"status":"PASS"}\n' "$HOST" "$BIN_SHA" "$HEAD_SHA" "$VERBS_RUN" "$NOT_MEASURED" "$OOM_KILLS" "$DISK_DELTA_MB" > "$RECEIPT"
sha256sum "$RECEIPT" > "${RECEIPT}.sha256"; echo "CANARY PASS [$HOST] verbs_run=$VERBS_RUN not_measured=$NOT_MEASURED sha=$BIN_SHA"
