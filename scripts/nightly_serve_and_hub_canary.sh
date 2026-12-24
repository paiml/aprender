#!/usr/bin/env bash
# nightly_serve_and_hub_canary.sh — Resident serve + zero-bandwidth Hub canary (F-UMD-06 / CAN-04a)
set -euo pipefail

MODEL=""; HF_REF="hf://local/fixture:UD-Q4_K_M@abcdef1"
INJECT_NO_GRAPH=0; OUT_DIR="${TMPDIR:-/var/tmp}/serve-canary-out"
APR_BIN="${APR_BIN:-apr}"; CURL_BIN="${SERVE_CURL_BIN:-curl}"
SCOPE_MODE="${SERVE_SCOPE_MODE:-systemd}"; UNSHARE_MODE="${HUB_UNSHARE_MODE:-unshare}"
SYSTEMD_RUN_BIN="${SERVE_SYSTEMD_RUN_BIN:-systemd-run}"
UNSHARE_BIN="${HUB_UNSHARE_BIN:-unshare}"
HF_ENDPOINT="${HF_ENDPOINT:-http://127.0.0.1:18080}"; MEM_CAP="${SERVE_MEM_CAP:-20G}"
READY_POLLS="${SERVE_READY_POLLS:-50}"

fail() { echo "FAIL [serve-hub] $1" >&2; exit 1; }
metric_val() { awk -v k="$1" '$1==k{print $2+0; f=1; exit} END{if(!f) print 0}' "$2"; }
read_vram() { [ -n "${SERVE_VRAM_CMD:-}" ] && bash -c "$SERVE_VRAM_CMD" || nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk 'NR==1{print $1}'; }
safe_rmdir() { [ -n "${1:-}" ] && [ "$1" != "/" ] && [ -d "$1" ] && { find "$1" -mindepth 1 -delete 2>/dev/null || true; rmdir "$1" 2>/dev/null || true; }; }

while [ $# -gt 0 ]; do
  case "$1" in
    --self-test) exec cargo test -p apr-cli --test nightly_serve_and_hub_canary_tests -- --nocapture ;;
    --model) MODEL="$2"; shift 2 ;; --hf-ref) HF_REF="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;; --inject-no-cuda-graph) INJECT_NO_GRAPH=1; shift ;;
    *) echo "ERROR: unknown arg: $1" >&2; exit 2 ;;
  esac
done

case "$OUT_DIR" in ""|*..*) fail "INVALID_OUT_DIR" ;; esac
case "$UNSHARE_MODE" in unshare|direct) ;; *) fail "INVALID_HUB_UNSHARE_MODE: $UNSHARE_MODE" ;; esac
[[ "$HF_ENDPOINT" =~ ^http://(127\.0\.0\.1|localhost):[0-9]{1,5}(/.*)?$ ]] || fail "NON_LOOPBACK_HF_ENDPOINT: $HF_ENDPOINT"
[ -n "$MODEL" ] || fail "MISSING_MODEL"

RUN_ROOT="${TMPDIR:-/var/tmp}"
if [ -d "$OUT_DIR" ]; then [ -O "$OUT_DIR" ] || fail "OUT_DIR_NOT_OWNED: $OUT_DIR"; else install -d "$OUT_DIR"; fi
[ -d "$RUN_ROOT" ] || install -d "$RUN_ROOT"
RUN_DIR="$(mktemp -d "$RUN_ROOT/serve-canary-XXXXXX")"; SRV_PID=""
cleanup() { [ -n "${SRV_PID:-}" ] && { kill "$SRV_PID" 2>/dev/null || true; wait "$SRV_PID" 2>/dev/null || true; }; safe_rmdir "${RUN_DIR:-}"; }
trap cleanup EXIT

READY_FILE="$RUN_DIR/ready.json"; SRV_ARGS=(serve run "$MODEL" --port 0 --ready-file "$READY_FILE")
[ "$INJECT_NO_GRAPH" -eq 1 ] && SRV_ARGS+=(--no-cuda-graph)
if [ "$SCOPE_MODE" = "systemd" ]; then "$SYSTEMD_RUN_BIN" --user --scope --collect -p "MemoryMax=$MEM_CAP" -p MemorySwapMax=0 -p RuntimeMaxSec=900 -- "$APR_BIN" "${SRV_ARGS[@]}" >"$RUN_DIR/srv.out" 2>"$RUN_DIR/srv.err" &
else "$APR_BIN" "${SRV_ARGS[@]}" >"$RUN_DIR/srv.out" 2>"$RUN_DIR/srv.err" & fi
SRV_PID=$!

for _ in $(seq 1 "$READY_POLLS"); do [ -s "$READY_FILE" ] && break; sleep 0.1; done
[ -s "$READY_FILE" ] || fail "SERVE_READY_TIMEOUT"
ENDPOINT="$(awk 'match($0,/"url"[[:space:]]*:[[:space:]]*"[^"]+"/){u=substr($0,RSTART,RLENGTH); sub(/^"url"[[:space:]]*:[[:space:]]*"/,"",u); sub(/"$/,"",u); print u; exit}' "$READY_FILE")"
[ -n "$ENDPOINT" ] || fail "MISSING_ENDPOINT"
"$CURL_BIN" -fsS "${ENDPOINT}/health" >/dev/null || fail "HEALTH_CHECK_FAILED"
"$CURL_BIN" -fsS "${ENDPOINT}/metrics" > "$RUN_DIR/m0.txt"
VRAM0="$(read_vram)"; [[ "$VRAM0" =~ ^[1-9][0-9]*$ ]] || fail "INVALID_VRAM0: '${VRAM0:-empty}'"
REQ0="$(metric_val apr_requests_total "$RUN_DIR/m0.txt")"; GR0="$(metric_val apr_cuda_graph_replays_total "$RUN_DIR/m0.txt")"

"$APR_BIN" chat --endpoint "$ENDPOINT" --prompt "ping" >"$RUN_DIR/chat.out" 2>"$RUN_DIR/chat.err" & P1=$!
"$APR_BIN" code --endpoint "$ENDPOINT" -p "ping" >"$RUN_DIR/code.out" 2>"$RUN_DIR/code.err" & P2=$!
"$APR_BIN" mcp --endpoint "$ENDPOINT" >"$RUN_DIR/mcp.out" 2>"$RUN_DIR/mcp.err" & P3=$!
wait "$P1" && wait "$P2" && wait "$P3" || fail "CONCURRENT_CLIENT_FAILED"

"$CURL_BIN" -fsS "${ENDPOINT}/metrics" > "$RUN_DIR/m1.txt"
VRAM1="$(read_vram)"; [[ "$VRAM1" =~ ^[1-9][0-9]*$ ]] || fail "INVALID_VRAM1: '${VRAM1:-empty}'"
D_REQ=$(( $(metric_val apr_requests_total "$RUN_DIR/m1.txt") - REQ0 )); D_GR=$(( $(metric_val apr_cuda_graph_replays_total "$RUN_DIR/m1.txt") - GR0 ))
[ "$D_REQ" -eq 3 ] || fail "DELTA_REQUESTS_MISMATCH: got=$D_REQ expected=3"
[ "$D_GR" -gt 0 ] || fail "NO_CUDA_GRAPH_REPLAYS: delta=$D_GR"
VRAM_DIFF_X100=$(( (VRAM1 - VRAM0) * 100 )); VRAM_LIM=$(( VRAM0 * 3 ))
[ "$VRAM_DIFF_X100" -lt 0 ] && fail "VRAM_DECREASED_DURING_WINDOW: ${VRAM0}->${VRAM1}MB"
[ "$VRAM_DIFF_X100" -gt "$VRAM_LIM" ] && fail "VRAM_DELTA_EXCEEDED: ${VRAM0}->${VRAM1}MB (>3%)"

HF_ENDPOINT="$HF_ENDPOINT" "$APR_BIN" pull "$HF_REF" >"$RUN_DIR/pull.out" 2>"$RUN_DIR/pull.err" || fail "HUB_LOCAL_PULL_FAILED"
for v in run inspect "eval"; do
  if [ "$UNSHARE_MODE" = "unshare" ]; then "$UNSHARE_BIN" -rn -- "$APR_BIN" "$v" "$MODEL" --offline >"$RUN_DIR/off_${v}.out" 2>"$RUN_DIR/off_${v}.err" || fail "OFFLINE_UNSHARE_FAILED: $v"
  else "$APR_BIN" "$v" "$MODEL" --offline >"$RUN_DIR/off_${v}.out" 2>"$RUN_DIR/off_${v}.err" || fail "OFFLINE_FAILED: $v"; fi
done

RECEIPT="$OUT_DIR/serve-hub-canary.json"
printf '{"delta_requests":%d,"delta_cuda_graph_replays":%d,"vram_before_mb":%d,"vram_after_mb":%d,"hf_endpoint":"%s","status":"PASS"}\n' "$D_REQ" "$D_GR" "$VRAM0" "$VRAM1" "$HF_ENDPOINT" > "$RECEIPT"
sha256sum "$RECEIPT" > "${RECEIPT}.sha256"
echo "SERVE-HUB CANARY PASS delta_req=$D_REQ delta_graph=$D_GR vram=${VRAM0}->${VRAM1}MB"
