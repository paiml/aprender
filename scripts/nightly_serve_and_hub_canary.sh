#!/usr/bin/env bash
# nightly_serve_and_hub_canary.sh — Resident serve + zero-bandwidth Hub canary (F-UMD-06 / CAN-04)
set -euo pipefail

SELF="$0"; MODEL=""; HF_REF="hf://local/fixture:UD-Q4_K_M@abcdef1"
INJECT_NO_GRAPH=0; OUT_DIR="${TMPDIR:-/mnt/nvme-raid0/tmp}/serve-canary-out"
APR_BIN="${APR_BIN:-apr}"; CURL_BIN="${SERVE_CURL_BIN:-curl}"
SCOPE_MODE="${SERVE_SCOPE_MODE:-systemd}"; UNSHARE_MODE="${HUB_UNSHARE_MODE:-unshare}"
HF_ENDPOINT="${HF_ENDPOINT:-http://127.0.0.1:18080}"; MEM_CAP="${SERVE_MEM_CAP:-20G}"

fail() { echo "FAIL [serve-hub] $1" >&2; exit 1; }
metric_val() { awk -v k="$1" '$1==k{print $2+0; f=1; exit} END{if(!f) print 0}' "$2"; }
read_vram() {
  if [ -n "${SERVE_VRAM_CMD:-}" ]; then bash -c "$SERVE_VRAM_CMD"
  else nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk 'NR==1{print $1+0}'; fi
}

run_selftest() {
  local work_root="${TMPDIR:-/mnt/nvme-raid0/tmp}" work fake_apr fake_curl fake_vram traps=0
  install -d "$work_root"; work="$(mktemp -d "$work_root/serve-selftest-XXXXXX")"
  trap 'if [ -n "${work:-}" ] && [ "$work" != "/" ] && [ -d "$work" ]; then find "$work" -mindepth 1 -delete 2>/dev/null || true; rmdir "$work" 2>/dev/null || true; fi' EXIT
  fake_apr="$work/apr.sh"; fake_curl="$work/curl.sh"; fake_vram="$work/vram.sh"
  cat > "$fake_apr" <<'EOF'
#!/usr/bin/env bash
case "${1:-}" in
  serve)
    rf=""; no_g=0; shift
    while [ $# -gt 0 ]; do case "$1" in --ready-file) rf="$2"; shift 2 ;; --no-cuda-graph) no_g=1; shift ;; *) shift ;; esac; done
    printf '{"url":"http://127.0.0.1:18081","no_graph":%d}\n' "$no_g" > "$rf"
    printf '%d\n' "$no_g" > "${MOCK_STATE}/no_graph"; printf '0\n' > "${MOCK_STATE}/reqs"
    sleep 30 & wait ;;
  chat|code|mcp)
    if [ "${1}" != "mcp" ] || [ "${MOCK_DROP_REQ:-0}" != "1" ]; then : > "${MOCK_STATE}/req_${1}"; fi
    exit 0 ;;
  pull|run|inspect|eval) exit 0 ;;
esac
EOF
  cat > "$fake_curl" <<'EOF'
#!/usr/bin/env bash
url="${!#}"
case "$url" in
  */health) echo "ok" ;;
  */metrics)
    r="$(find "${MOCK_STATE}" -maxdepth 1 -name 'req_*' | wc -l)"
    ng="$(cat "${MOCK_STATE}/no_graph" 2>/dev/null || echo 0)"
    g=$(( ng == 1 ? 0 : r * 4 ))
    printf 'apr_requests_total %d\napr_cuda_graph_replays_total %d\n' "$r" "$g" ;;
esac
EOF
  cat > "$fake_vram" <<'EOF'
#!/usr/bin/env bash
n="$(cat "${MOCK_STATE}/vcall" 2>/dev/null || echo 0)"; printf '%d\n' $((n + 1)) > "${MOCK_STATE}/vcall"
[ "$n" -eq 0 ] && echo "10000" || echo "${MOCK_VRAM_AFTER:-10100}"
EOF
  chmod +x "$fake_apr" "$fake_curl" "$fake_vram"
  local m="$work/m.gguf"; : > "$m"
  run_trap() {
    local name="$1"; shift; local st="$work/st-$name"; install -d "$st"
    if env MOCK_STATE="$st" APR_BIN="$fake_apr" SERVE_CURL_BIN="$fake_curl" SERVE_VRAM_CMD="$fake_vram" \
      SERVE_SCOPE_MODE="direct" HUB_UNSHARE_MODE="direct" "$@" >/dev/null 2>&1; then
      echo "HARNESS_BROKEN: trap '$name' unexpectedly passed!" >&2; exit 1
    fi
    traps=$((traps + 1))
  }
  run_trap "no-cuda-graph" bash "$SELF" --model "$m" --out "$work/o1" --inject-no-cuda-graph
  run_trap "vram-spike" env MOCK_VRAM_AFTER=12000 bash "$SELF" --model "$m" --out "$work/o2"
  run_trap "missing-req" env MOCK_DROP_REQ=1 bash "$SELF" --model "$m" --out "$work/o3"
  run_trap "remote-hf" env HF_ENDPOINT="https://huggingface.co" bash "$SELF" --model "$m" --out "$work/o4"
  local st_ok="$work/st-ok"; install -d "$st_ok"
  env MOCK_STATE="$st_ok" APR_BIN="$fake_apr" SERVE_CURL_BIN="$fake_curl" SERVE_VRAM_CMD="$fake_vram" \
    SERVE_SCOPE_MODE="direct" HUB_UNSHARE_MODE="direct" bash "$SELF" --model "$m" --out "$work/ok" >/dev/null
  test -s "$work/ok/serve-hub-canary.json"
  echo "SERVE-HUB SELF-TEST PASS (${traps}/4 traps rejected)"
  exit 0
}

while [ $# -gt 0 ]; do
  case "$1" in
    --self-test) run_selftest ;;
    --model) MODEL="$2"; shift 2 ;;
    --hf-ref) HF_REF="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --inject-no-cuda-graph) INJECT_NO_GRAPH=1; shift ;;
    *) echo "ERROR: unknown arg: $1" >&2; exit 2 ;;
  esac
done

case "$OUT_DIR" in ""|*..*) fail "INVALID_OUT_DIR" ;; esac
case "$HF_ENDPOINT" in http://127.0.0.1:*|http://localhost:*) ;; *) fail "NON_LOOPBACK_HF_ENDPOINT: $HF_ENDPOINT" ;; esac
[ -n "$MODEL" ] || fail "MISSING_MODEL"

RUN_ROOT="${TMPDIR:-/mnt/nvme-raid0/tmp}"; install -d "$OUT_DIR" "$RUN_ROOT"
RUN_DIR="$(mktemp -d "$RUN_ROOT/serve-canary-XXXXXX")"
SRV_PID=""
cleanup() {
  if [ -n "${SRV_PID:-}" ]; then kill "$SRV_PID" 2>/dev/null || true; wait "$SRV_PID" 2>/dev/null || true; fi
  if [ -n "${RUN_DIR:-}" ] && [ "$RUN_DIR" != "/" ] && [ -d "$RUN_DIR" ]; then
    find "$RUN_DIR" -mindepth 1 -delete 2>/dev/null || true; rmdir "$RUN_DIR" 2>/dev/null || true
  fi
}
trap cleanup EXIT

READY_FILE="$RUN_DIR/ready.json"
SRV_ARGS=(serve run "$MODEL" --port 0 --ready-file "$READY_FILE")
[ "$INJECT_NO_GRAPH" -eq 1 ] && SRV_ARGS+=(--no-cuda-graph)

if [ "$SCOPE_MODE" = "systemd" ]; then
  systemd-run --user --scope --collect -p "MemoryMax=$MEM_CAP" -p MemorySwapMax=0 -p RuntimeMaxSec=900 -- "$APR_BIN" "${SRV_ARGS[@]}" >"$RUN_DIR/srv.out" 2>"$RUN_DIR/srv.err" &
else
  "$APR_BIN" "${SRV_ARGS[@]}" >"$RUN_DIR/srv.out" 2>"$RUN_DIR/srv.err" &
fi
SRV_PID=$!

for _ in $(seq 1 50); do [ -s "$READY_FILE" ] && break; sleep 0.1; done
[ -s "$READY_FILE" ] || fail "SERVE_READY_TIMEOUT"
ENDPOINT="$(awk 'match($0,/"url"[[:space:]]*:[[:space:]]*"[^"]+"/){u=substr($0,RSTART,RLENGTH); sub(/^"url"[[:space:]]*:[[:space:]]*"/,"",u); sub(/"$/,"",u); print u; exit}' "$READY_FILE")"
[ -n "$ENDPOINT" ] || fail "MISSING_ENDPOINT"
"$CURL_BIN" -fsS "${ENDPOINT}/health" >/dev/null || fail "HEALTH_CHECK_FAILED"

"$CURL_BIN" -fsS "${ENDPOINT}/metrics" > "$RUN_DIR/m0.txt"
VRAM0="$(read_vram)"
REQ0="$(metric_val apr_requests_total "$RUN_DIR/m0.txt")"
GR0="$(metric_val apr_cuda_graph_replays_total "$RUN_DIR/m0.txt")"

"$APR_BIN" chat --endpoint "$ENDPOINT" --prompt "ping" >"$RUN_DIR/chat.out" 2>"$RUN_DIR/chat.err" & P1=$!
"$APR_BIN" code --endpoint "$ENDPOINT" -p "ping" >"$RUN_DIR/code.out" 2>"$RUN_DIR/code.err" & P2=$!
"$APR_BIN" mcp --endpoint "$ENDPOINT" >"$RUN_DIR/mcp.out" 2>"$RUN_DIR/mcp.err" & P3=$!
wait "$P1" && wait "$P2" && wait "$P3" || fail "CONCURRENT_CLIENT_FAILED"

"$CURL_BIN" -fsS "${ENDPOINT}/metrics" > "$RUN_DIR/m1.txt"
VRAM1="$(read_vram)"
D_REQ=$(( $(metric_val apr_requests_total "$RUN_DIR/m1.txt") - REQ0 ))
D_GR=$(( $(metric_val apr_cuda_graph_replays_total "$RUN_DIR/m1.txt") - GR0 ))
[ "$D_REQ" -eq 3 ] || fail "DELTA_REQUESTS_MISMATCH: got=$D_REQ expected=3"
[ "$D_GR" -gt 0 ] || fail "NO_CUDA_GRAPH_REPLAYS: delta=$D_GR"
VRAM_DIFF_X100=$(( (VRAM1 - VRAM0) * 100 ))
VRAM_LIM=$(( VRAM0 * 3 ))
if [ "$VRAM0" -gt 0 ] && [ "$VRAM_DIFF_X100" -gt "$VRAM_LIM" ]; then
  fail "VRAM_DELTA_EXCEEDED: before=${VRAM0}MB after=${VRAM1}MB (>3%)"
fi

# Zero-bandwidth Hub check: localhost HF_ENDPOINT pull + --offline inside unshare -rn
HF_ENDPOINT="$HF_ENDPOINT" "$APR_BIN" pull "$HF_REF" >"$RUN_DIR/pull.out" 2>"$RUN_DIR/pull.err" || fail "HUB_LOCAL_PULL_FAILED"
for v in run inspect eval; do
  if [ "$UNSHARE_MODE" = "unshare" ]; then
    unshare -rn -- "$APR_BIN" "$v" "$MODEL" --offline >"$RUN_DIR/off_${v}.out" 2>"$RUN_DIR/off_${v}.err" || fail "OFFLINE_UNSHARE_FAILED: $v"
  else
    "$APR_BIN" "$v" "$MODEL" --offline >"$RUN_DIR/off_${v}.out" 2>"$RUN_DIR/off_${v}.err" || fail "OFFLINE_FAILED: $v"
  fi
done

RECEIPT="$OUT_DIR/serve-hub-canary.json"
printf '{"delta_requests":%d,"delta_cuda_graph_replays":%d,"vram_before_mb":%d,"vram_after_mb":%d,"hf_endpoint":"%s","status":"PASS"}\n' \
  "$D_REQ" "$D_GR" "$VRAM0" "$VRAM1" "$HF_ENDPOINT" > "$RECEIPT"
sha256sum "$RECEIPT" > "${RECEIPT}.sha256"
echo "SERVE-HUB CANARY PASS delta_req=$D_REQ delta_graph=$D_GR vram=${VRAM0}->${VRAM1}MB"
