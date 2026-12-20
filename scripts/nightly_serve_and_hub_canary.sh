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
read_vram() { [ -n "${SERVE_VRAM_CMD:-}" ] && bash -c "$SERVE_VRAM_CMD" || nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk 'NR==1{print $1}'; }
safe_rmdir() { [ -n "${1:-}" ] && [ "$1" != "/" ] && [ -d "$1" ] && { find "$1" -mindepth 1 -delete 2>/dev/null || true; rmdir "$1" 2>/dev/null || true; }; }
run_selftest() {
  local wr="${TMPDIR:-/mnt/nvme-raid0/tmp}" work fa fc fv traps=0
  install -d "$wr"; work="$(mktemp -d "$wr/serve-st-XXXXXX")"; trap 'safe_rmdir "${work:-}"' EXIT
  fa="$work/apr.sh"; fc="$work/curl.sh"; fv="$work/vram.sh"
  cat > "$fa" <<'EOF'
#!/usr/bin/env bash
case "${1:-}" in
  serve) rf=""; ng=0; shift
    while [ $# -gt 0 ]; do case "$1" in --ready-file) rf="$2"; shift 2 ;; --no-cuda-graph) ng=1; shift ;; *) shift ;; esac; done
    printf '{"url":"http://127.0.0.1:18081"}\n' > "$rf"; printf '%d\n' "$ng" > "${MOCK_STATE}/ng"; sleep 30 & wait ;;
  chat|code|mcp) [ "${1}" != "mcp" ] || [ "${MOCK_DROP_REQ:-0}" != "1" ] && : > "${MOCK_STATE}/req_${1}"; [ "${MOCK_EXTRA_REQ:-0}" = "1" ] && : > "${MOCK_STATE}/req_extra"; exit 0 ;;
  pull|run|inspect|"eval") exit 0 ;;
esac
EOF
  cat > "$fc" <<'EOF'
#!/usr/bin/env bash
case "${!#}" in */health) echo "ok" ;; */metrics) r="$(find "${MOCK_STATE}" -maxdepth 1 -name 'req_*' | wc -l)"; ng="$(cat "${MOCK_STATE}/ng" 2>/dev/null || echo 0)"; printf 'apr_requests_total %d\napr_cuda_graph_replays_total %d\n' "$r" $(( ng == 1 ? 0 : r * 4 )) ;; esac
EOF
  cat > "$fv" <<'EOF'
#!/usr/bin/env bash
n="$(cat "${MOCK_STATE}/vc" 2>/dev/null || echo 0)"; printf '%d\n' $((n + 1)) > "${MOCK_STATE}/vc"
[ "$n" -eq 0 ] && echo "${MOCK_VRAM_BEFORE:-10000}" || echo "${MOCK_VRAM_AFTER:-10250}"
EOF
  chmod +x "$fa" "$fc" "$fv"; local m="$work/m.gguf"; : > "$m"
  run_trap() {
    local nm="$1" expect="$2"; shift 2; local st="$work/st-$nm" out="" rc=0; install -d "$st"
    out="$(env MOCK_STATE="$st" APR_BIN="$fa" SERVE_CURL_BIN="$fc" SERVE_VRAM_CMD="$fv" SERVE_SCOPE_MODE=direct HUB_UNSHARE_MODE=direct "$@" 2>&1)" || rc=$?
    [ "$rc" -ne 0 ] && grep -q "$expect" <<<"$out" || { echo "HARNESS_BROKEN: trap '$nm' rc=$rc expected='$expect' got='$out'" >&2; exit 1; }
    traps=$((traps + 1))
  }
  run_trap "no-cuda-graph" "NO_CUDA_GRAPH_REPLAYS" bash "$SELF" --model "$m" --out "$work/o1" --inject-no-cuda-graph
  run_trap "vram-301pct" "VRAM_DELTA_EXCEEDED" env MOCK_VRAM_BEFORE=10000 MOCK_VRAM_AFTER=10301 bash "$SELF" --model "$m" --out "$work/o2"
  run_trap "vram-neg" "VRAM_DECREASED_DURING_WINDOW" env MOCK_VRAM_BEFORE=10000 MOCK_VRAM_AFTER=8000 bash "$SELF" --model "$m" --out "$work/o11"
  run_trap "vram-zero" "INVALID_VRAM0" env MOCK_VRAM_BEFORE=0 bash "$SELF" --model "$m" --out "$work/o3"; run_trap "vram1-zero" "INVALID_VRAM1" env MOCK_VRAM_AFTER=0 bash "$SELF" --model "$m" --out "$work/o13"
  run_trap "missing-req" "DELTA_REQUESTS_MISMATCH" env MOCK_DROP_REQ=1 bash "$SELF" --model "$m" --out "$work/o4"; run_trap "extra-req" "DELTA_REQUESTS_MISMATCH" env MOCK_EXTRA_REQ=1 bash "$SELF" --model "$m" --out "$work/o12"
  for bad_hf in "https://huggingface.co" "http://localhost:@huggingface.co" "http://127.0.0.1:@evil.example" "http://127.0.0.1:80@evil.example" "http://localhost.evil.com" "http://127x0x0x1:8080" "http://localhost:" "http://127.0.0.1:123456" "https://127.0.0.1:8080"; do run_trap "hf-$traps" "NON_LOOPBACK_HF_ENDPOINT" env HF_ENDPOINT="$bad_hf" bash "$SELF" --model "$m" --out "$work/oh-$traps"; done
  for v_ok in 10000 10250 10300; do local st="$work/st-ok-$v_ok"; install -d "$st"; env MOCK_STATE="$st" MOCK_VRAM_BEFORE=10000 MOCK_VRAM_AFTER="$v_ok" APR_BIN="$fa" SERVE_CURL_BIN="$fc" SERVE_VRAM_CMD="$fv" SERVE_SCOPE_MODE=direct HUB_UNSHARE_MODE=direct bash "$SELF" --model "$m" --out "$work/ok-$v_ok" >/dev/null; grep -q '"status":"PASS"' "$work/ok-$v_ok/serve-hub-canary.json"; done
  echo "SERVE-HUB SELF-TEST PASS (${traps}/16 traps rejected, +0%/+2.5%/+3.0% PASS, +3.01%/neg FAIL)"; exit 0
}
while [ $# -gt 0 ]; do
  case "$1" in --self-test) run_selftest ;; --model) MODEL="$2"; shift 2 ;; --hf-ref) HF_REF="$2"; shift 2 ;; --out) OUT_DIR="$2"; shift 2 ;; --inject-no-cuda-graph) INJECT_NO_GRAPH=1; shift ;; *) echo "ERROR: unknown arg: $1" >&2; exit 2 ;; esac
done
case "$OUT_DIR" in ""|*..*) fail "INVALID_OUT_DIR" ;; esac
[[ "$HF_ENDPOINT" =~ ^http://(127\.0\.0\.1|localhost):[0-9]{1,5}(/.*)?$ ]] || fail "NON_LOOPBACK_HF_ENDPOINT: $HF_ENDPOINT"
[ -n "$MODEL" ] || fail "MISSING_MODEL"
RUN_ROOT="${TMPDIR:-/mnt/nvme-raid0/tmp}"; install -d "$OUT_DIR" "$RUN_ROOT"
RUN_DIR="$(mktemp -d "$RUN_ROOT/serve-canary-XXXXXX")"; SRV_PID=""
cleanup() { [ -n "${SRV_PID:-}" ] && { kill "$SRV_PID" 2>/dev/null || true; wait "$SRV_PID" 2>/dev/null || true; }; safe_rmdir "${RUN_DIR:-}"; }
trap cleanup EXIT
READY_FILE="$RUN_DIR/ready.json"; SRV_ARGS=(serve run "$MODEL" --port 0 --ready-file "$READY_FILE")
[ "$INJECT_NO_GRAPH" -eq 1 ] && SRV_ARGS+=(--no-cuda-graph)
if [ "$SCOPE_MODE" = "systemd" ]; then systemd-run --user --scope --collect -p "MemoryMax=$MEM_CAP" -p MemorySwapMax=0 -p RuntimeMaxSec=900 -- "$APR_BIN" "${SRV_ARGS[@]}" >"$RUN_DIR/srv.out" 2>"$RUN_DIR/srv.err" &
else "$APR_BIN" "${SRV_ARGS[@]}" >"$RUN_DIR/srv.out" 2>"$RUN_DIR/srv.err" & fi
SRV_PID=$!
for _ in $(seq 1 50); do [ -s "$READY_FILE" ] && break; sleep 0.1; done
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
  if [ "$UNSHARE_MODE" = "unshare" ]; then unshare -rn -- "$APR_BIN" "$v" "$MODEL" --offline >"$RUN_DIR/off_${v}.out" 2>"$RUN_DIR/off_${v}.err" || fail "OFFLINE_UNSHARE_FAILED: $v"
  else "$APR_BIN" "$v" "$MODEL" --offline >"$RUN_DIR/off_${v}.out" 2>"$RUN_DIR/off_${v}.err" || fail "OFFLINE_FAILED: $v"; fi
done
RECEIPT="$OUT_DIR/serve-hub-canary.json"; printf '{"delta_requests":%d,"delta_cuda_graph_replays":%d,"vram_before_mb":%d,"vram_after_mb":%d,"hf_endpoint":"%s","status":"PASS"}\n' "$D_REQ" "$D_GR" "$VRAM0" "$VRAM1" "$HF_ENDPOINT" > "$RECEIPT"
sha256sum "$RECEIPT" > "${RECEIPT}.sha256"; echo "SERVE-HUB CANARY PASS delta_req=$D_REQ delta_graph=$D_GR vram=${VRAM0}->${VRAM1}MB"
