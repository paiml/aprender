#!/usr/bin/env bash
# edge_finetune_f1.sh - #8637 F1 QLoRA finetune recipe runner and self-test.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
VALIDATOR="${FINETUNE_VALIDATOR:-$SCRIPT_DIR/validate_finetune_receipt.sh}"
APR="${APR:-$ROOT/target/release/apr}"

die() { printf 'edge-finetune-f1: %s\n' "$*" >&2; exit 2; }

write_cell() {
    local out=$1 state=$2 val=$3 unit=$4 n=$5 reason=$6
    jq -nc \
        --arg id "edge.m6.finetune_f1" \
        --arg state "$state" \
        --argjson val "$val" \
        --argjson unit "$unit" \
        --argjson n "$n" \
        --argjson reason "$reason" \
        '{id: $id, state: $state, value: $val, unit: $unit, n: $n, median: $val, spread: null, baseline: null, delta_pct: null, reason: $reason}' \
        > "$out/cell-6.json"
}

run_measure() {
    local model=$1 out=$2
    [ -r "$model" ] || die "model not found: $model"
    [ -x "$APR" ] || die "apr binary not executable: $APR"
    [ -n "$out" ] && [ "$out" != "/" ] || die "invalid output dir: $out"
    case "$out" in *..*) die "invalid output dir (..): $out" ;; esac
    rm -rf -- "${out:?}/finetune"
    mkdir -p "${out:?}/finetune"
    local data_file="$out/train.jsonl"
    printf '{"instruction":"Say hi","response":"Hello"}\n{"instruction":"Count to 2","response":"1, 2"}\n' > "$data_file"
    local t0 t1 wall_s rss_kb="" time_log="$out/time.log" rc=0
    t0=$(date +%s)
    if command -v /usr/bin/time >/dev/null 2>&1; then
        /usr/bin/time -v "$APR" finetune "$model" --method qlora --rank 16 --epochs 1 --learning-rate 2e-5 --data "$data_file" --output "$out/finetune" >"$out/finetune.log" 2>"$time_log" || rc=$?
        rss_kb=$(awk -F: '/Maximum resident set size/ {gsub(/^[ \t]+/, "", $2); print $2; exit}' "$time_log" 2>/dev/null || true)
    else
        "$APR" finetune "$model" --method qlora --rank 16 --epochs 1 --learning-rate 2e-5 --data "$data_file" --output "$out/finetune" >"$out/finetune.log" 2>"$time_log" || rc=$?
        rss_kb=$(awk '/VmHWM:/ {print $2; exit}' /proc/self/status 2>/dev/null || true)
    fi
    t1=$(date +%s)
    wall_s=$((t1 - t0))
    if [ "$rc" -ne 0 ]; then
        write_cell "$out" "NOT_MEASURED" "null" "null" 0 '"run_failed"'
        return "$rc"
    fi
    local receipt=""
    receipt=$(find "$out/finetune" -maxdepth 2 -type f -name '*receipt*.json' | head -n 1 || true)
    if [ -z "$receipt" ] || [ ! -s "$receipt" ]; then
        printf 'error: zero finetune receipts emitted in %s\n' "$out/finetune" >&2
        write_cell "$out" "NOT_MEASURED" "null" "null" 0 '"run_failed"'
        return 1
    fi
    if ! bash "$VALIDATOR" "$receipt"; then
        write_cell "$out" "NOT_MEASURED" "null" "null" 0 '"run_failed"'
        return 1
    fi
    printf 'wall_s=%s rss_kb=%s receipt=%s\n' "$wall_s" "${rss_kb:-unknown}" "$receipt"
    write_cell "$out" "MEASURED" "$wall_s" '"s"' 1 "null"
}

self_test() {
    local tmp stub_apr stub_val fake_model
    tmp=$(mktemp -d)
    trap 'rm -rf -- "${tmp:-}"' RETURN
    stub_apr="$tmp/apr"
    stub_val="$tmp/validate.sh"
    fake_model="$tmp/qwen2.5-0.5b.gguf"
    printf 'gguf' > "$fake_model"

    cat > "$stub_val" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
jq -e '.schema == "finetune-receipt-v1" and (.final_eval_loss | type == "number" and . > 0)' "$1" >/dev/null
EOF
    chmod +x "$stub_val"

    # 1. Happy path
    cat > "$stub_apr" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
out=""
data=""
method=""
rank=""
lr=""
while [ $# -gt 0 ]; do
    case "$1" in
        finetune) shift ;;
        --out) echo "error: unexpected argument '--out'" >&2; exit 2 ;;
        --output) out="$2"; shift 2 ;;
        --data) data="$2"; shift 2 ;;
        --method) method="$2"; shift 2 ;;
        --rank) rank="$2"; shift 2 ;;
        --learning-rate) lr="$2"; shift 2 ;;
        --epochs) shift 2 ;;
        --*) echo "error: unexpected flag '$1'" >&2; exit 2 ;;
        *) shift ;;
    esac
done
[ -n "$out" ] && [ -r "$data" ] && [ -n "$method" ] && [ -n "$rank" ] && [ -n "$lr" ] || { echo "error: missing required finetune flags" >&2; exit 2; }
mkdir -p "$out"
printf '{"schema":"finetune-receipt-v1","final_eval_loss":0.42}\n' > "$out/receipt.json"
EOF
    chmod +x "$stub_apr"
    if ! APR="$stub_apr" FINETUNE_VALIDATOR="$stub_val" bash "$0" --model "$fake_model" --out "$tmp/happy" >/dev/null; then
        die "self-test: happy path failed"
    fi
    if ! jq -e '.id == "edge.m6.finetune_f1" and .state == "MEASURED"' "$tmp/happy/cell-6.json" >/dev/null; then
        die "self-test: happy path cell-6.json invalid"
    fi

    # 2. Planted-fault failure path
    cat > "$stub_apr" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
out=""
data=""
method=""
rank=""
lr=""
while [ $# -gt 0 ]; do
    case "$1" in
        finetune) shift ;;
        --out) echo "error: unexpected argument '--out'" >&2; exit 2 ;;
        --output) out="$2"; shift 2 ;;
        --data) data="$2"; shift 2 ;;
        --method) method="$2"; shift 2 ;;
        --rank) rank="$2"; shift 2 ;;
        --learning-rate) lr="$2"; shift 2 ;;
        --epochs) shift 2 ;;
        --*) echo "error: unexpected flag '$1'" >&2; exit 2 ;;
        *) shift ;;
    esac
done
[ -n "$out" ] && [ -r "$data" ] && [ -n "$method" ] && [ -n "$rank" ] && [ -n "$lr" ] || { echo "error: missing required finetune flags" >&2; exit 2; }
mkdir -p "$out"
printf '{"schema":"finetune-receipt-v1","final_eval_loss":-1.0}\n' > "$out/receipt.json"
EOF
    chmod +x "$stub_apr"
    if APR="$stub_apr" FINETUNE_VALIDATOR="$stub_val" bash "$0" --model "$fake_model" --out "$tmp/fault" >/dev/null 2>&1; then
        die "self-test: planted-fault path unexpectedly succeeded"
    fi

    # 3. Missing model failure path
    if APR="$stub_apr" FINETUNE_VALIDATOR="$stub_val" bash "$0" --model "$tmp/missing.gguf" --out "$tmp/missing" >/dev/null 2>&1; then
        die "self-test: missing model path unexpectedly succeeded"
    fi

    # 4. Zero-receipt anti-vacuity failure path
    cat > "$stub_apr" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
exit 0
EOF
    chmod +x "$stub_apr"
    if APR="$stub_apr" FINETUNE_VALIDATOR="$stub_val" bash "$0" --model "$fake_model" --out "$tmp/vacuous" >/dev/null 2>&1; then
        die "self-test: zero-receipt path unexpectedly succeeded"
    fi

    # 5. Non-zero APR exit failure path (must propagate failure & emit NOT_MEASURED cell)
    cat > "$stub_apr" <<'EOF'
#!/usr/bin/env bash
exit 7
EOF
    chmod +x "$stub_apr"
    if APR="$stub_apr" FINETUNE_VALIDATOR="$stub_val" bash "$0" --model "$fake_model" --out "$tmp/nonzero" >/dev/null 2>&1; then
        die "self-test: non-zero APR exit unexpectedly succeeded"
    fi
    if ! jq -e '.id == "edge.m6.finetune_f1" and .state == "NOT_MEASURED" and .reason == "run_failed"' "$tmp/nonzero/cell-6.json" >/dev/null; then
        die "self-test: non-zero APR exit did not write NOT_MEASURED cell-6.json"
    fi

    printf 'edge_finetune_f1.sh --self-test: PASS (5/5)\n'
}

MODEL=""
OUT=""
MODE="run"
while [ $# -gt 0 ]; do
    case "$1" in
        --self-test) MODE="self-test"; shift ;;
        --model) [ $# -ge 2 ] || die "--model needs a value"; MODEL="$2"; shift 2 ;;
        --out) [ $# -ge 2 ] || die "--out needs a value"; OUT="$2"; shift 2 ;;
        *) die "unknown argument: $1" ;;
    esac
done

if [ "$MODE" = "self-test" ]; then
    self_test
    exit 0
fi

[ -n "$MODEL" ] || die "missing --model"
[ -n "$OUT" ] || die "missing --out"
run_measure "$MODEL" "$OUT"
