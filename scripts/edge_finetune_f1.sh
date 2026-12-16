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
    local data_file="$out/train.jsonl" eval_file="$out/eval.jsonl" recipe_file="$out/recipe.yaml"
    printf '{"instruction":"Say hi","response":"Hello"}\n{"instruction":"Count to 2","response":"1, 2"}\n' > "$data_file"
    printf '{"instruction":"Say bye","response":"Goodbye"}\n' > "$eval_file"
    local data_sha q_model q_data q_sha q_eval q_dir
    data_sha=$(sha256sum "$data_file" | awk '{print $1}')
    q_model=$(jq -Rn --arg v "$model" '$v')
    q_data=$(jq -Rn --arg v "$data_file" '$v')
    q_sha=$(jq -Rn --arg v "$data_sha" '$v')
    q_eval=$(jq -Rn --arg v "$eval_file" '$v')
    q_dir=$(jq -Rn --arg v "$out/finetune" '$v')
    cat > "$recipe_file" <<EOF
recipe: apr-recipe-v1
name: edge-finetune-f1
base: $q_model
method: qlora
data:
  train: $q_data
  sha256: $q_sha
eval:
  heldout: $q_eval
seed: 42
training:
  rank: 16
  epochs: 1
  learning_rate: 2e-5
output:
  dir: $q_dir
EOF
    local t0 t1 wall_s rss_kb="" time_log="$out/time.log" err_log="$out/finetune.err" rc=0
    t0=$(date +%s)
    if command -v /usr/bin/time >/dev/null 2>&1; then
        /usr/bin/time -v -o "$time_log" "$APR" finetune --recipe "$recipe_file" >"$out/finetune.log" 2>"$err_log" || rc=$?
        rss_kb=$(awk -F: '/Maximum resident set size/ {gsub(/^[ \t]+/, "", $2); print $2; exit}' "$time_log" 2>/dev/null || true)
    else
        "$APR" finetune --recipe "$recipe_file" >"$out/finetune.log" 2>"$err_log" || rc=$?
        rss_kb=$(awk '/VmHWM:/ {print $2; exit}' /proc/self/status 2>/dev/null || true)
    fi
    t1=$(date +%s)
    wall_s=$((t1 - t0))
    if [ "$rc" -ne 0 ]; then
        printf 'edge-finetune-f1: apr finetune exited %s\n' "$rc" >&2
        if [ -s "$err_log" ]; then
            printf -- '--- stderr (%s) ---\n' "$err_log" >&2
            tail -n 30 "$err_log" >&2
        fi
        if [ -s "$out/finetune.log" ]; then
            printf -- '--- stdout (%s) ---\n' "$out/finetune.log" >&2
            tail -n 30 "$out/finetune.log" >&2
        fi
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
jq -e '.schema == "apr-recipe-receipt-v1" and (.final_eval_loss | type == "number" and . > 0)' "$1" >/dev/null
EOF
    chmod +x "$stub_val"

    # 1 & 2. Happy path + planted-fault failure path (strict --recipe validation)
    cat > "$stub_apr" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
[ $# -eq 3 ] && [ "$1" = "finetune" ] && [ "$2" = "--recipe" ] && [ -r "$3" ] || { echo "error: expected finetune --recipe <file>" >&2; exit 2; }
grep -q '^recipe: apr-recipe-v1$' "$3" || { echo "error: bad recipe schema" >&2; exit 2; }
grep -Eq '^  sha256: "[0-9a-f]{64}"$' "$3" || { echo "error: missing or malformed data.sha256" >&2; exit 2; }
out=$(awk '/^  dir: / {sub(/^  dir: /, ""); print; exit}' "$3" | jq -r '.')
[ -n "$out" ] || { echo "error: missing output.dir" >&2; exit 2; }
mkdir -p "$out"
printf '{"schema":"apr-recipe-receipt-v1","final_eval_loss":%s}\n' "${STUB_LOSS:-0.42}" > "$out/receipt.json"
EOF
    chmod +x "$stub_apr"
    if ! STUB_LOSS=0.42 APR="$stub_apr" FINETUNE_VALIDATOR="$stub_val" bash "$0" --model "$fake_model" --out "$tmp/happy" >/dev/null; then
        die "self-test: happy path failed"
    fi
    if ! jq -e '.id == "edge.m6.finetune_f1" and .state == "MEASURED"' "$tmp/happy/cell-6.json" >/dev/null; then
        die "self-test: happy path cell-6.json invalid"
    fi
    if STUB_LOSS=-1.0 APR="$stub_apr" FINETUNE_VALIDATOR="$stub_val" bash "$0" --model "$fake_model" --out "$tmp/fault" >/dev/null 2>&1; then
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

    # 5. Non-zero APR exit failure path (must propagate failure, print diagnostics & emit NOT_MEASURED cell)
    cat > "$stub_apr" <<'EOF'
#!/usr/bin/env bash
echo "simulated refusal: bad field" >&2
exit 7
EOF
    chmod +x "$stub_apr"
    if APR="$stub_apr" FINETUNE_VALIDATOR="$stub_val" bash "$0" --model "$fake_model" --out "$tmp/nonzero" >"$tmp/nz.out" 2>"$tmp/nz.err"; then
        die "self-test: non-zero APR exit unexpectedly succeeded"
    fi
    if ! grep -Fq "simulated refusal: bad field" "$tmp/nz.err"; then
        die "self-test: non-zero APR exit did not surface stderr diagnostic"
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
