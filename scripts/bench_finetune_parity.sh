#!/usr/bin/env bash
# bench_finetune_parity.sh — Interleaved A/B finetune speed & VRAM parity harness
# comparing `apr finetune` vs `unsloth` (fallback `pytorch+peft`) via ephemeral `uv run`.
# Pure bash/awk/jq. Zero global Python installs. Supports --verify-harness.
set -euo pipefail

SCRATCH=()
cleanup() {
    local d
    for d in "${SCRATCH[@]}"; do
        [ -n "$d" ] && rm -rf -- "$d"
    done
}
trap cleanup EXIT

die() { printf 'bench_finetune_parity: error: %s\n' "$*" >&2; exit 1; }

# Validates a positive finite decimal number (> 0).
is_pos_num() {
    awk -v v="$1" 'BEGIN {
        if (v !~ /^[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?$/) exit 1
        if ((v + 0) <= 0) exit 1
        exit 0
    }'
}

# Computes apr_tok_s / ref_tok_s with 4 decimal places; fails closed on <= 0 or non-numeric.
compute_ratio() {
    local apr="$1" ref="$2"
    is_pos_num "$apr" || die "invalid apr_tok_s: '$apr'"
    is_pos_num "$ref" || die "invalid ref_tok_s: '$ref'"
    awk -v a="$apr" -v r="$ref" 'BEGIN { printf "%.4f\n", (a + 0) / (r + 0) }'
}

# Emits canonical parity-ft-v1 JSON receipt from measured A/B values.
emit_receipt() {
    local host_cell="$1" comparator="$2" apr_tps="$3" ref_tps="$4" apr_vram="$5" ref_vram="$6" out_path="$7"
    local ratio
    ratio=$(compute_ratio "$apr_tps" "$ref_tps")
    jq -n \
        --arg schema "parity-ft-v1" \
        --arg cell "$host_cell" \
        --arg comparator "$comparator" \
        --arg state "MEASURED" \
        --argjson apr_tok_s "$apr_tps" \
        --argjson ref_tok_s "$ref_tps" \
        --argjson speed_ratio "$ratio" \
        --argjson apr_peak_vram_mb "$apr_vram" \
        --argjson ref_peak_vram_mb "$ref_vram" \
        '{
            schema: $schema,
            cell: $cell,
            kind: "training",
            comparator: $comparator,
            state: $state,
            apr_tok_s: $apr_tok_s,
            ref_tok_s: $ref_tok_s,
            speed_ratio: $speed_ratio,
            apr_peak_vram_mb: $apr_peak_vram_mb,
            ref_peak_vram_mb: $ref_peak_vram_mb
        }' > "$out_path"
}

run_verify_harness() {
    local td
    td=$(mktemp -d "${TMPDIR:-/mnt/nvme-raid0/tmp}/ft-parity-verify.XXXXXX")
    SCRATCH+=("$td")

    # 1. Valid A/B receipt generation and exact ratio calculation
    emit_receipt "cuda_x64" "unsloth" "1250.0" "1000.0" "4200" "5100" "$td/ok.json"
    jq -e '.schema == "parity-ft-v1" and .speed_ratio == 1.25 and .state == "MEASURED"' "$td/ok.json" >/dev/null \
        || die "verify: valid receipt check failed"

    # 2. Zero throughput must fail closed
    if emit_receipt "cuda_x64" "unsloth" "0" "1000.0" "4200" "5100" "$td/zero.json" 2>/dev/null; then
        die "verify: expected failure on zero apr_tok_s"
    fi

    # 3. Non-finite / NaN throughput must fail closed
    if emit_receipt "cuda_x64" "unsloth" "NaN" "1000.0" "4200" "5100" "$td/nan.json" 2>/dev/null; then
        die "verify: expected failure on NaN apr_tok_s"
    fi

    printf 'bench_finetune_parity verify-harness: PASS (3/3)\n'
    exit 0
}

HOST_CELL="cuda_x64"
COMPARATOR="unsloth"
APR_CMD=""
REF_CMD=""
OUT_FILE=""
while [ $# -gt 0 ]; do
    case "$1" in
        --verify-harness) run_verify_harness ;;
        --cell) HOST_CELL="${2:-}"; shift 2 ;;
        --comparator) COMPARATOR="${2:-}"; shift 2 ;;
        --apr-cmd) APR_CMD="${2:-}"; shift 2 ;;
        --ref-cmd) REF_CMD="${2:-}"; shift 2 ;;
        --out) OUT_FILE="${2:-}"; shift 2 ;;
        -h|--help)
            printf 'Usage: %s --cell <hw_cell> --out <receipt.json> [--comparator unsloth|pytorch] [--apr-cmd ...] [--ref-cmd ...] | --verify-harness\n' "$0"
            exit 0
            ;;
        *) die "unknown argument: $1" ;;
    esac
done

[ -n "$OUT_FILE" ] || die "--out is required"
[ -n "$APR_CMD" ] || die "--apr-cmd is required (e.g. apr finetune --recipe ... --json)"
if [ -z "$REF_CMD" ]; then
    command -v uv >/dev/null 2>&1 || die "uv is required for ephemeral comparator execution (#8016)"
    die "--ref-cmd is required (use 'uv run --with ${COMPARATOR} ...')"
fi

WORK=$(mktemp -d "${TMPDIR:-/mnt/nvme-raid0/tmp}/ft-parity-run.XXXXXX")
SCRATCH+=("$WORK")

# Interleaved A/B execution: run A then B and extract tok_s + peak_vram_mb JSON fields.
bash -c "$APR_CMD" > "$WORK/a.json"
bash -c "$REF_CMD" > "$WORK/b.json"

APR_TPS=$(jq -er '.tok_s' "$WORK/a.json")
REF_TPS=$(jq -er '.tok_s' "$WORK/b.json")
APR_VRAM=$(jq -er '.peak_vram_mb // 0' "$WORK/a.json")
REF_VRAM=$(jq -er '.peak_vram_mb // 0' "$WORK/b.json")

emit_receipt "$HOST_CELL" "$COMPARATOR" "$APR_TPS" "$REF_TPS" "$APR_VRAM" "$REF_VRAM" "$OUT_FILE"
printf 'PARITY_FT_STATUS=MEASURED cell=%s comparator=%s out=%s\n' "$HOST_CELL" "$COMPARATOR" "$OUT_FILE"
