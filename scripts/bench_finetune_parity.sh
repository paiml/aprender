#!/usr/bin/env bash
# bench_finetune_parity.sh — Interleaved A/B finetune speed & VRAM parity harness
# comparing `apr finetune` vs `unsloth` (fallback `pytorch+peft`) via ephemeral `uv run`.
# Pure bash/awk/jq. Zero global Python installs. Supports --verify-harness, --verify-receipt, --self-test.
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

# Validates a fine-tune parity receipt JSON fail-closed (#8016 FT-B1).
verify_receipt() {
    local file="$1" min_ratio="${2:-1.0}" err_msg ratio
    if [ ! -f "$file" ] || [ ! -s "$file" ]; then
        printf 'FAIL: receipt missing or empty: %s\n' "$file" >&2; return 1
    fi
    if ! jq -e 'type == "object"' "$file" >/dev/null 2>&1; then
        printf 'FAIL: invalid JSON object in %s\n' "$file" >&2; return 1
    fi
    err_msg="$(jq -r --arg min_r "$min_ratio" '
        def bad_sha: (type != "string") or (test("^[0-9a-f]{40}$") | not);
        def bad_pos_int: (type != "number") or (. <= 0) or ((. | floor) != .);
        def bad_pos_num: (type != "number") or (isnan) or (isinfinite) or (. <= 0);
        def bad_mods: (type != "array") or (length == 0) or (any(.[]; (type != "string") or (length == 0)));
        if (.apr | type) != "object" or (.rival | type) != "object" then "missing required apr or rival object"
        elif (.apr.commit_sha | bad_sha) or (.rival.commit_sha | bad_sha) then "invalid commit_sha: must be 40-char lowercase hex"
        elif (.apr.target_modules | bad_mods) or (.rival.target_modules | bad_mods) then "invalid target_modules: must be non-empty array of strings"
        elif (.apr.lora_rank | bad_pos_int) or (.rival.lora_rank | bad_pos_int) then "invalid lora_rank: must be positive integer"
        elif (.apr.seq_len | bad_pos_int) or (.rival.seq_len | bad_pos_int) then "invalid seq_len: must be positive integer"
        elif (.apr.final_loss | bad_pos_num) or (.rival.final_loss | bad_pos_num) then "measurement_error: invalid_loss (final_loss must be finite > 0)"
        elif (.apr.tokens_per_sec | bad_pos_num) or (.rival.tokens_per_sec | bad_pos_num) then "measurement_error: invalid tokens_per_sec (must be finite > 0)"
        elif ((.apr.target_modules | unique) != (.rival.target_modules | unique)) then "target_modules mismatch"
        elif (.apr.lora_rank != .rival.lora_rank) then "lora_rank mismatch"
        elif (.apr.seq_len != .rival.seq_len) then "seq_len mismatch"
        elif ((.apr.lora_alpha != null or .rival.lora_alpha != null) and (.apr.lora_alpha != .rival.lora_alpha)) then "lora_alpha mismatch"
        elif ((.apr.batch_size != null or .rival.batch_size != null) and (.apr.batch_size != .rival.batch_size)) then "batch_size mismatch"
        elif ((.apr.dtype != null or .rival.dtype != null) and (.apr.dtype != .rival.dtype)) then "dtype mismatch"
        elif (((.apr.final_loss - .rival.final_loss) | fabs) / .rival.final_loss * 100.0) > 5.0 then "G3 convergence mismatch: eval loss delta exceeds 5.0%"
        elif (.apr.tokens_per_sec < (.rival.tokens_per_sec * ($min_r | tonumber))) then "throughput ratio below threshold"
        else "OK" end
    ' "$file")"
    if [ "$err_msg" != "OK" ]; then
        printf 'FAIL: %s (%s)\n' "$err_msg" "$file" >&2; return 1
    fi
    ratio="$(jq -r '(.apr.tokens_per_sec / .rival.tokens_per_sec)' "$file" | awk '{ printf "%.3f", $1 }')"
    printf 'PASS: %s (eligible=true, speed_ratio=%sx)\n' "$file" "$ratio"
    return 0
}

run_self_test() {
    local td sha="0123456789abcdef0123456789abcdef01234567"
    mkdir -p "${TMPDIR:-/mnt/nvme-raid0/tmp}"
    td=$(mktemp -d "${TMPDIR:-/mnt/nvme-raid0/tmp}/ft-parity-verify.XXXXXX")
    SCRATCH+=("$td")

    # Existing emit_receipt harness checks (1..3)
    emit_receipt "cuda_x64" "unsloth" "1250.0" "1000.0" "4200" "5100" "$td/ok.json"
    jq -e '.schema == "parity-ft-v1" and .speed_ratio == 1.25 and .state == "MEASURED"' "$td/ok.json" >/dev/null \
        || die "verify: valid receipt check failed"
    if emit_receipt "cuda_x64" "unsloth" "0" "1000.0" "4200" "5100" "$td/zero.json" 2>/dev/null; then
        die "verify: expected failure on zero apr_tok_s"
    fi
    if emit_receipt "cuda_x64" "unsloth" "NaN" "1000.0" "4200" "5100" "$td/nan.json" 2>/dev/null; then
        die "verify: expected failure on NaN apr_tok_s"
    fi

    # Fail-closed --verify-receipt checks (4..13)
    t() {
        local name="$1" want="$2" expect="$3" json="$4" rc=0 out
        printf '%s\n' "$json" > "$td/$name.json"
        out="$(verify_receipt "$td/$name.json" 1.0 2>&1)" || rc=$?
        [ "$rc" -eq "$want" ] || die "self-test $name: rc=$rc want $want ($out)"
        grep -qE "$expect" <<<"$out" || die "self-test $name: output '$out' missing /$expect/"
    }
    t valid_pass 0 '^PASS:.*eligible=true' \
        "{\"apr\":{\"commit_sha\":\"$sha\",\"target_modules\":[\"q_proj\",\"v_proj\"],\"lora_rank\":16,\"seq_len\":512,\"final_loss\":1.42,\"tokens_per_sec\":120.5},\"rival\":{\"commit_sha\":\"$sha\",\"target_modules\":[\"q_proj\",\"v_proj\"],\"lora_rank\":16,\"seq_len\":512,\"final_loss\":1.40,\"tokens_per_sec\":115.0}}"
    t reordered_mods 0 '^PASS:.*eligible=true' \
        "{\"apr\":{\"commit_sha\":\"$sha\",\"target_modules\":[\"v_proj\",\"q_proj\"],\"lora_rank\":16,\"seq_len\":512,\"final_loss\":1.42,\"tokens_per_sec\":120.0},\"rival\":{\"commit_sha\":\"$sha\",\"target_modules\":[\"q_proj\",\"v_proj\"],\"lora_rank\":16,\"seq_len\":512,\"final_loss\":1.41,\"tokens_per_sec\":115.0}}"
    t mismatch_mods 1 'target_modules mismatch' \
        "{\"apr\":{\"commit_sha\":\"$sha\",\"target_modules\":[\"q_proj\"],\"lora_rank\":16,\"seq_len\":512,\"final_loss\":1.42,\"tokens_per_sec\":120.0},\"rival\":{\"commit_sha\":\"$sha\",\"target_modules\":[\"q_proj\",\"v_proj\"],\"lora_rank\":16,\"seq_len\":512,\"final_loss\":1.41,\"tokens_per_sec\":115.0}}"
    t zero_loss 1 'invalid_loss' \
        "{\"apr\":{\"commit_sha\":\"$sha\",\"target_modules\":[\"q_proj\"],\"lora_rank\":16,\"seq_len\":512,\"final_loss\":0,\"tokens_per_sec\":120.0},\"rival\":{\"commit_sha\":\"$sha\",\"target_modules\":[\"q_proj\"],\"lora_rank\":16,\"seq_len\":512,\"final_loss\":1.41,\"tokens_per_sec\":115.0}}"
    t nan_loss 1 'invalid_loss' \
        "{\"apr\":{\"commit_sha\":\"$sha\",\"target_modules\":[\"q_proj\"],\"lora_rank\":16,\"seq_len\":512,\"final_loss\":\"NaN\",\"tokens_per_sec\":120.0},\"rival\":{\"commit_sha\":\"$sha\",\"target_modules\":[\"q_proj\"],\"lora_rank\":16,\"seq_len\":512,\"final_loss\":1.41,\"tokens_per_sec\":115.0}}"
    t neg_loss 1 'invalid_loss' \
        "{\"apr\":{\"commit_sha\":\"$sha\",\"target_modules\":[\"q_proj\"],\"lora_rank\":16,\"seq_len\":512,\"final_loss\":-0.5,\"tokens_per_sec\":120.0},\"rival\":{\"commit_sha\":\"$sha\",\"target_modules\":[\"q_proj\"],\"lora_rank\":16,\"seq_len\":512,\"final_loss\":1.41,\"tokens_per_sec\":115.0}}"
    t short_sha 1 'invalid commit_sha' \
        "{\"apr\":{\"commit_sha\":\"deadbeef\",\"target_modules\":[\"q_proj\"],\"lora_rank\":16,\"seq_len\":512,\"final_loss\":1.42,\"tokens_per_sec\":120.0},\"rival\":{\"commit_sha\":\"$sha\",\"target_modules\":[\"q_proj\"],\"lora_rank\":16,\"seq_len\":512,\"final_loss\":1.41,\"tokens_per_sec\":115.0}}"
    t slow_apr 1 'throughput ratio below threshold' \
        "{\"apr\":{\"commit_sha\":\"$sha\",\"target_modules\":[\"q_proj\"],\"lora_rank\":16,\"seq_len\":512,\"final_loss\":1.42,\"tokens_per_sec\":80.0},\"rival\":{\"commit_sha\":\"$sha\",\"target_modules\":[\"q_proj\"],\"lora_rank\":16,\"seq_len\":512,\"final_loss\":1.41,\"tokens_per_sec\":115.0}}"
    t empty_json 1 'missing required apr or rival' '{}'
    local missing_rc=0 missing_out
    missing_out="$(verify_receipt "$td/does_not_exist.json" 1.0 2>&1)" || missing_rc=$?
    [ "$missing_rc" -eq 1 ] || die "self-test missing_file: rc=$missing_rc want 1"
    grep -qE 'missing or empty' <<<"$missing_out" || die "self-test missing_file: unexpected output $missing_out"

    printf 'bench_finetune_parity --self-test: PASS (13/13)\n'
    exit 0
}

HOST_CELL="cuda_x64"
COMPARATOR="unsloth"
APR_CMD=""
REF_CMD=""
OUT_FILE=""
VERIFY_FILE=""
MIN_RATIO="1.0"
while [ $# -gt 0 ]; do
    case "$1" in
        --verify-harness|--self-test) run_self_test ;;
        --verify-receipt) VERIFY_FILE="${2:-}"; shift 2 ;;
        --min-ratio) MIN_RATIO="${2:-}"; shift 2 ;;
        --cell) HOST_CELL="${2:-}"; shift 2 ;;
        --comparator) COMPARATOR="${2:-}"; shift 2 ;;
        --apr-cmd) APR_CMD="${2:-}"; shift 2 ;;
        --ref-cmd) REF_CMD="${2:-}"; shift 2 ;;
        --out) OUT_FILE="${2:-}"; shift 2 ;;
        -h|--help)
            printf 'Usage: %s --cell <hw_cell> --out <receipt.json> [--comparator unsloth|pytorch] [--apr-cmd ...] [--ref-cmd ...] | --verify-receipt <json> [--min-ratio <f64>] | --self-test | --verify-harness\n' "$0"
            exit 0
            ;;
        *) die "unknown argument: $1" ;;
    esac
done

if [ -n "$VERIFY_FILE" ]; then
    verify_receipt "$VERIFY_FILE" "$MIN_RATIO"
    exit $?
fi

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
