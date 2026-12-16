#!/usr/bin/env bash
# bench_finetune_parity.sh — Fine-Tune Parity Receipt Verifier & Harness (#8016 FT-B1).
# Validates apr-vs-rival fine-tuning parity receipts fail-closed using jq + awk (zero Python).
# Usage:
#   bash scripts/bench_finetune_parity.sh --verify-receipt <json> [--min-ratio <f64>]
#   bash scripts/bench_finetune_parity.sh --self-test
#   bash scripts/bench_finetune_parity.sh --help
set -euo pipefail

die() { printf 'bench_finetune_parity: error: %s\n' "$*" >&2; exit 2; }
command -v jq >/dev/null 2>&1 || die "jq is required on PATH"
command -v awk >/dev/null 2>&1 || die "awk is required on PATH"

verify_receipt() {
    local file="$1" min_ratio="${2:-1.0}"
    local err_msg ratio
    if [ ! -f "$file" ] || [ ! -s "$file" ]; then
        printf 'FAIL: receipt missing or empty: %s\n' "$file" >&2
        return 1
    fi
    if ! jq -e 'type == "object"' "$file" >/dev/null 2>&1; then
        printf 'FAIL: invalid JSON object in %s\n' "$file" >&2
        return 1
    fi

    err_msg="$(jq -r --arg min_r "$min_ratio" '
        def bad_sha: (type != "string") or (test("^[0-9a-f]{40}$") | not);
        def bad_pos_int: (type != "number") or (. <= 0) or ((. | floor) != .);
        def bad_pos_num: (type != "number") or (isnan) or (isinfinite) or (. <= 0);
        def bad_mods: (type != "array") or (length == 0) or (any(.[]; (type != "string") or (length == 0)));
        if (.apr | type) != "object" or (.rival | type) != "object" then
            "missing required apr or rival object"
        elif (.apr.commit_sha | bad_sha) or (.rival.commit_sha | bad_sha) then
            "invalid commit_sha: must be 40-char lowercase hex"
        elif (.apr.target_modules | bad_mods) or (.rival.target_modules | bad_mods) then
            "invalid target_modules: must be non-empty array of strings"
        elif (.apr.lora_rank | bad_pos_int) or (.rival.lora_rank | bad_pos_int) then
            "invalid lora_rank: must be positive integer"
        elif (.apr.seq_len | bad_pos_int) or (.rival.seq_len | bad_pos_int) then
            "invalid seq_len: must be positive integer"
        elif (.apr.final_loss | bad_pos_num) or (.rival.final_loss | bad_pos_num) then
            "measurement_error: invalid_loss (final_loss must be finite > 0)"
        elif (.apr.tokens_per_sec | bad_pos_num) or (.rival.tokens_per_sec | bad_pos_num) then
            "measurement_error: invalid tokens_per_sec (must be finite > 0)"
        elif ((.apr.target_modules | unique) != (.rival.target_modules | unique)) then
            "target_modules mismatch: apr=\(.apr.target_modules | unique) vs rival=\(.rival.target_modules | unique)"
        elif (.apr.lora_rank != .rival.lora_rank) then
            "lora_rank mismatch: apr=\(.apr.lora_rank) vs rival=\(.rival.lora_rank)"
        elif (.apr.seq_len != .rival.seq_len) then
            "seq_len mismatch: apr=\(.apr.seq_len) vs rival=\(.rival.seq_len)"
        elif ((.apr.lora_alpha != null or .rival.lora_alpha != null) and (.apr.lora_alpha != .rival.lora_alpha)) then
            "lora_alpha mismatch: apr=\(.apr.lora_alpha) vs rival=\(.rival.lora_alpha)"
        elif ((.apr.batch_size != null or .rival.batch_size != null) and (.apr.batch_size != .rival.batch_size)) then
            "batch_size mismatch: apr=\(.apr.batch_size) vs rival=\(.rival.batch_size)"
        elif ((.apr.dtype != null or .rival.dtype != null) and (.apr.dtype != .rival.dtype)) then
            "dtype mismatch: apr=\(.apr.dtype) vs rival=\(.rival.dtype)"
        elif (((.apr.final_loss - .rival.final_loss) | fabs) / .rival.final_loss * 100.0) > 5.0 then
            "G3 convergence mismatch: eval loss delta exceeds 5.0%"
        elif (.apr.tokens_per_sec < (.rival.tokens_per_sec * ($min_r | tonumber))) then
            "throughput ratio below threshold: apr=\(.apr.tokens_per_sec) < rival=\(.rival.tokens_per_sec) * \($min_r)"
        else
            "OK"
        end
    ' "$file")"

    if [ "$err_msg" != "OK" ]; then
        printf 'FAIL: %s (%s)\n' "$err_msg" "$file" >&2
        return 1
    fi

    ratio="$(jq -r '(.apr.tokens_per_sec / .rival.tokens_per_sec)' "$file" | awk '{ printf "%.3f", $1 }')"
    printf 'PASS: %s (eligible=true, speed_ratio=%sx)\n' "$file" "$ratio"
    return 0
}

self_test() {
    local work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}" td sha
    sha="0123456789abcdef0123456789abcdef01234567"
    mkdir -p "$work_base"
    td="$(mktemp -d "${work_base}/ft-parity-selftest.XXXXXX")"
    trap 'rm -rf -- "${td:-}"' RETURN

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

    printf 'bench_finetune_parity --self-test: PASS (10/10)\n'
    exit 0
}

case "${1:-}" in
    -h|--help)
        printf 'Usage: %s [--verify-receipt <json> [--min-ratio <f64>] | --self-test]\n' "$0"
        exit 0
        ;;
    --self-test|--verify-harness)
        self_test
        ;;
    --verify-receipt)
        shift
        FILE="${1:?--verify-receipt requires path}"; shift
        MIN_RATIO="1.0"
        while [ $# -gt 0 ]; do
            case "$1" in
                --min-ratio) MIN_RATIO="${2:?--min-ratio requires value}"; shift 2 ;;
                *) die "unknown argument: $1" ;;
            esac
        done
        verify_receipt "$FILE" "$MIN_RATIO"
        ;;
    *)
        die "unknown argument: ${1:-<none>} (try --help)"
        ;;
esac
