#!/usr/bin/env bash
# bench_finetune_parity.sh — Interleaved A/B finetune speed & VRAM parity harness (pure bash/awk/jq).
set -euo pipefail
SCRATCH=()
cleanup() { local d; for d in "${SCRATCH[@]}"; do [ -n "$d" ] && rm -rf -- "$d"; done; }
trap cleanup EXIT
die() { printf 'bench_finetune_parity: error: %s\n' "$*" >&2; exit 1; }
is_pos_num() { awk -v v="$1" 'BEGIN { if (v !~ /^[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?$/ || (v + 0) <= 0) exit 1 }'; }
is_pos_int() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }
reconcile_hp() {
    local name="$1" cli="$2" run="$3" is_json="${4:-0}"
    if [ "$run" = "null" ] || [ -z "$run" ]; then printf 'null\n'; return 0; fi
    [ "$cli" = "null" ] && { printf '%s\n' "$run"; return 0; }
    if [ "$is_json" -eq 1 ]; then
        jq -ne --argjson a "$cli" --argjson b "$run" '($a | unique) == ($b | unique)' >/dev/null 2>&1 || die "$name disagreement: CLI=$cli vs run=$run"
    elif [ "$cli" != "$run" ]; then
        die "$name disagreement: CLI=$cli vs run=$run"
    fi
    printf '%s\n' "$run"
}

compute_ratio() {
    is_pos_num "$1" || die "invalid apr_tok_s: '$1'"
    is_pos_num "$2" || die "invalid ref_tok_s: '$2'"
    awk -v a="$1" -v r="$2" 'BEGIN { printf "%.4f\n", (a + 0) / (r + 0) }'
}
emit_receipt() {
    local host_cell="$1" comparator="$2" apr_tps="$3" ref_tps="$4" apr_vram="$5" ref_vram="$6" out_path="$7"
    local apr_sha="${8:-$(git rev-parse HEAD 2>/dev/null || printf '')}" ref_sha="${9:-}"
    local apr_mods="${10:-null}" apr_rank="${11:-null}" apr_seq="${12:-null}" apr_loss="${13:-null}" ref_loss="${14:-null}"
    local ref_mods="${15:-null}" ref_rank="${16:-null}" ref_seq="${17:-null}"
    local ratio state="NOT_MEASURED" am_ok=0 rm_ok=0
    ratio=$(compute_ratio "$apr_tps" "$ref_tps")
    jq -e 'type == "array" and length > 0' <<<"$apr_mods" >/dev/null 2>&1 && am_ok=1 || apr_mods="null"
    jq -e 'type == "array" and length > 0' <<<"$ref_mods" >/dev/null 2>&1 && rm_ok=1 || ref_mods="null"
    is_pos_int "$apr_rank" || apr_rank="null"; is_pos_int "$ref_rank" || ref_rank="null"
    is_pos_int "$apr_seq" || apr_seq="null"; is_pos_int "$ref_seq" || ref_seq="null"
    is_pos_num "$apr_loss" || apr_loss="null"; is_pos_num "$ref_loss" || ref_loss="null"
    is_pos_num "$apr_vram" || apr_vram="null"; is_pos_num "$ref_vram" || ref_vram="null"
    if [ "$am_ok" -eq 1 ] && [ "$rm_ok" -eq 1 ] && [ "$apr_rank" != "null" ] && [ "$ref_rank" != "null" ] && [ "$apr_seq" != "null" ] && [ "$ref_seq" != "null" ] && [ "$apr_loss" != "null" ] && [ "$ref_loss" != "null" ] && [ "$apr_vram" != "null" ] && [ "$ref_vram" != "null" ]; then state="MEASURED"; fi
    jq -n \
        --arg schema "parity-ft-v1" --arg cell "$host_cell" --arg comparator "$comparator" \
        --arg state "$state" --arg apr_sha "$apr_sha" --arg ref_sha "$ref_sha" \
        --argjson am "$apr_mods" --argjson rm "$ref_mods" --argjson ar "$apr_rank" --argjson rr "$ref_rank" \
        --argjson as "$apr_seq" --argjson rs "$ref_seq" --argjson al "$apr_loss" --argjson rl "$ref_loss" \
        --argjson at "$apr_tps" --argjson rt "$ref_tps" --argjson sr "$ratio" --argjson av "$apr_vram" --argjson rv "$ref_vram" \
        '{schema:$schema,cell:$cell,kind:"training",comparator:$comparator,state:$state,apr_commit_sha:$apr_sha,ref_commit_sha:$ref_sha,apr_target_modules:$am,ref_target_modules:$rm,apr_lora_rank:$ar,ref_lora_rank:$rr,apr_seq_len:$as,ref_seq_len:$rs,apr_final_loss:$al,ref_final_loss:$rl,apr_tok_s:$at,ref_tok_s:$rt,speed_ratio:$sr,apr_peak_vram_mb:$av,ref_peak_vram_mb:$rv}' > "$out_path"
}

# Validates a flat parity-ft-v1 receipt JSON fail-closed (#8016 FT-B1).
verify_receipt() {
    local file="$1" min_ratio="${2:-1.0}" err_msg ratio
    [ -f "$file" ] && [ -s "$file" ] || { printf 'FAIL: receipt missing or empty: %s\n' "$file" >&2; return 1; }
    jq -e 'type == "object"' "$file" >/dev/null 2>&1 || { printf 'FAIL: invalid JSON object in %s\n' "$file" >&2; return 1; }
    err_msg="$(jq -r --arg min_r "$min_ratio" '
        def bad_sha: (type != "string") or (length != 40) or (test("^[0-9a-f]{40}\\z") | not) or test("^0{40}\\z");
        def bad_pos_int: (type != "number") or (. <= 0) or ((. | floor) != .);
        def bad_pos_num: (type != "number") or (isnan) or (isinfinite) or (. <= 0);
        def bad_mods: (type != "array") or (length == 0) or (any(.[]; (type != "string") or (length == 0)));
        if .schema != "parity-ft-v1" then "invalid schema: expected parity-ft-v1"
        elif .state != "MEASURED" then "receipt state must be MEASURED (got \(.state))"
        elif (.apr_commit_sha | bad_sha) or (.ref_commit_sha | bad_sha) then "invalid commit_sha: must be non-zero 40-char lowercase hex"
        elif (.apr_target_modules | bad_mods) or (.ref_target_modules | bad_mods) then "invalid target_modules: must be non-empty array of strings"
        elif (.apr_lora_rank | bad_pos_int) or (.ref_lora_rank | bad_pos_int) then "invalid lora_rank: must be positive integer"
        elif (.apr_seq_len | bad_pos_int) or (.ref_seq_len | bad_pos_int) then "invalid seq_len: must be positive integer"
        elif (.apr_final_loss | bad_pos_num) or (.ref_final_loss | bad_pos_num) then "measurement_error: invalid_loss (final_loss must be finite > 0)"
        elif (.apr_tok_s | bad_pos_num) or (.ref_tok_s | bad_pos_num) then "measurement_error: invalid tok_s (must be finite > 0)"
        elif (.apr_peak_vram_mb | bad_pos_num) or (.ref_peak_vram_mb | bad_pos_num) then "measurement_error: invalid peak_vram_mb (must be finite > 0)"
        elif ((.apr_target_modules | unique) != (.ref_target_modules | unique)) then "target_modules mismatch"
        elif (.apr_lora_rank != .ref_lora_rank) then "lora_rank mismatch"
        elif (.apr_seq_len != .ref_seq_len) then "seq_len mismatch"
        elif (((.apr_final_loss - .ref_final_loss) | fabs) / .ref_final_loss * 100.0) > 5.0 then "G3 convergence mismatch: eval loss delta exceeds 5.0%"
        elif (.apr_tok_s < (.ref_tok_s * ($min_r | tonumber))) then "throughput ratio below threshold"
        else "OK" end
    ' "$file")"
    [ "$err_msg" = "OK" ] || { printf 'FAIL: %s (%s)\n' "$err_msg" "$file" >&2; return 1; }
    ratio="$(jq -r '(.apr_tok_s / .ref_tok_s)' "$file" | awk '{ printf "%.3f", $1 }')"
    printf 'PASS: %s (eligible=true, speed_ratio=%sx)\n' "$file" "$ratio"
    return 0
}

run_self_test() {
    local td sha="0123456789abcdef0123456789abcdef01234567" zsha="0000000000000000000000000000000000000000"
    mkdir -p "${TMPDIR:-/mnt/nvme-raid0/tmp}"
    td=$(mktemp -d "${TMPDIR:-/mnt/nvme-raid0/tmp}/ft-parity-verify.XXXXXX")
    SCRATCH+=("$td")

    # Round-trip: emit_receipt with both sides measured -> PASS; missing losses/ref hyperparams/float rank -> NOT_MEASURED & refused.
    emit_receipt "cuda_x64" "unsloth" "1250.0" "1000.0" "4200" "5100" "$td/ok.json" "$sha" "$sha" '["q_proj","v_proj"]' 16 512 "1.42" "1.40" '["q_proj","v_proj"]' 16 512
    jq -e '.schema == "parity-ft-v1" and .speed_ratio == 1.25 and .state == "MEASURED"' "$td/ok.json" >/dev/null || die "verify: valid receipt check failed"
    verify_receipt "$td/ok.json" 1.0 >/dev/null || die "verify: emit_receipt -> verify_receipt round-trip failed"
    emit_receipt "cuda_x64" "unsloth" "1250.0" "1000.0" "4200" "5100" "$td/noloss.json" "$sha" "$sha" '["q_proj","v_proj"]' 16 512 "null" "null" '["q_proj","v_proj"]' 16 512
    jq -e '.state == "NOT_MEASURED" and .apr_final_loss == null' "$td/noloss.json" >/dev/null || die "verify: missing losses must emit NOT_MEASURED"
    if verify_receipt "$td/noloss.json" 1.0 >/dev/null 2>&1; then die "verify: NOT_MEASURED without losses passed"; fi
    emit_receipt "cuda_x64" "unsloth" "1250.0" "1000.0" "4200" "5100" "$td/norefhp.json" "$sha" "$sha" '["q_proj","v_proj"]' 16 512 "1.42" "1.40"
    jq -e '.state == "NOT_MEASURED" and .ref_lora_rank == null and .ref_seq_len == null and .ref_target_modules == null' "$td/norefhp.json" >/dev/null || die "verify: missing ref hyperparams must emit NOT_MEASURED"
    if verify_receipt "$td/norefhp.json" 1.0 >/dev/null 2>&1; then die "verify: NOT_MEASURED without ref hyperparams passed"; fi
    emit_receipt "cuda_x64" "unsloth" "1250.0" "1000.0" "4200" "5100" "$td/floatrank.json" "$sha" "$sha" '["q_proj","v_proj"]' 16.5 512 "1.42" "1.40" '["q_proj","v_proj"]' 16.5 512
    jq -e '.state == "NOT_MEASURED" and .apr_lora_rank == null' "$td/floatrank.json" >/dev/null || die "verify: float rank 16.5 must not emit MEASURED"
    if bash "$0" --lora-rank 16.5 --out "$td/bad.json" --apr-cmd true --ref-cmd true 2>/dev/null; then die "verify: --lora-rank 16.5 CLI must fail"; fi
    if emit_receipt "cuda_x64" "unsloth" "0" "1000.0" "4200" "5100" "$td/zero.json" "$sha" "$sha" 2>/dev/null; then die "verify: zero apr_tok_s passed"; fi
    if emit_receipt "cuda_x64" "unsloth" "NaN" "1000.0" "4200" "5100" "$td/nan.json" "$sha" "$sha" 2>/dev/null; then die "verify: NaN apr_tok_s passed"; fi

    t() {
        local name="$1" want="$2" expect="$3" jq_expr="$4" rc=0 out
        jq "$jq_expr" "$td/ok.json" > "$td/$name.json"
        out="$(verify_receipt "$td/$name.json" 1.0 2>&1)" || rc=$?
        [ "$rc" -eq "$want" ] || die "self-test $name: rc=$rc want $want ($out)"
        grep -qE "$expect" <<<"$out" || die "self-test $name: output '$out' missing /$expect/"
    }
    t reordered_mods 0 '^PASS:.*eligible=true' '.apr_target_modules = ["v_proj","q_proj"]'
    t mismatch_mods  1 'target_modules mismatch' '.apr_target_modules = ["q_proj"]'
    t zero_loss      1 'invalid_loss' '.apr_final_loss = 0'
    t nan_loss       1 'invalid_loss' '.apr_final_loss = "NaN"'
    t neg_loss       1 'invalid_loss' '.apr_final_loss = -0.5'
    t short_sha      1 'invalid commit_sha' '.apr_commit_sha = "deadbeef"'
    t zero_sha       1 'invalid commit_sha' ".apr_commit_sha = \"$zsha\""
    t slow_apr       1 'throughput ratio below threshold' '.apr_tok_s = 800.0'
    t bad_schema     1 'invalid schema' '.schema = "other"'
    t not_measured   1 'state must be MEASURED' '.state = "NOT_MEASURED"'
    t zero_vram      1 'invalid peak_vram_mb' '.apr_peak_vram_mb = 0'
    emit_receipt "cuda_x64" "unsloth" "1250.0" "1000.0" "null" "5100" "$td/novram.json" "$sha" "$sha" '["q_proj","v_proj"]' 16 512 "1.42" "1.40" '["q_proj","v_proj"]' 16 512
    jq -e '.state == "NOT_MEASURED" and .apr_peak_vram_mb == null' "$td/novram.json" >/dev/null || die "verify: missing peak_vram_mb must emit NOT_MEASURED"
    if verify_receipt "$td/novram.json" 1.0 >/dev/null 2>&1; then die "verify: NOT_MEASURED without peak_vram_mb passed"; fi
    local missing_rc=0 missing_out
    missing_out="$(verify_receipt "$td/does_not_exist.json" 1.0 2>&1)" || missing_rc=$?
    [ "$missing_rc" -eq 1 ] || die "self-test missing_file: rc=$missing_rc want 1"
    grep -qE 'missing or empty' <<<"$missing_out" || die "self-test missing_file: unexpected output $missing_out"

    local dis_rc=0 dis_out run_a run_a_nr run_a_nv run_b
    run_a='printf "{\"tok_s\":1250,\"peak_vram_mb\":4200,\"final_loss\":1.42,\"lora_rank\":16,\"seq_len\":512,\"target_modules\":[\"q_proj\",\"v_proj\"]}\n"'
    run_a_nr='printf "{\"tok_s\":1250,\"peak_vram_mb\":4200,\"final_loss\":1.42,\"seq_len\":512,\"target_modules\":[\"q_proj\",\"v_proj\"]}\n"'
    run_a_nv='printf "{\"tok_s\":1250,\"final_loss\":1.42,\"lora_rank\":16,\"seq_len\":512,\"target_modules\":[\"q_proj\",\"v_proj\"]}\n"'
    run_b="printf '{\"tok_s\":1000,\"peak_vram_mb\":5100,\"final_loss\":1.40,\"lora_rank\":16,\"seq_len\":512,\"target_modules\":[\"q_proj\",\"v_proj\"],\"commit_sha\":\"%s\"}\n' \"$sha\""
    dis_out="$(bash "$0" --lora-rank 4 --out "$td/dis.json" --apr-cmd "$run_a" --ref-cmd "$run_b" 2>&1)" || dis_rc=$?
    [ "$dis_rc" -eq 1 ] && grep -qE 'lora_rank disagreement' <<<"$dis_out" || die "self-test cli_disagree: rc=$dis_rc out=$dis_out"
    bash "$0" --lora-rank 4 --out "$td/nr.json" --apr-cmd "$run_a_nr" --ref-cmd "$run_b" >/dev/null
    jq -e '.state == "NOT_MEASURED" and .apr_lora_rank == null' "$td/nr.json" >/dev/null || die "self-test cli_omitted_run_hp: must emit NOT_MEASURED"
    if verify_receipt "$td/nr.json" 1.0 >/dev/null 2>&1; then die "self-test cli_omitted_run_hp: NOT_MEASURED passed"; fi
    bash "$0" --out "$td/nv.json" --apr-cmd "$run_a_nv" --ref-cmd "$run_b" >/dev/null
    jq -e '.state == "NOT_MEASURED" and .apr_peak_vram_mb == null' "$td/nv.json" >/dev/null || die "self-test cli_omitted_vram: must emit NOT_MEASURED"
    if verify_receipt "$td/nv.json" 1.0 >/dev/null 2>&1; then die "self-test cli_omitted_vram: NOT_MEASURED passed"; fi
    printf 'bench_finetune_parity --self-test: PASS (24/24)\n'; exit 0
}

HOST_CELL="cuda_x64"; COMPARATOR="unsloth"; APR_CMD=""; REF_CMD=""
OUT_FILE=""; VERIFY_FILE=""; MIN_RATIO="1.0"
LORA_RANK="null"; SEQ_LEN="null"; TARGET_MODS="null"
REF_LORA_RANK="null"; REF_SEQ_LEN="null"; REF_TARGET_MODS="null"
while [ $# -gt 0 ]; do
    case "$1" in
        --verify-harness|--self-test) run_self_test ;;
        --verify-receipt) VERIFY_FILE="${2:-}"; shift 2 ;;
        --min-ratio) MIN_RATIO="${2:-}"; shift 2 ;;
        --lora-rank) is_pos_int "${2:-}" || die "invalid --lora-rank: must be positive integer"; LORA_RANK="$2"; shift 2 ;;
        --seq-len) is_pos_int "${2:-}" || die "invalid --seq-len: must be positive integer"; SEQ_LEN="$2"; shift 2 ;;
        --target-modules) TARGET_MODS="${2:-null}"; shift 2 ;;
        --ref-lora-rank) is_pos_int "${2:-}" || die "invalid --ref-lora-rank: must be positive integer"; REF_LORA_RANK="$2"; shift 2 ;;
        --ref-seq-len) is_pos_int "${2:-}" || die "invalid --ref-seq-len: must be positive integer"; REF_SEQ_LEN="$2"; shift 2 ;;
        --ref-target-modules) REF_TARGET_MODS="${2:-null}"; shift 2 ;;
        --cell) HOST_CELL="${2:-}"; shift 2 ;;
        --comparator) COMPARATOR="${2:-}"; shift 2 ;;
        --apr-cmd) APR_CMD="${2:-}"; shift 2 ;;
        --ref-cmd) REF_CMD="${2:-}"; shift 2 ;;
        --out) OUT_FILE="${2:-}"; shift 2 ;;
        -h|--help) printf 'Usage: %s --cell <hw_cell> --out <receipt.json> [--comparator unsloth|pytorch] [--apr-cmd ...] [--ref-cmd ...] | --verify-receipt <json> [--min-ratio <f64>] | --self-test | --verify-harness\n' "$0"; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
done

[ -z "$VERIFY_FILE" ] || { verify_receipt "$VERIFY_FILE" "$MIN_RATIO"; exit $?; }

[ -n "$OUT_FILE" ] || die "--out is required"
[ -n "$APR_CMD" ] || die "--apr-cmd is required (e.g. apr finetune --recipe ... --json)"
if [ -z "$REF_CMD" ]; then
    command -v uv >/dev/null 2>&1 || die "uv is required for ephemeral comparator execution (#8016)"
    die "--ref-cmd is required (use 'uv run --with ${COMPARATOR} ...')"
fi

WORK=$(mktemp -d "${TMPDIR:-/mnt/nvme-raid0/tmp}/ft-parity-run.XXXXXX")
SCRATCH+=("$WORK")
bash -c "$APR_CMD" > "$WORK/a.json"
bash -c "$REF_CMD" > "$WORK/b.json"
APR_TPS=$(jq -er '.tok_s' "$WORK/a.json")
REF_TPS=$(jq -er '.tok_s' "$WORK/b.json")
APR_VRAM=$(jq -r '.peak_vram_mb // "null"' "$WORK/a.json")
REF_VRAM=$(jq -r '.peak_vram_mb // "null"' "$WORK/b.json")
APR_LOSS=$(jq -r '.final_loss // "null"' "$WORK/a.json")
REF_LOSS=$(jq -r '.final_loss // "null"' "$WORK/b.json")
TARGET_MODS=$(reconcile_hp "target_modules" "$TARGET_MODS" "$(jq -c '.target_modules // null' "$WORK/a.json")" 1)
LORA_RANK=$(reconcile_hp "lora_rank" "$LORA_RANK" "$(jq -r '.lora_rank // "null"' "$WORK/a.json")")
SEQ_LEN=$(reconcile_hp "seq_len" "$SEQ_LEN" "$(jq -r '.seq_len // "null"' "$WORK/a.json")")
REF_TARGET_MODS=$(reconcile_hp "ref_target_modules" "$REF_TARGET_MODS" "$(jq -c '.target_modules // null' "$WORK/b.json")" 1)
REF_LORA_RANK=$(reconcile_hp "ref_lora_rank" "$REF_LORA_RANK" "$(jq -r '.lora_rank // "null"' "$WORK/b.json")")
REF_SEQ_LEN=$(reconcile_hp "ref_seq_len" "$REF_SEQ_LEN" "$(jq -r '.seq_len // "null"' "$WORK/b.json")")
REF_SHA=$(jq -r '.commit_sha // ""' "$WORK/b.json")
emit_receipt "$HOST_CELL" "$COMPARATOR" "$APR_TPS" "$REF_TPS" "$APR_VRAM" "$REF_VRAM" "$OUT_FILE" "" "$REF_SHA" "$TARGET_MODS" "$LORA_RANK" "$SEQ_LEN" "$APR_LOSS" "$REF_LOSS" "$REF_TARGET_MODS" "$REF_LORA_RANK" "$REF_SEQ_LEN"
printf 'PARITY_FT_STATUS=%s cell=%s comparator=%s out=%s\n' "$(jq -r '.state' "$OUT_FILE")" "$HOST_CELL" "$COMPARATOR" "$OUT_FILE"
