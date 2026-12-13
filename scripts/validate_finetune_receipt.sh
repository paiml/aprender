#!/usr/bin/env bash
# validate_finetune_receipt.sh - validate finetune receipt JSON via pv shape-validate (#8637 F3).
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SHAPES="${FINETUNE_RECEIPT_SHAPES:-$SCRIPT_DIR/finetune-receipt-shapes.yaml}"
NS="https://ont.paiml.dev/v1alpha1/finetune#"
WORK_DIR=""

cleanup() {
    if [ -n "${WORK_DIR:-}" ] && [ -d "${WORK_DIR:-}" ]; then
        rm -f -- "$WORK_DIR"/*.nt "$WORK_DIR"/*.json
        rmdir -- "$WORK_DIR" 2>/dev/null || true
    fi
}
trap cleanup EXIT

usage() { printf 'usage: %s <receipt.json> | --self-test\n' "$0"; }

resolve_pv() {
    if [ -n "${PV:-}" ]; then printf '%s\n' "$PV"; return 0; fi
    if command -v pv >/dev/null 2>&1; then command -v pv; return 0; fi
    printf 'error: pv binary not found on PATH (set PV=/path/to/pv)\n' >&2
    return 2
}

json_to_nt() {
    jq -r --arg ns "$NS" '
        ("https://ont.paiml.dev/v1alpha1/finetune/receipt/" + ((.recipe_sha256 // "unknown") | gsub("[^A-Za-z0-9_-]"; ""))) as $s |
        def esc: gsub("\\\\"; "\\\\") | gsub("\""; "\\\"") | gsub("\n"; "\\n") | gsub("\r"; "\\r") | gsub("\t"; "\\t");
        def lit($p; $v): if $v == null then empty else "<\($s)> <\($ns)\($p)> \"\($v | tostring | esc)\" ." end;
        def typed($p; $v; $t): if $v == null then empty else "<\($s)> <\($ns)\($p)> \"\($v | tostring)\"^^<http://www.w3.org/2001/XMLSchema#\($t)> ." end;
        "<\($s)> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <\($ns)FinetuneReceipt> .",
        lit("schema"; .schema), lit("recipeName"; .recipe_name), lit("recipeSha256"; .recipe_sha256),
        lit("method"; .hyperparameters.method // .method),
        typed("seed"; .hyperparameters.seed // .seed; "integer"),
        typed("rank"; .hyperparameters.rank // .rank; "integer"),
        typed("epochs"; .hyperparameters.epochs // .epochs; "integer"),
        typed("learningRate"; .hyperparameters.learning_rate // .learning_rate; "double"),
        typed("maxSeqLen"; .hyperparameters.max_seq_len // .max_seq_len; "integer"),
        typed("quantizeNf4"; (if .hyperparameters.quantize_nf4 != null then .hyperparameters.quantize_nf4 else .quantize_nf4 end); "boolean"),
        lit("aprVersion"; .apr.version // .apr_version), lit("aprCommit"; .apr.commit // .apr_commit),
        lit("lossMaskMode"; .loss_mask_mode // .hyperparameters.loss_mask_mode),
        typed("scoredTokens"; .scored_tokens // .metrics.scored_tokens // .hyperparameters.scored_tokens; "integer"),
        typed("paddedVocabSize"; .padded_vocab_size // .hyperparameters.padded_vocab_size; "integer"),
        ((.target_set // .hyperparameters.target_set // .hyperparameters.target_modules // empty) |
            if type == "array" then .[] else . end | lit("targetSet"; .)),
        typed("alpha"; .alpha // .hyperparameters.alpha // .hyperparameters.lora_alpha; "double"),
        typed("dropout"; .dropout // .hyperparameters.dropout // .hyperparameters.lora_dropout; "double"),
        lit("backend"; .backend // .backend_used // .hyperparameters.backend),
        typed("initialEvalLoss"; .initial_eval_loss // .eval.initial_loss // .metrics.initial_eval_loss; "double"),
        typed("finalEvalLoss"; .final_eval_loss // .eval.final_loss // .metrics.final_eval_loss; "double")
    ' "$1" > "$2"
}

assert_nonempty_graph() {
    local count
    if [ ! -s "$1" ]; then printf 'error: empty graph: %s\n' "$1" >&2; return 1; fi
    count=$(awk '!/^[[:space:]]*(#|$)/ { n++ } END { print n + 0 }' "$1")
    if [ "$count" -le 0 ]; then printf 'error: graph has 0 triples: %s\n' "$1" >&2; return 1; fi
}

plant_fault_final_eval_loss() {
    sed 's|<https://ont\.paiml\.dev/v1alpha1/finetune#finalEvalLoss> "[^"]*"|<https://ont.paiml.dev/v1alpha1/finetune#finalEvalLoss> "-1.0"|g' "$1" > "$2"
    if cmp -s "$1" "$2"; then
        printf 'error: planted-fault pattern did not mutate %sfinalEvalLoss\n' "$NS" >&2
        return 1
    fi
}

run_expect_rc() {
    local want=$1 pv_bin=$2 graph=$3 rc=0
    if "$pv_bin" shape-validate "$graph" --shapes "$SHAPES" >/dev/null 2>&1; then rc=0; else rc=$?; fi
    if [ "$rc" -ne "$want" ]; then
        printf 'error: pv shape-validate on %s exited %s, expected %s\n' "$graph" "$rc" "$want" >&2
        return 1
    fi
}

validate_receipt() {
    local receipt_json=$1 pv_bin nt_file fault_nt
    if [ ! -r "$receipt_json" ]; then printf 'error: cannot read receipt: %s\n' "$receipt_json" >&2; return 2; fi
    if [ ! -r "$SHAPES" ]; then printf 'error: shapes file missing: %s\n' "$SHAPES" >&2; return 2; fi
    pv_bin=$(resolve_pv) || return $?
    WORK_DIR=$(mktemp -d) || return 2
    nt_file="$WORK_DIR/receipt.nt"
    fault_nt="$WORK_DIR/receipt-fault.nt"
    json_to_nt "$receipt_json" "$nt_file" || return $?
    assert_nonempty_graph "$nt_file" || return $?
    "$pv_bin" shape-validate "$nt_file" --shapes "$SHAPES" || return $?
    plant_fault_final_eval_loss "$nt_file" "$fault_nt" || return $?
    run_expect_rc 1 "$pv_bin" "$fault_nt" || return $?
}

self_test() {
    local pv_bin empty_nt valid_json valid_nt fault_nt
    pv_bin=$(resolve_pv) || return $?
    if [ ! -r "$SHAPES" ]; then printf 'FAIL: shapes file missing: %s\n' "$SHAPES" >&2; return 1; fi
    WORK_DIR=$(mktemp -d) || return 2
    empty_nt="$WORK_DIR/empty.nt"; valid_json="$WORK_DIR/valid.json"
    valid_nt="$WORK_DIR/valid.nt"; fault_nt="$WORK_DIR/fault.nt"
    : > "$empty_nt"
    if assert_nonempty_graph "$empty_nt" 2>/dev/null; then printf 'FAIL: empty graph passed\n' >&2; return 1; fi
    run_expect_rc 3 "$pv_bin" "$empty_nt" || return $?
    cat > "$valid_json" <<'JSON'
{"schema":"apr-finetune-receipt-v1","recipe_name":"edge-lora","recipe_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","apr":{"version":"0.76.1","commit":"94ebda867"},"hyperparameters":{"method":"lora","seed":42,"rank":8,"epochs":1,"learning_rate":0.0002,"max_seq_len":512,"quantize_nf4":false},"loss_mask_mode":"assistant_only","scored_tokens":1024,"padded_vocab_size":151936,"target_set":["q_proj","v_proj"],"alpha":16.0,"dropout":0.0,"backend":"cuda","initial_eval_loss":2.45,"final_eval_loss":1.82}
JSON
    ( validate_receipt "$valid_json" ) || return $?
    json_to_nt "$valid_json" "$valid_nt" || return $?
    plant_fault_final_eval_loss "$valid_nt" "$fault_nt" || return $?
    if grep -q 'ft#finalEvalLoss' "$valid_nt"; then printf 'FAIL: short prefix in graph\n' >&2; return 1; fi
    jq 'del(.backend)' "$valid_json" > "$WORK_DIR/missing-backend.json"
    if ( validate_receipt "$WORK_DIR/missing-backend.json" ) >/dev/null 2>&1; then
        printf 'FAIL: missing-backend receipt unexpectedly passed\n' >&2
        return 1
    fi
    printf 'PASS: finetune receipt shape validation self-test (empty=refused, valid=conforms, missing-field=rejected, planted-fault=rejected)\n'
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then usage; exit 0; fi
if [ "${1:-}" = "--self-test" ]; then self_test; exit $?; fi
if [ "$#" -ne 1 ]; then usage >&2; exit 2; fi
validate_receipt "$1"
