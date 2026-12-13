#!/usr/bin/env bash
# validate_finetune_receipt.sh - validate finetune receipt JSON via pv shape-validate (#8637 F3).
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SHAPES="${FINETUNE_RECEIPT_SHAPES:-"$SCRIPT_DIR/finetune-receipt-shapes.yaml"}"
NS="https://ont.paiml.dev/v1alpha1/finetune#"
SCRATCH=(); trap 'rm -rf -- "${SCRATCH[@]}"' EXIT

usage() { printf 'usage: %s <receipt.json> | --verify-shapes\n' "$0"; }

resolve_pv() {
    if [ -n "${PV:-}" ] && [ -x "${PV:-}" ]; then return 0; fi
    # shellcheck source=scripts/pv_bin.sh
    . "$SCRIPT_DIR/pv_bin.sh" || return 2
    if [ -z "${PV:-}" ] || [ ! -x "$PV" ]; then
        printf 'error: pv_bin.sh did not resolve an executable PV\n' >&2
        return 2
    fi
}

json_to_nt() {
    jq -r --arg ns "$NS" '
        if type != "object" then halt_error(2) else . end |
        (if (.recipe_sha256 | type) == "string" then (.recipe_sha256 | gsub("[^A-Za-z0-9_-]"; "")) else "unknown" end) as $rid |
        ("https://ont.paiml.dev/v1alpha1/finetune/receipt/" + $rid) as $s |
        def esc: gsub("\\\\"; "\\\\") | gsub("\""; "\\\"") | gsub("\n"; "\\n") | gsub("\r"; "\\r") | gsub("\t"; "\\t");
        def pick($a; $b): if $a != null then $a else $b end;
        def pick3($a; $b; $c): if $a != null then $a elif $b != null then $b else $c end;
        def field($obj; $k): if ($obj | type) == "object" then $obj[$k] else null end;
        def bad($p): "<\($s)> <\($ns)\($p)> \"invalid-json-type\"^^<\($ns)InvalidType> .";
        def lit($p; $v):
            if $v == null then empty
            elif ($v | type) == "string" then "<\($s)> <\($ns)\($p)> \"\($v | esc)\" ."
            else bad($p) end;
        def typed($p; $v; $t):
            if $v == null then empty
            elif $t == "boolean" then
                if ($v | type) == "boolean" then "<\($s)> <\($ns)\($p)> \"\($v | tostring | esc)\"^^<http://www.w3.org/2001/XMLSchema#boolean> ." else bad($p) end
            elif $t == "integer" then
                if ($v | type) == "number" and ($v | isnan | not) and ($v | isinfinite | not) and ($v == ($v | floor)) then "<\($s)> <\($ns)\($p)> \"\($v | tostring | esc)\"^^<http://www.w3.org/2001/XMLSchema#integer> ." else bad($p) end
            elif $t == "double" then
                if ($v | type) == "number" and ($v | isnan | not) and ($v | isinfinite | not) then "<\($s)> <\($ns)\($p)> \"\($v | tostring | esc)\"^^<http://www.w3.org/2001/XMLSchema#double> ." else bad($p) end
            else bad($p) end;
        def targets($v):
            if $v == null then empty
            elif ($v | type) == "array" then ($v[] | if type == "string" then "<\($s)> <\($ns)targetSet> \"\(esc)\" ." else bad("targetSet") end)
            else bad("targetSet") end;
        "<\($s)> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <\($ns)FinetuneReceipt> .",
        lit("schema"; .schema), lit("recipeName"; .recipe_name), lit("recipeSha256"; .recipe_sha256),
        lit("method"; pick(field(.hyperparameters; "method"); .method)),
        typed("seed"; pick(field(.hyperparameters; "seed"); .seed); "integer"),
        typed("rank"; pick(field(.hyperparameters; "rank"); .rank); "integer"),
        typed("epochs"; pick(field(.hyperparameters; "epochs"); .epochs); "integer"),
        typed("learningRate"; pick(field(.hyperparameters; "learning_rate"); .learning_rate); "double"),
        typed("maxSeqLen"; pick(field(.hyperparameters; "max_seq_len"); .max_seq_len); "integer"),
        typed("quantizeNf4"; pick(field(.hyperparameters; "quantize_nf4"); .quantize_nf4); "boolean"),
        lit("aprVersion"; pick(field(.apr; "version"); .apr_version)),
        lit("aprCommit"; pick(field(.apr; "commit"); .apr_commit)),
        lit("lossMaskMode"; pick( .loss_mask_mode; field(.hyperparameters; "loss_mask_mode"))),
        typed("scoredTokens"; pick3(.scored_tokens; field(.metrics; "scored_tokens"); field(.hyperparameters; "scored_tokens")); "integer"),
        typed("paddedVocabSize"; pick(.padded_vocab_size; field(.hyperparameters; "padded_vocab_size")); "integer"),
        targets(pick3(.target_set; field(.hyperparameters; "target_set"); field(.hyperparameters; "target_modules"))),
        typed("alpha"; pick3(.alpha; field(.hyperparameters; "alpha"); field(.hyperparameters; "lora_alpha")); "double"),
        typed("dropout"; pick3(.dropout; field(.hyperparameters; "dropout"); field(.hyperparameters; "lora_dropout")); "double"),
        lit("backend"; pick3(.backend; .backend_used; field(.hyperparameters; "backend"))),
        typed("initialEvalLoss"; pick3(.initial_eval_loss; field(.eval; "initial_loss"); field(.metrics; "initial_eval_loss")); "double"),
        typed("finalEvalLoss"; pick3(.final_eval_loss; field(.eval; "final_loss"); field(.metrics; "final_eval_loss")); "double")
    ' "$1" > "$2"
}

assert_nonempty_graph() {
    local count
    if [ ! -s "$1" ]; then printf 'error: empty graph: %s\n' "$1" >&2; return 1; fi
    count=$(awk '!/^[[:space:]]*(#|$)/ { n++ } END { print n + 0 }' "$1")
    if [ "$count" -le 0 ]; then printf 'error: graph has 0 triples: %s\n' "$1" >&2; return 1; fi
}

plant_fault_final_eval_loss() {
    if grep -q "<${NS}finalEvalLoss>" "$1"; then
        sed 's|<https://ont\.paiml\.dev/v1alpha1/finetune#finalEvalLoss> "[^"]*"|<https://ont\.paiml\.dev/v1alpha1/finetune#finalEvalLoss> "-1.0"|g' "$1" > "$2"
    else
        sed 's|<https://ont\.paiml\.dev/v1alpha1/finetune#rank> "[^"]*"|<https://ont\.paiml\.dev/v1alpha1/finetune#rank> "0"|g' "$1" > "$2"
    fi
    if cmp -s "$1" "$2"; then
        printf 'error: planted-fault pattern did not mutate receipt\n' >&2
        return 1
    fi
}

run_expect_rc() {
    local want=$1 graph=$2 rc=0
    if "$PV" shape-validate "$graph" --shapes "$SHAPES" >/dev/null 2>&1; then rc=0; else rc=$?; fi
    if [ "$rc" -ne "$want" ]; then
        printf 'error: pv shape-validate on %s exited %s, expected %s\n' "$graph" "$rc" "$want" >&2
        return 1
    fi
}

validate_receipt() {
    local receipt_json=$1 d nt_file fault_nt rc=0
    if [ ! -r "$receipt_json" ]; then printf 'error: cannot read receipt: %s\n' "$receipt_json" >&2; return 2; fi
    if [ ! -r "$SHAPES" ]; then printf 'error: shapes file missing: %s\n' "$SHAPES" >&2; return 2; fi
    resolve_pv || return 2
    d=$(mktemp -d) || return 2
    SCRATCH+=("$d")
    nt_file="$d/receipt.nt"; fault_nt="$d/receipt-fault.nt"
    json_to_nt "$receipt_json" "$nt_file" || return 2
    assert_nonempty_graph "$nt_file" || return 1
    "$PV" shape-validate "$nt_file" --shapes "$SHAPES" || rc=$?
    if [ "$rc" -ne 0 ]; then return "$rc"; fi
    plant_fault_final_eval_loss "$nt_file" "$fault_nt" || return 1
    run_expect_rc 1 "$fault_nt" || return 1
}

verify_shapes() {
    local d empty_nt valid_json valid_nt fault_nt rc expr tok
    if [ ! -r "$SHAPES" ]; then printf 'FAIL: shapes file missing: %s\n' "$SHAPES" >&2; return 1; fi
    resolve_pv || return 2
    d=$(mktemp -d) || return 2
    SCRATCH+=("$d")
    empty_nt="$d/empty.nt"; valid_json="$d/valid.json"; valid_nt="$d/valid.nt"; fault_nt="$d/fault.nt"
    : > "$empty_nt"
    if assert_nonempty_graph "$empty_nt" 2>/dev/null; then printf 'FAIL: empty graph passed\n' >&2; return 1; fi
    run_expect_rc 3 "$empty_nt" || return 1
    cat > "$valid_json" <<'JSON'
{"schema":"apr-finetune-receipt-v1","recipe_name":"edge-lora","recipe_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","apr":{"version":"0.76.1","commit":"94ebda867"},"hyperparameters":{"method":"lora","seed":42,"rank":8,"epochs":1,"learning_rate":0.0002,"max_seq_len":512,"quantize_nf4":false},"quantize_nf4":"bad","loss_mask_mode":"assistant_only","scored_tokens":1024,"padded_vocab_size":151936,"target_set":["q_proj","v_proj"],"alpha":16.0,"dropout":0.0,"backend":"cuda","initial_eval_loss":2.45,"final_eval_loss":1.82}
JSON
    validate_receipt "$valid_json" || return 1
    jq '.backend = "wgpu" | del(.initial_eval_loss, .final_eval_loss, .scored_tokens)' "$valid_json" > "$d/wgpu.json"
    validate_receipt "$d/wgpu.json" || return 1
    jq '.backend = "wgpu" | .initial_eval_loss = null | .final_eval_loss = null | .scored_tokens = null' "$valid_json" > "$d/wgpu-null.json"
    validate_receipt "$d/wgpu-null.json" || return 1
    json_to_nt "$valid_json" "$valid_nt" || return 1
    plant_fault_final_eval_loss "$valid_nt" "$fault_nt" || return 1
    if grep -q 'ft#finalEvalLoss' "$valid_nt"; then printf 'FAIL: short prefix in graph\n' >&2; return 1; fi
    for expr in 'del(.backend)' 'del(.final_eval_loss)' '.recipe_name = 123' '.target_set = "q_proj"' '.target_set = [null, "q_proj"]' '.target_set = [123, {}]' '.hyperparameters.quantize_nf4 = "true"' '.hyperparameters.quantize_nf4 = 1' '.hyperparameters.max_seq_len = "42"' '.hyperparameters.max_seq_len = "42\"\n"' '.dropout = 1.0' '.dropout = -0.1' '.alpha = 0.0' '.scored_tokens = 0' '.backend = "wgpu" | .final_eval_loss = -0.1'; do
        jq "$expr" "$valid_json" > "$d/case.json"
        rc=0; if validate_receipt "$d/case.json" >/dev/null 2>&1; then rc=0; else rc=$?; fi
        if [ "$rc" -ne 1 ]; then printf 'FAIL: case (%s) exited %s, expected 1\n' "$expr" "$rc" >&2; return 1; fi
    done
    for tok in Infinity -Infinity NaN 1e500; do
        awk -v tok="$tok" '{ sub(/"alpha":16\.0/, "\"alpha\":" tok); print }' "$valid_json" > "$d/case.json"
        rc=0; if validate_receipt "$d/case.json" >/dev/null 2>&1; then rc=0; else rc=$?; fi
        if [ "$rc" -ne 1 ] && [ "$rc" -ne 2 ]; then printf 'FAIL: non-finite (%s) exited %s, expected 1 or 2\n' "$tok" "$rc" >&2; return 1; fi
    done
    printf '{bad json\n' > "$d/bad.json"
    rc=0; if validate_receipt "$d/bad.json" >/dev/null 2>&1; then rc=0; else rc=$?; fi
    if [ "$rc" -ne 2 ]; then printf 'FAIL: malformed JSON exited %s, expected 2\n' "$rc" >&2; return 1; fi
    printf 'PASS: finetune receipt shape verification (empty=refused, valid/wgpu=conforms, missing/wrong-types/non-finite/boundaries=rejected-1, malformed=2, planted-fault=rejected)\n'
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    --verify-shapes) verify_shapes; exit $? ;;
    "") usage >&2; exit 2 ;;
    *) if [ "$#" -ne 1 ]; then usage >&2; exit 2; fi; validate_receipt "$1" ;;
esac
