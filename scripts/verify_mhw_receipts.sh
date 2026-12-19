#!/usr/bin/env bash
# verify_mhw_receipts.sh — Zero-Python JSON->N-Triples emitter & pv shape-validate gate (MHW-00a2).
# Pmat-Ticket: PMAT-8079
set -u

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
SHAPES="${MHW_SHAPES:-"$REPO_ROOT/contracts/shapes/multi-hardware-parity-v1.yaml"}"
if [ -n "${CONTRACTS_GATE_PV:-}" ]; then
    PV_BIN="$CONTRACTS_GATE_PV"
else
    # shellcheck source=scripts/pv_bin.sh
    . "$REPO_ROOT/scripts/pv_bin.sh" || { echo "FAIL: pv_bin.sh could not resolve pv" >&2; exit 2; }
    PV_BIN="$PV"
fi
declare -a SCRATCH=()
cleanup() { rm -rf -- "${SCRATCH[@]}" || true; }
trap cleanup EXIT

emit_nt() {
    local out_nt="$1" f idx=0 jq_prog
    shift
    if [ "$#" -eq 0 ]; then
        echo "FAIL: anti-vacuity — zero receipt JSON files supplied" >&2
        return 3
    fi
    : >"$out_nt"
    jq_prog=$(mktemp "${TMPDIR:-/mnt/nvme-raid0/tmp/noah}/mhw-jq.XXXXXX") || return 2
    SCRATCH+=("$jq_prog")
    cat >"$jq_prog" <<'JQ'
def esc: tostring | gsub("\\\\"; "\\\\") | gsub("\""; "\\\"") | gsub("\n"; "\\n");
def iri($p): "<https://ont.paiml.dev/v1alpha1/mhw/" + $p + ">";
def s: "<https://ont.paiml.dev/v1alpha1/mhw/r" + $i + ">";
def str($k;$p): if has($k) and .[$k] != null then s+" "+iri($p)+" \""+(.[$k]|esc)+"\" ." else empty end;
def dec($k;$p): if has($k) and .[$k] != null then (if (.[$k]|type) != "number" then error("non-numeric "+$k) else s+" "+iri($p)+" \""+(.[$k]|tostring)+"\"^^<http://www.w3.org/2001/XMLSchema#decimal> ." end) else empty end;
if type != "object" then error("not object") else . end |
(s+" <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> "+iri("ParityReceipt")+" ."),
(if .status == "PASS" then s+" <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> "+iri("PassReceipt")+" ."
 elif .status == "NOT_RUN" then s+" <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> "+iri("NotRunReceipt")+" ." else empty end),
str("backend";"backend"), str("status";"status"), str("apr_sha";"aprSha"), str("receipt_sha256";"receiptSha256"),
str("host";"host"), str("fallback_used";"fallbackUsed"), str("top1_match";"top1Match"),
str("not_run_reason";"notRunReason"), dec("cosine";"cosine"), dec("speedup_vs_llama_cpp";"speedupVsLlamaCpp")
JQ
    for f in "$@"; do
        [ -f "$f" ] || { echo "FAIL: missing $f" >&2; return 2; }
        idx=$((idx+1))
        jq -er --arg i "$idx" -f "$jq_prog" "$f" >>"$out_nt" || { echo "FAIL: invalid JSON $f" >&2; return 2; }
    done
}

validate_nt() {
    local nt_file="$1" shapes_src="$SHAPES" shapes_tmp
    shapes_tmp=$(mktemp "${TMPDIR:-/mnt/nvme-raid0/tmp/noah}/mhw-shapes.XXXXXX.yaml") || return 2
    SCRATCH+=("$shapes_tmp")
    sed -n '/^shapes:/,$p' "$shapes_src" >"$shapes_tmp"
    "$PV_BIN" shape-validate --shapes "$shapes_tmp" "$nt_file"
}

check_case() {
    local name="$1" want="$2" got="$3"
    if [ "$got" -ne "$want" ]; then
        echo "SELF-TEST FAIL [$name]: want $want got $got" >&2
        return 1
    fi
    echo "SELF-TEST PASS [$name]: exit=$got"
}

self_test() {
    local d sha='aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa' nt rc
    d=$(mktemp -d "${TMPDIR:-/mnt/nvme-raid0/tmp/noah}/mhw-st.XXXXXX") || return 2
    SCRATCH+=("$d")
    if [ ! -f "$SHAPES" ]; then
        SHAPES="$d/shapes.yaml"
        cat >"$SHAPES" <<'YAML'
shapes:
  - id: mhw-parity-receipt
    targetClass: mhw:ParityReceipt
    properties:
      - {path: mhw:backend, minCount: 1, maxCount: 1, in: ["cuda", "wgpu", "metal", "rocm", "hybrid", "distributed"]}
      - {path: mhw:status, minCount: 1, maxCount: 1, in: ["PASS", "NOT_RUN"]}
      - {path: mhw:aprSha, minCount: 1, maxCount: 1, pattern: "^[0-9a-f]{7,40}$"}
      - {path: mhw:receiptSha256, minCount: 1, maxCount: 1, pattern: "^[0-9a-f]{64}$"}
      - {path: mhw:host, minCount: 1, maxCount: 1, minLength: 1}
      - {path: mhw:fallbackUsed, minCount: 1, maxCount: 1, in: ["false"]}
  - id: mhw-pass-receipt
    targetClass: mhw:PassReceipt
    properties:
      - {path: mhw:cosine, minCount: 1, maxCount: 1, minInclusive: 0.999, maxInclusive: 1.0}
      - {path: mhw:top1Match, minCount: 1, maxCount: 1, in: ["true"]}
      - {path: mhw:speedupVsLlamaCpp, minCount: 1, maxCount: 1, minInclusive: 1.2}
  - id: mhw-notrun-receipt
    targetClass: mhw:NotRunReceipt
    properties:
      - {path: mhw:backend, minCount: 1, maxCount: 1, in: ["rocm"]}
      - {path: mhw:notRunReason, minCount: 1, maxCount: 1, minLength: 5}
YAML
    fi
    [ ! -f "$SHAPES" ] || (grep -q 'path: mhw:cosine,.*minInclusive: 0.999,' "$SHAPES" && grep -q 'path: mhw:speedupVsLlamaCpp,.*minInclusive: 1.2}' "$SHAPES" && grep -q 'path: mhw:backend,.*in: \["cuda", "wgpu", "metal", "rocm", "hybrid", "distributed"\]' "$SHAPES" && grep -q 'path: mhw:status,.*in: \["PASS", "NOT_RUN"\]' "$SHAPES") || { echo "SELF-TEST FAIL: shape pins" >&2; return 1; }
    nt="$d/out.nt"
    printf '{"backend":"wgpu","status":"PASS","apr_sha":"a5865c4","receipt_sha256":"%s","host":"a","fallback_used":false,"cosine":0.999,"top1_match":true,"speedup_vs_llama_cpp":1.2}\n' "$sha" >"$d/pass.json"
    printf '{"backend":"rocm","status":"NOT_RUN","apr_sha":"0123456789abcdef0123456789abcdef01234567","receipt_sha256":"%s","host":"offline","fallback_used":false,"not_run_reason":"abcde"}\n' "$sha" >"$d/notrun.json"
    printf '{"backend":"wgpu","status":"PASS","apr_sha":"a5865c4075","receipt_sha256":"%s","host":"lambda-labs","fallback_used":false,"cosine":0.99899,"top1_match":true,"speedup_vs_llama_cpp":1.25}\n' "$sha" >"$d/mut-cos.json"
    printf '{"backend":"metal","status":"PASS","apr_sha":"a5865c4075","receipt_sha256":"%s","host":"mini","fallback_used":true,"cosine":0.9999,"top1_match":true,"speedup_vs_llama_cpp":1.30}\n' "$sha" >"$d/mut-fb.json"
    printf '{"backend":"wgpu","status":"NOT_RUN","apr_sha":"a5865c4075","receipt_sha256":"%s","host":"offline","fallback_used":false,"not_run_reason":"skipped required silicon"}\n' "$sha" >"$d/mut-req.json"
    printf '{"backend":"wgpu","status":"PASS","apr_sha":"a5865c4075","receipt_sha256":"%s","host":"lambda-labs","fallback_used":false,"cosine":"0.999\\" . <evil> <p> \\"x","top1_match":true,"speedup_vs_llama_cpp":1.25}\n' "$sha" >"$d/mut-inj.json"
    jq -e . "$d/mut-inj.json" >/dev/null || { echo "SELF-TEST FAIL: mut-inj.json must be valid JSON" >&2; return 1; }
    : >"$d/empty.nt"

    for b in cuda metal hybrid distributed; do jq -c --arg b "$b" '.backend=$b|.cosine=1.0' "$d/pass.json" >"$d/p-$b.json"; done; emit_nt "$nt" "$d/pass.json" "$d"/p-*.json "$d/notrun.json" && validate_nt "$nt" >/dev/null 2>&1; rc=$?
    check_case "valid-pass-and-rocm-notrun" 0 "$rc" || return 1
    emit_nt "$nt" "$d/mut-cos.json" && validate_nt "$nt" >/dev/null 2>&1; rc=$?
    check_case "mutant-low-cosine" 1 "$rc" || return 1
    emit_nt "$nt" "$d/mut-fb.json" && validate_nt "$nt" >/dev/null 2>&1; rc=$?
    check_case "mutant-silent-fallback" 1 "$rc" || return 1
    emit_nt "$nt" "$d/mut-req.json" && validate_nt "$nt" >/dev/null 2>&1; rc=$?
    check_case "mutant-required-silicon-notrun" 1 "$rc" || return 1
    for spec in \
        'mutant-top1-false|{"backend":"wgpu","status":"PASS","apr_sha":"a5865c4075","receipt_sha256":"'"$sha"'","host":"lambda-labs","fallback_used":false,"cosine":0.9995,"top1_match":false,"speedup_vs_llama_cpp":1.25}' \
        'mutant-low-speedup|{"backend":"wgpu","status":"PASS","apr_sha":"a5865c4075","receipt_sha256":"'"$sha"'","host":"lambda-labs","fallback_used":false,"cosine":0.9995,"top1_match":true,"speedup_vs_llama_cpp":1.199}' \
        'mutant-cosine-gt-1|{"backend":"wgpu","status":"PASS","apr_sha":"a5865c4075","receipt_sha256":"'"$sha"'","host":"lambda-labs","fallback_used":false,"cosine":1.0001,"top1_match":true,"speedup_vs_llama_cpp":1.25}' \
        'mutant-missing-notrun-reason|{"backend":"rocm","status":"NOT_RUN","apr_sha":"a5865c4075","receipt_sha256":"'"$sha"'","host":"offline","fallback_used":false}' \
        'mutant-short-apr-sha|{"backend":"wgpu","status":"PASS","apr_sha":"abcdef","receipt_sha256":"'"$sha"'","host":"lambda-labs","fallback_used":false,"cosine":0.9995,"top1_match":true,"speedup_vs_llama_cpp":1.25}' \
        'mutant-long-apr-sha|{"backend":"wgpu","status":"PASS","apr_sha":"0123456789abcdef0123456789abcdef012345678","receipt_sha256":"'"$sha"'","host":"lambda-labs","fallback_used":false,"cosine":0.9995,"top1_match":true,"speedup_vs_llama_cpp":1.25}' \
        'mutant-empty-host|{"backend":"wgpu","status":"PASS","apr_sha":"a5865c4075","receipt_sha256":"'"$sha"'","host":"","fallback_used":false,"cosine":0.9995,"top1_match":true,"speedup_vs_llama_cpp":1.25}' \
        'mutant-cuda-notrun|{"backend":"cuda","status":"NOT_RUN","apr_sha":"a5865c4075","receipt_sha256":"'"$sha"'","host":"offline","fallback_used":false,"not_run_reason":"skipped cuda silicon"}' \
        'mutant-rocm-pass-nometrics|{"backend":"rocm","status":"PASS","apr_sha":"a5865c4075","receipt_sha256":"'"$sha"'","host":"offline","fallback_used":false,"not_run_reason":"rocm pass without metrics"}' \
        'mutant-wgpu-notrun-metrics|{"backend":"wgpu","status":"NOT_RUN","apr_sha":"a5865c4075","receipt_sha256":"'"$sha"'","host":"lambda-labs","fallback_used":false,"cosine":0.9995,"top1_match":true,"speedup_vs_llama_cpp":1.25}' \
        'mutant-short-notrun-reason|{"backend":"rocm","status":"NOT_RUN","apr_sha":"a5865c4075","receipt_sha256":"'"$sha"'","host":"offline","fallback_used":false,"not_run_reason":"abcd"}'; do
        printf '%s\n' "${spec#*|}" >"$d/mut-shape.json"
        emit_nt "$nt" "$d/mut-shape.json" && validate_nt "$nt" >/dev/null 2>&1; check_case "${spec%%|*}" 1 "$?" || return 1
    done
    for k in backend apr_sha receipt_sha256 host fallback_used cosine top1_match speedup_vs_llama_cpp; do
        jq -c "del(.$k)" "$d/pass.json" >"$d/mut-shape.json"
        emit_nt "$nt" "$d/mut-shape.json" && validate_nt "$nt" >/dev/null 2>&1; check_case "mutant-missing-$k" 1 "$?" || return 1
    done
    for expr in '.apr_sha="A5865C4"' '.apr_sha="g5865c4075"' '.backend="cpu"' '.backend="bogus"' '.status="FAIL"' '.receipt_sha256="abcdef12"' '.receipt_sha256="'"${sha#a}"'"' '.receipt_sha256="'"$sha"'a"' '.receipt_sha256="A'"${sha#a}"'"' '.receipt_sha256="g'"${sha#a}"'"' '.receipt_sha256="_'"${sha#a}"'"'; do jq -c "$expr" "$d/pass.json" >"$d/mut-shape.json"; emit_nt "$nt" "$d/mut-shape.json" && validate_nt "$nt" >/dev/null 2>&1; check_case "mutant-fmt" 1 "$?" || return 1; done
    emit_nt "$nt" "$d/mut-inj.json" >/dev/null 2>&1; rc=$?
    check_case "mutant-string-cosine-injection" 2 "$rc" || return 1
    validate_nt "$d/empty.nt" >/dev/null 2>&1; rc=$?
    check_case "anti-vacuity-empty-graph" 3 "$rc" || return 1
}

main() {
    [ -x "$PV_BIN" ] || { echo "FAIL: pv not executable at $PV_BIN" >&2; exit 2; }
    if [[ "${1:-}" == "--self-test" ]]; then self_test; exit $?; fi
    [ -f "$SHAPES" ] || { echo "FAIL: shapes not found at $SHAPES" >&2; exit 2; }
    local nt
    nt=$(mktemp "${TMPDIR:-/mnt/nvme-raid0/tmp/noah}/mhw-receipts.XXXXXX.nt") || exit 2
    SCRATCH+=("$nt")
    emit_nt "$nt" "$@" || exit $?
    validate_nt "$nt"
}

main "$@"
