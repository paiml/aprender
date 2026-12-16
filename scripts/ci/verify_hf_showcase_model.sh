#!/usr/bin/env bash
# verify_hf_showcase_model.sh — Fail-closed HF showcase model upload preflight (#8970/#8079 H-1).
# Refuses uploading any showcase model (H-1..H-12) without a verified release-binary `apr qa` receipt.
# Pure bash + jq. Zero Python. Usage: verify_hf_showcase_model.sh [--verify <receipt.json> | --self-test | --help]
set -euo pipefail

SCRATCH=()
cleanup() {
    local d
    for d in "${SCRATCH[@]}"; do [ -n "$d" ] && rm -rf -- "$d"; done
}
trap cleanup EXIT
die() { printf 'verify_hf_showcase_model: error: %s\n' "$*" >&2; exit 2; }

verify_receipt() {
    local file="$1" err_msg model_id ver sha
    if [ ! -f "$file" ] || [ ! -s "$file" ]; then
        printf 'FAIL: receipt missing or empty: %s\n' "$file" >&2; return 1
    fi
    if ! jq -e 'type == "object"' "$file" >/dev/null 2>&1; then
        printf 'FAIL: invalid JSON object in %s\n' "$file" >&2; return 1
    fi
    err_msg="$(jq -r '
        def bad_model_id:
            (type != "string")
            or contains("\n")
            or (test("\\A[A-Za-z0-9._-]+/[A-Za-z0-9._-]+\\z") | not)
            or (split("/") | any(. == "." or . == ".."));
        def bad_semver:
            (type != "string")
            or contains("\n")
            or (test("\\A[0-9]+\\.[0-9]+\\.[0-9]+([+-][A-Za-z0-9._-]+)?\\z") | not);
        def bad_sha40:
            (type != "string")
            or (length != 40)
            or contains("\n")
            or (test("\\A[0-9a-f]{40}\\z") | not)
            or test("\\A0{40}\\z");
        def bad_sha64:
            (type != "string")
            or (length != 64)
            or contains("\n")
            or (test("\\A[0-9a-f]{64}\\z") | not)
            or test("\\A0{64}\\z");
        if (.model_id | bad_model_id) then "invalid model_id: must be ASCII org/repo"
        elif (.apr_version | bad_semver) then "invalid apr_version: must be semver (e.g. 0.79.0)"
        elif (.commit_sha | bad_sha40) then "invalid commit_sha: must be non-zero 40-char lowercase hex"
        elif (.artifact_sha256 | bad_sha64) then "invalid artifact_sha256: must be non-zero 64-char lowercase hex"
        elif .capability_match != "PASS" then "capability_match must be PASS"
        elif .golden_output != "PASS" then "golden_output must be PASS"
        elif .status != "VERIFIED" then "status must be VERIFIED"
        else "OK" end
    ' "$file")"
    if [ "$err_msg" != "OK" ]; then
        printf 'FAIL: %s (%s)\n' "$err_msg" "$file" >&2; return 1
    fi
    model_id="$(jq -r '.model_id' "$file")"
    ver="$(jq -r '.apr_version' "$file")"
    sha="$(jq -r '.commit_sha[0:10]' "$file")"
    printf 'PASS: %s (model=%s apr=%s sha=%s status=VERIFIED)\n' "$file" "$model_id" "$ver" "$sha"
    return 0
}

run_self_test() {
    local td work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}"
    local sha40="0123456789abcdef0123456789abcdef01234567"
    local sha64="0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    local z40="0000000000000000000000000000000000000000"
    local z64="0000000000000000000000000000000000000000000000000000000000000000"
    mkdir -p "$work_base"
    td="$(mktemp -d "${work_base}/hf-showcase-selftest.XXXXXX")"
    SCRATCH+=("$td")

    jq -n \
        --arg m "paiml/qwen4-35b-a3b-apr" \
        --arg v "0.79.0" \
        --arg c "$sha40" \
        --arg a "$sha64" \
        '{
            model_id: $m,
            apr_version: $v,
            commit_sha: $c,
            artifact_sha256: $a,
            capability_match: "PASS",
            golden_output: "PASS",
            status: "VERIFIED"
        }' > "$td/valid.json"

    t_mut() {
        local name="$1" want="$2" expect="$3" expr="$4" rc=0 out
        jq "$expr" "$td/valid.json" > "$td/$name.json"
        out="$(verify_receipt "$td/$name.json" 2>&1)" || rc=$?
        [ "$rc" -eq "$want" ] || die "self-test $name: rc=$rc want $want ($out)"
        grep -qE "$expect" <<<"$out" || die "self-test $name: output '$out' missing /$expect/"
    }
    t_raw() {
        local name="$1" want="$2" expect="$3" body="$4" rc=0 out
        printf '%s\n' "$body" > "$td/$name.json"
        out="$(verify_receipt "$td/$name.json" 2>&1)" || rc=$?
        [ "$rc" -eq "$want" ] || die "self-test $name: rc=$rc want $want ($out)"
        grep -qE "$expect" <<<"$out" || die "self-test $name: output '$out' missing /$expect/"
    }

    t_mut valid_ok       0 '^PASS:.*status=VERIFIED' '.'
    t_mut zero_commit    1 'invalid commit_sha' ".commit_sha = \"$z40\""
    t_mut zero_artifact  1 'invalid artifact_sha256' ".artifact_sha256 = \"$z64\""
    t_mut bad_cap        1 'capability_match must be PASS' '.capability_match = "FAIL"'
    t_mut bad_golden     1 'golden_output must be PASS' '.golden_output = "WARN"'
    t_mut skipped_status 1 'status must be VERIFIED' '.status = "SKIPPED"'
    t_mut non_ascii_id   1 'invalid model_id' '.model_id = "paiml/qwen4-еxp"'
    t_mut blank_id       1 'invalid model_id' '.model_id = ""'
    t_mut dotdot_id      1 'invalid model_id' '.model_id = "paiml/.."'
    t_mut bad_semver     1 'invalid apr_version' '.apr_version = "dev"'
    t_mut nl_model_id    1 'invalid model_id' '.model_id = "paiml/qwen\n"'
    t_mut nl_commit      1 'invalid commit_sha' ".commit_sha = \"${sha40}\\n\""
    t_mut nl_artifact    1 'invalid artifact_sha256' ".artifact_sha256 = \"${sha64}\\n\""
    t_raw invalid_json   1 'invalid JSON object' '{not-json'
    t_raw empty_json     1 'invalid model_id' '{}'

    local mrc=0 mout
    mout="$(verify_receipt "$td/missing.json" 2>&1)" || mrc=$?
    [ "$mrc" -eq 1 ] || die "self-test missing: rc=$mrc want 1"
    grep -qE 'missing or empty' <<<"$mout" || die "self-test missing: unexpected '$mout'"

    printf 'verify_hf_showcase_model --self-test: PASS (16/16)\n'
    exit 0
}

case "${1:-}" in
    --verify)
        [ -n "${2:-}" ] || die "--verify requires a receipt JSON path"
        verify_receipt "$2"
        ;;
    --self-test)
        run_self_test
        ;;
    -h|--help)
        printf 'Usage: %s [--verify <receipt.json> | --self-test | --help]\n' "$0"
        exit 0
        ;;
    *)
        die "unknown or missing argument (try --help)"
        ;;
esac
