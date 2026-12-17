#!/usr/bin/env bash
# check_issue_close_gate.sh — Fail-closed issue close gate (#8969 D-03.1..D-03.3).
# Pure bash/awk. Zero Python dependencies. Supports --check-body and --self-test.
set -euo pipefail

SCRATCH=()
cleanup() { local d; for d in "${SCRATCH[@]}"; do [ -n "$d" ] && rm -rf -- "$d"; done; }
trap cleanup EXIT
die() { printf 'check_issue_close_gate: error: %s\n' "$*" >&2; exit 2; }

# Strip fenced code blocks (0..3 leading spaces, ``` or ~~~); exit 3 on unclosed fence at EOF.
strip_fences() {
    awk '
        BEGIN { in_fence = 0; fc = ""; flen = 0 }
        {
            line = $0; sub(/\r$/, "", line)
            if (in_fence == 0) {
                if (match(line, /^ {0,3}(`{3,}|~{3,})/)) {
                    tok = substr(line, RSTART, RLENGTH); gsub(/^ +/, "", tok)
                    rest = substr(line, RSTART + RLENGTH)
                    if (substr(tok, 1, 1) != "`" || index(rest, "`") == 0) {
                        in_fence = 1; fc = substr(tok, 1, 1); flen = length(tok); next
                    }
                }
                print line
            } else {
                if (match(line, /^ {0,3}(`{3,}|~{3,})[ \t]*$/)) {
                    tok = line; gsub(/[ \t]/, "", tok)
                    if (substr(tok, 1, 1) == fc && length(tok) >= flen) { in_fence = 0; next }
                }
            }
        }
        END { if (in_fence != 0) exit 3 }
    ' "$1"
}

verify_qa_output() {
    local out="$1"
    grep -qE '^[[:space:]]*(PASS[[:space:]]+Capability Match|Capability Match:[[:space:]]*PASS)[[:space:]]*$' <<<"$out" || return 1
    grep -qE '^[[:space:]]*(PASS[[:space:]]+Golden Output|Golden Output:[[:space:]]*PASS)[[:space:]]*$' <<<"$out" || return 1
    if grep -qiE '(^|[^[:alnum:]_])(FAIL|WARN|SKIP|ERROR|mismatch)([^[:alnum:]_]|$)' <<<"$out"; then return 1; fi
    return 0
}

check_body() {
    local body_file="$1" release_tag="$2" apr_bin="$3" dry_run="$4" qa_rc_in="$5" qa_out_file="$6"
    [ -f "$body_file" ] && [ -s "$body_file" ] || { printf 'skip: empty body\n'; return 2; }
    local stripped="" strip_rc=0 unchecked
    stripped="$(strip_fences "$body_file")" || strip_rc=$?
    if [ "$strip_rc" -ne 0 ]; then
        printf 'skip: unclosed code fence\n'
        return 1
    fi
    [ -n "$(printf '%s' "$stripped" | tr -d '[:space:]')" ] || { printf 'skip: empty body\n'; return 2; }

    unchecked="$(awk '/^[ \t]*(>[ \t]*)*([-*+]|[0-9]+[.)])[ \t]+\[[ \t]\]/ { n++ } END { print n + 0 }' <<<"$stripped")"
    if [ "$unchecked" -gt 0 ]; then
        printf 'skip: unchecked rows (%s)\n' "$unchecked"
        [ -z "$release_tag" ] || printf 'label: released-in-%s\n' "$release_tag"
        return 1
    fi

    local req_lines=() line val
    while IFS= read -r line; do
        [ -n "$line" ] && req_lines+=("$line")
    done < <(awk 'BEGIN { IGNORECASE = 1 } /^[ \t]*close-requires:[ \t]*/ { sub(/^[ \t]*close-requires:[ \t]*/, ""); gsub(/^[ \t]+|[ \t]+$/, ""); print }' <<<"$stripped")

    if [ "${#req_lines[@]}" -eq 0 ]; then
        printf 'skip: missing close-requires\n'; return 1
    fi

    for val in "${req_lines[@]}"; do
        if [[ "$val" =~ ^([Aa][Pp][Rr]|[Aa][Pp][Rr][Ee][Nn][Dd][Ee][Rr])[[:space:]_-]+[Qq][Aa][[:space:]]+(.+)$ ]]; then
            local model_arg="${BASH_REMATCH[2]}" qa_rc=0 qa_out=""
            if [ -n "$qa_rc_in" ] || [ -n "$qa_out_file" ]; then
                qa_rc="${qa_rc_in:-0}"
                [ -n "$qa_out_file" ] && [ -f "$qa_out_file" ] && qa_out="$(cat "$qa_out_file")"
            elif [ "$dry_run" -eq 1 ]; then
                printf 'skip: capability qa failed (dry-run without fixture)\n'; return 1
            else
                local -a qa_args=()
                read -r -a qa_args <<<"$model_arg"
                qa_out="$("$apr_bin" qa "${qa_args[@]}" 2>&1)" || qa_rc=$?
            fi
            if [ "$qa_rc" -ne 0 ] || ! verify_qa_output "$qa_out"; then
                printf 'skip: capability qa failed (rc=%s)\n' "$qa_rc"; return 1
            fi
        else
            if [ ! -f "$val" ] || [ ! -s "$val" ]; then
                printf 'skip: missing receipt %s\n' "$val"; return 1
            fi
        fi
    done

    printf 'allow: close\n'
    return 0
}

run_self_test() {
    local td
    mkdir -p "${TMPDIR:-/mnt/nvme-raid0/tmp}"
    td="$(mktemp -d "${TMPDIR:-/mnt/nvme-raid0/tmp}/issue-close-gate.XXXXXX")"
    SCRATCH+=("$td")
    printf '{"status":"VERIFIED"}\n' > "$td/receipt.json"
    printf '2026/12/16 models/2/3.gguf\nPASS Capability Match\nPASS Golden Output\n' > "$td/qa_ok.txt"
    printf 'PASS Capability Match 4 / 5 ok\nPASS Golden Output\n' > "$td/qa_bad_ratio.txt"

    run_case() {
        local name="$1" want_rc="$2" want_re="$3" forbid_re="$4" body="$5"
        shift 5
        local bf="$td/$name.md" out="" rc=0
        printf '%s' "$body" > "$bf"
        out="$(check_body "$bf" "$@" 2>&1)" || rc=$?
        [ "$rc" -eq "$want_rc" ] || die "self-test $name: rc=$rc want $want_rc (out: $out)"
        grep -qE "$want_re" <<<"$out" || die "self-test $name: output '$out' missing /$want_re/"
        if [ -n "$forbid_re" ] && grep -qE "$forbid_re" <<<"$out"; then
            die "self-test $name: output '$out' matched forbidden /$forbid_re/"
        fi
    }

    run_case all_checked 0 '^allow: close$' '' $'- [x] done\nclose-requires: '"$td/receipt.json"$'\n' "" "apr" 0 "" ""
    run_case one_unchecked 1 '^skip: unchecked rows \(1\)$' '' $'- [x] a\n- [ ] b\nclose-requires: '"$td/receipt.json"$'\n' "" "apr" 0 "" ""
    run_case nested_unchecked 1 '^skip: unchecked rows \(1\)$' '' $'- [x] a\n  - [ ] nested\nclose-requires: '"$td/receipt.json"$'\n' "" "apr" 0 "" ""
    run_case fenced_unchecked 0 '^allow: close$' '' $'```md\n- [ ] example only\n```\n- [x] real\nclose-requires: '"$td/receipt.json"$'\n' "" "apr" 0 "" ""
    run_case no_close_req 1 '^skip: missing close-requires$' '' $'- [x] done\n' "" "apr" 0 "" ""
    run_case missing_receipt 1 '^skip: missing receipt ' '' $'- [x] done\nclose-requires: '"$td/no_such_receipt.json"$'\n' "" "apr" 0 "" ""
    run_case release_tag_unchecked 1 'label: released-in-v0\.79\.0' 'Closing as released' $'- [ ] pending\nclose-requires: '"$td/receipt.json"$'\n' "v0.79.0" "apr" 0 "" ""
    run_case qa_rc5_refused 1 '^skip: capability qa failed \(rc=5\)$' '' $'- [x] done\nclose-requires: apr qa model.gguf\n' "" "apr" 1 "5" "$td/qa_ok.txt"
    run_case empty_body 2 '^skip: empty body$' '' '' "" "apr" 0 "" ""
    run_case qa_pass_clean 0 '^allow: close$' '' $'- [x] done\nclose-requires: apr qa model.gguf\n' "" "apr" 1 "0" "$td/qa_ok.txt"
    run_case qa_bad_ratio 1 '^skip: capability qa failed' '' $'- [x] done\nclose-requires: apr qa model.gguf\n' "" "apr" 1 "0" "$td/qa_bad_ratio.txt"
    run_case fenced_decoy_req 1 '^skip: capability qa failed' '' $'```\nclose-requires: '"$td/receipt.json"$'\n```\nclose-requires: aprender qa model.gguf\n' "" "apr" 1 "5" "$td/qa_ok.txt"
    run_case unclosed_fence 1 '^skip: unclosed code fence$' '' $'close-requires: '"$td/receipt.json"$'\n```\n- [ ] still open\n' "" "apr" 0 "" ""
    run_case indented_4sp_fence 1 '^skip: unchecked rows \(1\)$' '' $'    ```\n- [ ] pending\n    ```\nclose-requires: '"$td/receipt.json"$'\n' "" "apr" 0 "" ""
    run_case inline_backtick_not_fence 1 '^skip: unchecked rows \(1\)$' '' $'```make test``` runs the suite\n- [ ] pending item\n```bash\necho ok\n```\nclose-requires: '"$td/receipt.json"$'\n' "" "apr" 0 "" ""
    run_case ordered_list_unchecked 1 '^skip: unchecked rows \(1\)$' '' $'1. [ ] ship the release\nclose-requires: '"$td/receipt.json"$'\n' "" "apr" 0 "" ""
    run_case blockquoted_unchecked 1 '^skip: unchecked rows \(1\)$' '' $'> - [ ] pending\nclose-requires: '"$td/receipt.json"$'\n' "" "apr" 0 "" ""

    local cli_rc=0
    bash "$0" --check-body "" >/dev/null 2>&1 || cli_rc=$?
    [ "$cli_rc" -eq 2 ] || die "self-test empty_check_body_arg: rc=$cli_rc want 2"
    cli_rc=0
    bash "$0" --release-tag v0.79.0 >/dev/null 2>&1 || cli_rc=$?
    [ "$cli_rc" -eq 2 ] || die "self-test missing_check_body_flag: rc=$cli_rc want 2"
    cli_rc=0
    bash "$0" --check-body "$td/one_unchecked.md" --self-test >/dev/null 2>&1 || cli_rc=$?
    [ "$cli_rc" -eq 2 ] || die "self-test mixed_self_test: rc=$cli_rc want 2"
    if [ "${CHECK_ISSUE_CLOSE_GATE_BARE_CHECK:-0}" -eq 0 ]; then
        local bare_out=""
        bare_out="$(CHECK_ISSUE_CLOSE_GATE_BARE_CHECK=1 bash "$0" 2>&1)" || die "self-test bare_zero_arg failed: $bare_out"
        grep -Fq 'SELF-TEST ONLY: no issue body checked, this is not an allow' <<<"$bare_out" \
            || die "self-test bare_zero_arg missing SELF-TEST ONLY banner: $bare_out"
    fi

    printf 'check_issue_close_gate --self-test: PASS (21/21)\n'
    exit 0
}

if [ $# -eq 0 ]; then
    printf 'SELF-TEST ONLY: no issue body checked, this is not an allow\n'
    run_self_test
fi
if [ $# -eq 1 ] && [ "$1" = "--self-test" ]; then
    run_self_test
fi
BODY_FILE=""; RELEASE_TAG=""; APR_BIN="apr"; DRY_RUN=0; QA_EXIT_CODE=""; QA_OUTPUT=""
while [ $# -gt 0 ]; do
    case "$1" in
        --self-test) die "--self-test must be the sole argument" ;;
        --check-body) [ $# -ge 2 ] && [ -n "$2" ] || die "missing value for $1"; BODY_FILE="$2"; shift 2 ;;
        --release-tag) [ $# -ge 2 ] && [ -n "$2" ] || die "missing value for $1"; RELEASE_TAG="$2"; shift 2 ;;
        --apr-bin) [ $# -ge 2 ] && [ -n "$2" ] || die "missing value for $1"; APR_BIN="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --qa-exit-code) [ $# -ge 2 ] && [ -n "$2" ] || die "missing value for $1"; QA_EXIT_CODE="$2"; shift 2 ;;
        --qa-output) [ $# -ge 2 ] && [ -n "$2" ] || die "missing value for $1"; QA_OUTPUT="$2"; shift 2 ;;
        -h|--help) printf 'Usage: %s --check-body <file> [--release-tag vX.Y.Z] [--apr-bin PATH] [--dry-run] [--qa-exit-code N] [--qa-output FILE] | --self-test\n' "$0"; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
done

[ -n "$BODY_FILE" ] || die "missing --check-body <file>"
check_body "$BODY_FILE" "$RELEASE_TAG" "$APR_BIN" "$DRY_RUN" "$QA_EXIT_CODE" "$QA_OUTPUT"
