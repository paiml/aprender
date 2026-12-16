#!/usr/bin/env bash
# check_issue_close_gate.sh — fail-closed issue-close gate (#8969 D-03.1..D-03.3, I-02).
# Discovered and executed by `scripts/guard_tree.sh --no-cargo` inside `pr-light`.
# Usage: check_issue_close_gate.sh [--self-test | --check-file <md> [--release vX.Y.Z] [--qa-file <txt>]]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
die() { printf 'check_issue_close_gate: error: %s\n' "$*" >&2; exit 2; }

check_template() {
    local tpl="$REPO_ROOT/.github/ISSUE_TEMPLATE/epic.md"
    [ -f "$tpl" ] || die "missing epic template: $tpl"
    grep -Eq '^close-requires:[[:space:]]*[^[:space:]]' "$tpl" \
        || die "epic template $tpl lacks required 'close-requires:' line"
}

check_issue_file() {
    local md="$1" rel="${2:-}" qa="${3:-}"
    [ -f "$md" ] || die "issue file not found: $md"
    local stats unchecked rest unclosed close_req
    stats=$(awk '
        {
            raw = $0
            bq = 0
            while (match(raw, /^ {0,3}>[[:space:]]?/)) {
                bq++
                raw = substr(raw, RLENGTH + 1)
            }
            # CommonMark §5.1: leaving a blockquote closes any fence opened inside it.
            if (in_fence && bq < fence_bq) {
                in_fence = 0; fc = ""; fl = 0; fence_bq = 0
            }
            if (!in_fence) {
                # CommonMark §4.5: fenced code block opens with 0-3 leading spaces;
                # backtick info strings cannot contain backticks.
                if (raw ~ /^ {0,3}`{3,}[^`]*$/ || raw ~ /^ {0,3}~{3,}.*$/) {
                    s = raw; sub(/^ {0,3}/, "", s)
                    match(s, /^(`{3,}|~{3,})/)
                    fc = substr(s, 1, 1); fl = RLENGTH; fence_bq = bq; in_fence = 1; next
                }
            } else {
                if (raw ~ /^ {0,3}(`{3,}|~{3,})[[:space:]]*$/) {
                    s = raw; sub(/^ {0,3}/, "", s)
                    if (substr(s, 1, 1) == fc && match(s, "^" fc "{" fl ",}[[:space:]]*$")) {
                        in_fence = 0; fc = ""; fl = 0; fence_bq = 0; next
                    }
                }
                next
            }
            line = raw; sub(/^[[:space:]]+/, "", line)
            if (line ~ /^([-*+]|[0-9]+[.)])[[:space:]]+\[[[:space:]]\]/) { u++ }
            else if (line ~ /^([-*+]|[0-9]+[.)])[[:space:]]+\[[xX]\]/) { c++ }
            if (!req && line ~ /^close-requires:[[:space:]]*[^[:space:]]/) {
                r = line; sub(/^close-requires:[[:space:]]*/, "", r); req = r
            }
        }
        END { printf "%d\t%d\t%s\n", u + 0, in_fence + 0, req }
    ' "$md")
    unchecked="${stats%%	*}"
    rest="${stats#*	}"
    unclosed="${rest%%	*}"
    close_req="${rest#*	}"

    emit_label() { [ -n "$rel" ] && printf 'LABEL: released-in-%s\n' "$rel" || true; }

    if [ "$unclosed" -ne 0 ]; then
        printf 'SKIP: unclosed code fence\n'
        emit_label
        return 1
    fi

    if [ "$unchecked" -gt 0 ]; then
        printf 'SKIP: unchecked rows (%s)\n' "$unchecked"
        emit_label
        return 1
    fi
    if [ -z "$close_req" ] || grep -Eq '^<.*>$' <<<"$close_req"; then
        printf 'SKIP: missing close-requires:\n'
        emit_label
        return 1
    fi
    if grep -qiE 'apr[[:space:]_-]*qa' <<<"$close_req"; then
        if [ -z "$qa" ] || [ ! -f "$qa" ]; then
            printf 'SKIP: capability qa gate missing receipt (--qa-file)\n'
            emit_label
            return 1
        fi
        if grep -Eq '(FAIL.*(Capability Match|Golden Output)|(Capability Match|Golden Output).*FAIL)' "$qa" \
            || ! grep -Eq '^[[:space:]]*(PASS[[:space:]]+Capability Match|Capability Match[[:space:]:|-]+PASS)([[:space:]]|$)' "$qa" \
            || ! grep -Eq '^[[:space:]]*(PASS[[:space:]]+Golden Output|Golden Output[[:space:]:|-]+PASS)([[:space:]]|$)' "$qa"; then
            printf 'SKIP: capability qa gate failed (need Capability Match PASS and Golden Output PASS)\n'
            emit_label
            return 1
        fi
    fi
    printf 'ALLOW-CLOSE (close-requires: %s)\n' "$close_req"
    return 0
}

self_test() {
    check_template
    local work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}" td; mkdir -p "$work_base"
    td=$(mktemp -d "${work_base}/close-gate-selftest.XXXXXX")
    trap 'rm -rf -- "${td:-}"' RETURN
    t() {
        local name="$1" want="$2" expect="$3" body="$4" rel="${5:-}" qa_body="${6:-}" rc=0 out qa_path=""
        printf '%b' "$body" > "$td/$name.md"
        if [ -n "$qa_body" ]; then printf '%b' "$qa_body" > "$td/$name.qa"; qa_path="$td/$name.qa"; fi
        out=$(check_issue_file "$td/$name.md" "$rel" "$qa_path" 2>&1) || rc=$?
        [ "$rc" -eq "$want" ] || die "self-test $name: rc=$rc want $want ($out)"
        grep -qE "$expect" <<<"$out" || die "self-test $name: output '$out' missing /$expect/"
        if grep -qi 'Closing as released' <<<"$out"; then die "self-test $name: forbidden close phrase"; fi
    }
    t all_checked   0 '^ALLOW-CLOSE' 'close-requires: receipt.md\n- [x] a\n- [X] b\n'
    t one_unchecked 1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n- [x] a\n- [ ] b\n'
    t no_boxes_noreq 1 '^SKIP: missing close-requires:' 'No checkboxes and no close-requires\n'
    t nested_uncheck 1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n- [x] top\n  - [ ] nested\n'
    t fenced_uncheck 0 '^ALLOW-CLOSE' 'close-requires: receipt.md\n```md\n- [ ] example inside fence\n```\n- [x] real\n'
    t release_label  1 'LABEL: released-in-v0\.79\.0' 'close-requires: receipt.md\n- [ ] open\n' 'v0.79.0'
    t cap_qa_fail    1 '^SKIP: capability qa gate' 'close-requires: apr qa model.gguf\n- [x] done\n' '' 'FAIL Capability Match\n'
    t cap_qa_pass    0 '^ALLOW-CLOSE' 'close-requires: apr qa model.gguf\n- [x] done\n' '' 'PASS Capability Match\nPASS Golden Output\n'
    t plus_uncheck    1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n+ [ ] open plus\n'
    t ordered_uncheck 1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n1. [ ] open ordered\n'
    t quoted_uncheck  1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n> - [ ] open quoted\n'
    t mismatch_fence  1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n```md\n~~~\n```\n- [ ] real open after fence\n'
    t apr_dash_qa     1 '^SKIP: capability qa gate' 'close-requires: apr-qa model.gguf\n- [x] done\n' '' 'FAIL Capability Match\n'
    t backtick_info   1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n```x`y\n- [ ] real open after invalid fence\n'
    t indent4_fence   1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n    ```\n- [ ] real open after 4-space indent\n'
    t unclosed_fence  1 '^SKIP: unclosed code fence' 'close-requires: receipt.md\n```\n- [ ] hidden behind unclosed fence\n'
    t close_info_str  1 '^SKIP: unclosed code fence' 'close-requires: receipt.md\n```md\n```txt\n- [ ] hidden after invalid closing fence\n'
    t bq_fence_open   1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n> ```\n- [ ] real open outside blockquote\n'
    t apr_under_qa    1 '^SKIP: capability qa gate' 'close-requires: apr_qa model.gguf\n- [x] done\n' '' 'FAIL Capability Match\n'
    t apr_no_sep_qa   1 '^SKIP: capability qa gate' 'close-requires: aprqa model.gguf\n- [x] done\n' '' 'FAIL Capability Match\n'
    t qa_pass_fail    1 '^SKIP: capability qa gate' 'close-requires: apr qa model.gguf\n- [x] done\n' '' 'PASS Capability Match 2 of 5 FAIL\nPASS Golden Output\n'
    printf 'check_issue_close_gate --self-test: PASS (21/21 + epic.md template)\n'
    exit 0
}

case "${1:-}" in
    -h|--help)
        printf 'Usage: %s [--self-test | --check-file <md> [--release vX.Y.Z] [--qa-file <txt>]]\n' "$0"
        exit 2
        ;;
    --self-test|"")
        self_test
        ;;
    --check-file)
        shift
        FILE="${1:?--check-file requires path}"; shift
        REL=""; QA=""
        while [ $# -gt 0 ]; do
            case "$1" in
                --release) REL="${2:?}"; shift 2 ;;
                --qa-file) QA="${2:?}"; shift 2 ;;
                *) die "unknown argument: $1" ;;
            esac
        done
        check_issue_file "$FILE" "$REL" "$QA"
        ;;
    *)
        die "unknown argument: $1"
        ;;
esac
