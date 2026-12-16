#!/usr/bin/env bash
# check_issue_close_gate.sh — fail-closed issue-close gate (#8969 D-03.1..D-03.3, I-02).
# Discovered and executed by `scripts/guard_tree.sh --no-cargo` inside `pr-light`.
# Fail-closed design: refuses ANY unchecked or non-literal-[x]/[X] task box (ASCII space,
# tab, NBSP, HTML entities like `[&#32;]` / `&#91; &#93;`) anywhere in the body, requires
# `close-requires:`, and refuses any FAIL/WARN/SKIP/ERROR/mismatch anywhere in `apr qa` output.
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
    local stats unchecked need_qa bad_req close_req
    [ -f "$md" ] || die "issue file not found: $md"
    # Fail-closed: refuse any blank/whitespace/NBSP/entity bracket-box anywhere in the body,
    # refuse any list-item bracket task that is not literal `[x]` or `[X]`, and scan ALL
    # `close-requires:` lines so a decoy/fenced line cannot mask a later `apr qa` requirement.
    stats=$(LC_ALL=C awk '
        BEGIN { nbsp = "\302\240" }
        {
            raw = $0
            norm = raw
            gsub(nbsp, " ", norm)
            line = norm
            while (match(line, /^ {0,3}>[[:space:]]?/)) { line = substr(line, RLENGTH + 1) }
            sub(/^[[:space:]]+/, "", line)
            is_open = 0
            if (norm ~ /\[[ \t\r\f\v]+\]/ || norm ~ /\[(&#[xX]?[0-9a-fA-F]+;|&[A-Za-z][A-Za-z0-9]*;)\]/ || line ~ /^([-*+]|[0-9]+[.)])[[:space:]]+&[A-Za-z0-9#]+;/) {
                is_open = 1
            } else if (line ~ /^([-*+]|[0-9]+[.)])[[:space:]]+\[/ && line !~ /^([-*+]|[0-9]+[.)])[[:space:]]+\[[xX]\]([[:space:]]|$)/) {
                is_open = 1
            }
            if (is_open) { u++ }
            if (line ~ /^close-requires:[[:space:]]*[^[:space:]]/) {
                r = line; sub(/^close-requires:[[:space:]]*/, "", r)
                if (!req) req = r
                if (raw ~ /[^\x20-\x7e\t\r]/) bad_req = 1
                if (tolower(r) ~ /((apr|aprender)[[:space:]_-]*qa|apr-cli([[:space:]]+[^[:space:]]+)*[[:space:]]+--[[:space:]]+qa([^[:alnum:]_]|$))/) need_qa = 1
            }
        }
        END { printf "%d\t%d\t%d\t%s\n", u + 0, need_qa + 0, bad_req + 0, req }
    ' "$md")
    unchecked="${stats%%	*}"; stats="${stats#*	}"
    need_qa="${stats%%	*}"; stats="${stats#*	}"
    bad_req="${stats%%	*}"; close_req="${stats#*	}"

    emit_label() { [ -n "$rel" ] && printf 'LABEL: released-in-%s\n' "$rel" || true; }

    if [ "$unchecked" -gt 0 ]; then
        printf 'SKIP: unchecked rows (%s)\n' "$unchecked"
        emit_label
        return 1
    fi
    if [ "$bad_req" -gt 0 ]; then
        printf 'SKIP: non-ASCII or control character in close-requires:\n'
        emit_label
        return 1
    fi
    if [ -z "$close_req" ] || grep -Eq '^<.*>$' <<<"$close_req"; then
        printf 'SKIP: missing close-requires:\n'
        emit_label
        return 1
    fi
    if [ "$need_qa" -eq 1 ]; then
        if [ -z "$qa" ] || [ ! -f "$qa" ]; then
            printf 'SKIP: capability qa gate missing receipt (--qa-file)\n'
            emit_label
            return 1
        fi
        # Require clean exact verdict lines for Capability Match & Golden Output (no trailing
        # qualifiers/ratios/warnings) and refuse ANY FAIL/WARN/SKIP/ERROR/mismatch anywhere.
        if ! awk '
            BEGIN { nbsp = "\302\240"; cap = 0; gold = 0 }
            {
                s = $0; gsub(nbsp, " ", s); sub(/^[[:space:]]+/, "", s); sub(/[[:space:]]+$/, "", s)
                low = tolower(s)
                if (low ~ /(^|[^[:alnum:]_])(fail|warn|skip|error|mismatch)/) exit 1
                if (low ~ /capability[[:space:]]+match/) {
                    if (s !~ /^(PASS[[:space:]]+Capability Match|Capability Match[[:space:]]*:[[:space:]]*PASS)$/) exit 1
                    cap++
                }
                if (low ~ /golden[[:space:]]+output/) {
                    if (s !~ /^(PASS[[:space:]]+Golden Output|Golden Output[[:space:]]*:[[:space:]]*PASS)$/) exit 1
                    gold++
                }
            }
            END { if (cap < 1 || gold < 1) exit 1 }
        ' "$qa"; then
            printf 'SKIP: capability qa gate failed (need clean Capability Match PASS and Golden Output PASS)\n'
            emit_label
            return 1
        fi
    fi
    printf 'ALLOW-CLOSE (close-requires: %s)\n' "$close_req"
    return 0
}

self_test() {
    local work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}" td
    check_template
    mkdir -p "$work_base"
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
    t all_checked     0 '^ALLOW-CLOSE' 'close-requires: receipt.md\n- [x] a\n- [X] b\n'
    t one_unchecked   1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n- [x] a\n- [ ] b\n'
    t no_boxes_noreq  1 '^SKIP: missing close-requires:' 'No checkboxes and no close-requires\n'
    t nested_uncheck  1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n- [x] top\n  - [ ] nested\n'
    t fenced_uncheck  1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n```md\n- [ ] inside fence refused fail-closed\n```\n- [x] real\n'
    t bq_fence_close  1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n```\n> ```\n- [ ] open after quoted closer\n'
    t list_fence_hid  1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n- ```\n  ```\n- [ ] open after list fence\n'
    t tab_box         1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n- [\t] tab box\n'
    t nbsp_box        1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n- [\302\240] nbsp box\n'
    t ent_space_box   1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n- [&#32;] html space box\n'
    t ent_brack_box   1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n- &#91; &#93; html bracket box\n'
    t ent_091_box     1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n- &#091; &#093; x\n'
    t ent_lsqb_box    1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n- &lsqb; &rsqb; x\n'
    t ent_005b_box    1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n- &#x005B; &#x005D; x\n'
    t ent_lbrack_tab  1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n- &lbrack;&Tab;&rbrack; x\n'
    t release_label   1 'LABEL: released-in-v0\.79\.0' 'close-requires: receipt.md\n- [ ] open\n' 'v0.79.0'
    t cap_qa_fail     1 '^SKIP: capability qa gate' 'close-requires: apr qa model.gguf\n- [x] done\n' '' 'FAIL Capability Match\n'
    t cap_qa_warn     1 '^SKIP: capability qa gate' 'close-requires: apr qa model.gguf\n- [x] done\n' '' 'WARN Capability Match 1 of 5 mismatched\nPASS Capability Match\nPASS Golden Output\n'
    t cap_qa_mismatch 1 '^SKIP: capability qa gate' 'close-requires: apr qa model.gguf\n- [x] done\n' '' 'PASS Capability Match 1 mismatch\nPASS Golden Output\n'
    t cap_qa_partial  1 '^SKIP: capability qa gate' 'close-requires: apr qa model.gguf\n- [x] done\n' '' 'PASS Capability Match 4 of 5 ok\nPASS Golden Output\n'
    t cap_qa_subfail  1 '^SKIP: capability qa gate' 'close-requires: apr qa model.gguf\n- [x] done\n' '' 'PASS Capability Match\n  FAIL tensor_0\nPASS Golden Output\n'
    t cap_qa_pass     0 '^ALLOW-CLOSE' 'close-requires: apr qa model.gguf\n- [x] done\n' '' 'Date: 2026/12/16\nModel: models/2/3.gguf\nPASS Capability Match\nPASS Golden Output\n'
    t cap_qa_colon    0 '^ALLOW-CLOSE' 'close-requires: apr qa model.gguf\n- [x] done\n' '' 'Capability Match: PASS\nGolden Output: PASS\n'
    t plus_uncheck    1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n+ [ ] open plus\n'
    t ordered_uncheck 1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n1. [ ] open ordered\n'
    t quoted_uncheck  1 '^SKIP: unchecked rows \(1\)' 'close-requires: receipt.md\n> - [ ] open quoted\n'
    t apr_dash_qa     1 '^SKIP: capability qa gate' 'close-requires: apr-qa model.gguf\n- [x] done\n' '' 'FAIL Capability Match\n'
    t apr_under_qa    1 '^SKIP: capability qa gate' 'close-requires: apr_qa model.gguf\n- [x] done\n' '' 'FAIL Capability Match\n'
    t apr_no_sep_qa   1 '^SKIP: capability qa gate' 'close-requires: aprqa model.gguf\n- [x] done\n' '' 'FAIL Capability Match\n'
    t aprender_qa     1 '^SKIP: capability qa gate missing receipt' 'close-requires: aprender qa model.gguf\n- [x] done\n'
    t two_close_req   1 '^SKIP: capability qa gate missing receipt' '```md\nclose-requires: decoy.md\n```\nclose-requires: apr qa model.gguf\n- [x] done\n'
    t qa_pass_fail    1 '^SKIP: capability qa gate' 'close-requires: apr qa model.gguf\n- [x] done\n' '' 'PASS Capability Match 2 of 5 FAIL\nPASS Golden Output\n'
    t qa_spaced_ratio 1 '^SKIP: capability qa gate' 'close-requires: apr qa model.gguf\n- [x] done\n' '' 'PASS Capability Match 4 / 5 ok\nPASS Golden Output\n'
    t qa_nbsp_ratio   1 '^SKIP: capability qa gate' 'close-requires: apr qa model.gguf\n- [x] done\n' '' 'PASS Capability Match 4\302\240of\302\2405 ok\nPASS Golden Output\n'
    t cargo_cli_miss  1 '^SKIP: capability qa gate missing receipt' 'close-requires: cargo run -p apr-cli -- qa model.gguf\n- [x] done\n'
    t cargo_cli_pass  0 '^ALLOW-CLOSE' 'close-requires: cargo run -p apr-cli -- qa model.gguf\n- [x] done\n' '' 'PASS Capability Match\nPASS Golden Output\n'
    t cyrillic_apr    1 '^SKIP: non-ASCII' 'close-requires: \320\260pr qa model.gguf\n- [x] done\n'
    t zwsp_before_qa  1 '^SKIP: non-ASCII' 'close-requires: apr \342\200\213qa model.gguf\n- [x] done\n'
    printf 'check_issue_close_gate --self-test: PASS (38/38 + epic.md template)\n'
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
