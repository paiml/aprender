#!/usr/bin/env bash
# check_v079_spec_no_status.sh — fail-closed doc guard (#8978 I-04):
# Ensures docs/specifications/v0.79.0-speed-parity-spec.md carries requirements
# only and no batch/PR status headings, status tables, or PR-tracked status bullets.
# Discovered and executed by `scripts/guard_tree.sh --no-cargo` inside `pr-light`.
# Usage: bash scripts/check_v079_spec_no_status.sh [--self-test | --check <md>]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DEFAULT_SPEC="$REPO_ROOT/docs/specifications/v0.79.0-speed-parity-spec.md"
die() { printf 'check_v079_spec_no_status: error: %s\n' "$*" >&2; exit 2; }

check_spec() {
    local md="$1" hits
    [ -s "$md" ] || { printf 'FAIL: spec missing or empty (anti-vacuity): %s\n' "$md" >&2; return 1; }
    hits="$(awk '
        BEGIN {
            paren_re = "[(\\[][[:space:]*_`]*((#[0-9]+)[[:space:],:-]*)?(open|merged|next|done|pass|fail|shipped)[[:space:]*_`]*([,:;][^)\\]]*)?[)\\]]"
            pr_status_re = "#[0-9]+[[:space:]\\)\\],:\\-\\*`]{1,8}(open|merged|next|done|pass|fail|shipped)([^[:alnum:]_-]|$)"
            batch_pr_re = "(^|[^[:alnum:]_])batch[[:space:]]+[0-9]+.*\\(#?[0-9]+.*(open|merged|next|done|pass|fail|shipped)([^[:alnum:]_-]|$)"
            batch_paren_re = "(^|[^[:alnum:]_])batch[[:space:]]+[0-9]+[[:space:]]*\\([[:space:]]*(next[[:space:]]+step|open|merged|wip|todo|done)([^[:alnum:]_-]|$)"
            batch_state_re = "(^|[^[:alnum:]_])batch[[:space:]]+[0-9]+[[:space:]]+(is[[:space:]]+)?(merged|open|closed|pending|done|complete)([^[:alnum:]_-]|$)"
            pr_paren_re = "\\(#[0-9]+[[:space:]]+(is[[:space:]]+)?(merged|open|closed|done|shipped)([^[:alnum:]_-]|$)"
            cell_re = "\\|[[:space:]*_`]*(open([[:space:]]+pr)?|merged|next|done|pass|fail|shipped)([[:space:]*_`,:;!]|\\||$)"
        }
        {
            low = tolower($0)
            bad = 0
            is_bullet = (low ~ /^[[:space:]]*([-*+]|[0-9]+\.)[[:space:]]/)
            is_table = (low ~ /^[[:space:]]*\|.*\|/)
            if (low ~ /^[[:space:]]*#{1,6}[[:space:]].*((batch|status).*map|batch[[:space:]]+status|status[[:space:]]*:)/) {
                bad = 1
            } else if (low ~ batch_pr_re || low ~ batch_paren_re || low ~ batch_state_re || low ~ pr_paren_re) {
                bad = 1
            } else if (is_table && low ~ cell_re) {
                bad = 1
            } else if (is_bullet && (low ~ paren_re || low ~ pr_status_re)) {
                bad = 1
            }
            if (bad) printf "%d:%s\n", NR, $0
        }
    ' "$md" || true)"
    if [ -n "$hits" ]; then
        printf 'FAIL: %s contains forbidden batch status prose (status belongs in docs/release/v0.79.0-row-ledger.tsv):\n%s\n' "$md" "$hits" >&2
        return 1
    fi
    printf 'PASS: %s contains no batch status prose\n' "$md"
    return 0
}

expect_reject() {
    local file="$1" label="$2" rc=0
    check_spec "$file" 2>/dev/null || rc=$?
    [ "$rc" -ne 0 ] || die "self-test failed: $label was not rejected"
}

expect_pass() {
    local file="$1" label="$2" rc=0
    check_spec "$file" >/dev/null 2>&1 || rc=$?
    [ "$rc" -eq 0 ] || die "self-test failed: $label was falsely rejected"
}

self_test() {
    local work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}" td
    check_spec "$DEFAULT_SPEC"
    mkdir -p "$work_base"
    td="$(mktemp -d "${work_base}/spec-status-selftest.XXXXXX")"
    trap 'rm -rf -- "${td:-}"' RETURN
    for word in OPEN MERGED NEXT Merged Open; do
        printf '# Spec\n- Batch 1 (%s)\n' "$word" > "$td/$word.md"
        expect_reject "$td/$word.md" "bullet ($word)"
    done
    printf '# Spec\n## 4. Shipped & Planned Batch Map\n' > "$td/heading.md"
    expect_reject "$td/heading.md" "Shipped & Planned Batch Map heading"
    printf '# Spec\n## 4. Batch Status Map\n' > "$td/batch_status_map.md"
    expect_reject "$td/batch_status_map.md" "Batch Status Map heading"
    printf '# Spec\n| Batch | Status |\n| --- | --- |\n| 1 | done |\n' > "$td/table_done.md"
    expect_reject "$td/table_done.md" "table row | 1 | done |"
    printf '# Spec\n| 17 | PASS |\n' > "$td/table_pass.md"
    expect_reject "$td/table_pass.md" "table row | 17 | PASS |"
    printf '# Spec\n| I-01 | PASS ✅ |\n' > "$td/table_pass_emoji.md"
    expect_reject "$td/table_pass_emoji.md" "table row | I-01 | PASS ✅ |"
    printf '# Spec\n| Batch 18 | Open PR |\n' > "$td/table_open_pr.md"
    expect_reject "$td/table_open_pr.md" "table row | Batch 18 | Open PR |"
    printf '# Spec\n## Status: PASS\n' > "$td/heading_status_pass.md"
    expect_reject "$td/heading_status_pass.md" "heading ## Status: PASS"
    printf '# Spec\n## Batch Status\n' > "$td/heading_batch_status.md"
    expect_reject "$td/heading_batch_status.md" "heading ## Batch Status"
    printf '# Spec\nBatch 18 (#8964, OPEN): pending review\n' > "$td/prose_batch_open.md"
    expect_reject "$td/prose_batch_open.md" "prose Batch 18 (#8964, OPEN)"
    printf '# Spec\n- Shipped item (#8964 is merged)\n' > "$td/bullet_is_merged.md"
    expect_reject "$td/bullet_is_merged.md" "bullet (#8964 is merged)"
    printf '# Spec\n- Row I-01 (#8956, MERGED)\n' > "$td/row_merged.md"
    expect_reject "$td/row_merged.md" "bullet Row I-01 (#8956, MERGED)"
    printf '# Spec\n- Batch 17 (#8956): shipped\n' > "$td/batch_shipped.md"
    expect_reject "$td/batch_shipped.md" "bullet Batch 17 (#8956): shipped"
    printf '# Spec\n- Batch 1 (Next step)\n' > "$td/batch_next_step.md"
    expect_reject "$td/batch_next_step.md" "bullet Batch 1 (Next step)"
    printf '# Spec\nBatch 17 is merged.\n' > "$td/batch_is_merged.md"
    expect_reject "$td/batch_is_merged.md" "prose Batch 17 is merged."
    printf '# Spec\nThe OPEN(2) call must fail closed.\n' > "$td/open_syscall.md"
    expect_pass "$td/open_syscall.md" "legitimate OPEN(2) syscall prose"
    printf '# Spec\n- Baseline comparator (open-source llama.cpp)\n' > "$td/open_source.md"
    expect_pass "$td/open_source.md" "legitimate (open-source llama.cpp)"
    printf '# Spec\nThe next batch of parity runs is scheduled after review.\n' > "$td/next_batch_prose.md"
    expect_pass "$td/next_batch_prose.md" "legitimate next batch prose"
    : > "$td/empty.md"
    expect_reject "$td/empty.md" "empty spec"
    printf 'check_v079_spec_no_status --self-test: PASS (23/23 + real spec)\n'
    exit 0
}

case "${1:-}" in
    -h|--help)
        printf 'Usage: %s [--self-test | --check <md>]\n' "$0"
        exit 2
        ;;
    --self-test|"")
        self_test
        ;;
    --check)
        check_spec "${2:?--check requires markdown path}"
        ;;
    *)
        die "unknown argument: $1"
        ;;
esac
