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
            pr_paren_re = "\\(#[0-9]+[[:space:]]+(is[[:space:]]+)?(merged|open|closed|done|shipped|in[[:space:]]+progress)([^[:alnum:]_-]|$)"
            cell_re = "\\|[[:space:]*_`]*(open([[:space:]]+pr)?|merged|next|done|pass|fail|shipped|landed|finished|in[[:space:]]+(progress|review))([[:space:]*_`,:;!]|\\||$)"
            pr_cell_re = "\\|[[:space:]`]*#[0-9]+[`[:space:]]*\\|"
            batch_prov_re = "\\(batch[[:space:]]+[0-9]+,[[:space:]]*`?#[0-9]+`?\\):?[[:space:]]*$"
            req_bullet_re = "^[[:space:]]*-[[:space:]]+\\*\\*[a-z]+-[0-9]+"
        }
        {
            low = tolower($0); bad = 0
            is_bullet = (low ~ /^[[:space:]]*([-*+]|[0-9]+\.)[[:space:]]/)
            is_table = (low ~ /^[[:space:]]*\|.*\|/)
            if (low ~ /^[[:space:]]*#{1,6}[[:space:]].*(batch|batches|landed|status)/ && low !~ /^[[:space:]]*##[[:space:]]+4\.[[:space:]]+row status & release tracking[[:space:]]*$/) {
                bad = 1
            } else if (low ~ /(^|[^[:alnum:]_])batch[[:space:]]+[0-9]+/ && (is_bullet || is_table || low !~ batch_prov_re)) {
                bad = 1
            } else if (is_table && (low ~ cell_re || low ~ pr_cell_re)) {
                bad = 1
            } else if (is_bullet && (low ~ paren_re || (low ~ /#[0-9]+/ && low !~ req_bullet_re))) {
                bad = 1
            } else if (low ~ pr_paren_re) {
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
    printf '# Spec\n- Batch 1 — NEXT STEP\n' > "$td/batch_emdash_next.md"
    expect_reject "$td/batch_emdash_next.md" "bullet Batch 1 — NEXT STEP"
    printf '# Spec\n- Batch 1: merged\n' > "$td/batch_colon_merged.md"
    expect_reject "$td/batch_colon_merged.md" "bullet Batch 1: merged"
    printf '# Spec\n- Batch 22 (#8970, in progress)\n' > "$td/batch_in_progress.md"
    expect_reject "$td/batch_in_progress.md" "bullet Batch 22 (#8970, in progress)"
    printf '# Spec\n## 4. Batch Milestones\n' > "$td/heading_milestones.md"
    expect_reject "$td/heading_milestones.md" "heading ## 4. Batch Milestones"
    printf '# Spec\n## 4. Batch Progress\n' > "$td/heading_progress.md"
    expect_reject "$td/heading_progress.md" "heading ## 4. Batch Progress"
    printf '# Spec\n- Batch 20 — in review\n' > "$td/batch_in_review.md"; expect_reject "$td/batch_in_review.md" "Batch 20 — in review"
    printf '# Spec\n| Batch 18 | Jetson fix | in review |\n' > "$td/table_in_review.md"; expect_reject "$td/table_in_review.md" "| Batch 18 | in review |"
    printf '# Spec\nBatch 20 has landed on main.\n' > "$td/batch_landed.md"; expect_reject "$td/batch_landed.md" "Batch 20 has landed on main."
    printf '# Spec\n- Batch 18 (#8964) finished\n' > "$td/batch_finished.md"; expect_reject "$td/batch_finished.md" "- Batch 18 (#8964) finished"
    printf '# Spec\n- Sync TMPDIR fix (#8964) finished\n' > "$td/sync_finished.md"; expect_reject "$td/sync_finished.md" "- Sync TMPDIR fix (#8964) finished"
    printf '# Spec\n| Jetson fix | #8964 | landed |\n' > "$td/table_pr_landed.md"; expect_reject "$td/table_pr_landed.md" "| Jetson fix | #8964 | landed |"
    printf '# Spec\n## Landed batches\n' > "$td/heading_landed.md"; expect_reject "$td/heading_landed.md" "## Landed batches"
    printf '# Spec\nThe OPEN(2) call must fail closed.\n' > "$td/open_syscall.md"
    expect_pass "$td/open_syscall.md" "legitimate OPEN(2) syscall prose"
    printf '# Spec\n- Baseline comparator (open-source llama.cpp)\n' > "$td/open_source.md"
    expect_pass "$td/open_source.md" "legitimate (open-source llama.cpp)"
    printf '# Spec\nThe next batch of parity runs is scheduled after review.\n' > "$td/next_batch_prose.md"
    expect_pass "$td/next_batch_prose.md" "legitimate next batch prose"
    : > "$td/empty.md"
    expect_reject "$td/empty.md" "empty spec"
    printf 'check_v079_spec_no_status --self-test: PASS (35/35 + real spec)\n'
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
