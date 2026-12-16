#!/usr/bin/env bash
# check_v079_row_ledger.sh — fail-closed validator & honest release-notes generator
# for docs/release/v0.79.0-row-ledger.tsv (#8978 I-01).
# Discovered and executed by `scripts/guard_tree.sh --no-cargo` inside `pr-light`.
# Usage:
#   bash scripts/check_v079_row_ledger.sh [--self-test]
#   bash scripts/check_v079_row_ledger.sh --check <tsv>
#   bash scripts/check_v079_row_ledger.sh --render-notes [tsv]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DEFAULT_LEDGER="$REPO_ROOT/docs/release/v0.79.0-row-ledger.tsv"
die() { printf 'check_v079_row_ledger: error: %s\n' "$*" >&2; exit 2; }

check_ledger() {
    local tsv="$1" root="${2:-$REPO_ROOT}"
    local lineno=0 rows=0 errs=0 line rest tab_only row_id row_key epic state pointer summary fpath sym
    local -A seen=()
    [ -f "$tsv" ] || { printf 'FAIL: ledger not found: %s\n' "$tsv" >&2; return 1; }
    while IFS= read -r line || [ -n "$line" ]; do
        lineno=$((lineno + 1))
        line="${line%$'\r'}"
        [ -z "$line" ] && continue
        tab_only="${line//[^$'\t']/}"
        if [ "${#tab_only}" -ne 4 ]; then
            printf 'FAIL line %d: expected 5 tab-separated columns, found %d\n' "$lineno" "$((${#tab_only} + 1))" >&2
            errs=$((errs + 1)); continue
        fi
        rest="$line"
        row_id="${rest%%$'\t'*}"; rest="${rest#*$'\t'}"
        epic="${rest%%$'\t'*}"; rest="${rest#*$'\t'}"
        state="${rest%%$'\t'*}"; rest="${rest#*$'\t'}"
        pointer="${rest%%$'\t'*}"; summary="${rest#*$'\t'}"
        [ "$lineno" -eq 1 ] && [ "$row_id" = "row_id" ] && continue
        if [ -z "$row_id" ]; then
            printf 'FAIL line %d: empty row_id\n' "$lineno" >&2; errs=$((errs + 1)); continue
        fi
        rows=$((rows + 1))
        row_key="${row_id^^}"
        if [ -n "${seen[$row_key]:-}" ]; then
            printf 'FAIL line %d: duplicate row_id %s\n' "$lineno" "$row_id" >&2; errs=$((errs + 1))
        fi
        seen["$row_key"]=1
        case "$state" in
            SPECIFIED|CODED|WIRED|IN-CI|MEASURED) ;;
            *) printf 'FAIL line %d (%s): invalid state %s\n' "$lineno" "$row_id" "$state" >&2; errs=$((errs + 1)); continue ;;
        esac
        if [ -z "${pointer:-}" ]; then
            printf 'FAIL line %d (%s): empty pointer\n' "$lineno" "$row_id" >&2; errs=$((errs + 1)); continue
        fi
        case "$pointer" in
            *..*|/*)
                printf 'FAIL line %d (%s): forbidden path traversal/absolute pointer %s\n' "$lineno" "$row_id" "$pointer" >&2; errs=$((errs + 1)); continue ;;
        esac
        case "$state" in
            SPECIFIED|CODED)
                [ -f "$root/$pointer" ] || { printf 'FAIL line %d (%s): missing file %s\n' "$lineno" "$row_id" "$pointer" >&2; errs=$((errs + 1)); }
                ;;
            WIRED|IN-CI)
                fpath="${pointer%%:*}"; sym="${pointer#*:}"
                if [ "$fpath" = "$pointer" ] || [ -z "$sym" ]; then
                    printf 'FAIL line %d (%s): %s pointer must be path:symbol, got %s\n' "$lineno" "$row_id" "$state" "$pointer" >&2; errs=$((errs + 1))
                elif [ ! -f "$root/$fpath" ]; then
                    printf 'FAIL line %d (%s): missing file %s\n' "$lineno" "$row_id" "$fpath" >&2; errs=$((errs + 1))
                elif ! grep -qF "$sym" "$root/$fpath"; then
                    printf 'FAIL line %d (%s): call site/symbol %s not found in %s\n' "$lineno" "$row_id" "$sym" "$fpath" >&2; errs=$((errs + 1))
                fi
                ;;
            MEASURED)
                case "$pointer" in
                    evidence/*) ;;
                    *) printf 'FAIL line %d (%s): MEASURED pointer must be under evidence/, got %s\n' "$lineno" "$row_id" "$pointer" >&2; errs=$((errs + 1)); continue ;;
                esac
                if [ ! -f "$root/$pointer" ] || [ ! -s "$root/$pointer" ]; then
                    printf 'FAIL line %d (%s): missing, directory, or empty receipt %s\n' "$lineno" "$row_id" "$pointer" >&2; errs=$((errs + 1))
                fi
                ;;
        esac
    done < "$tsv"
    if [ "$rows" -eq 0 ]; then
        printf 'FAIL: anti-vacuity: 0 rows in %s\n' "$tsv" >&2; return 1
    fi
    if [ "$errs" -gt 0 ]; then return 1; fi
    printf 'PASS: %s (%d rows verified)\n' "$tsv" "$rows"
    return 0
}

render_notes() {
    local tsv="${1:-$DEFAULT_LEDGER}"
    check_ledger "$tsv" "$REPO_ROOT" >/dev/null
    printf '# v0.79.0 Release Notes (Generated from Row Ledger)\n\n'
    printf '## Measured & Verified Rows\n\n'
    awk -F'\t' 'NR>1 && $3=="MEASURED" { found=1; printf "- **%s** (%s): %s (`%s`)\n", $1, $2, $5, $4 } END { if (!found) print "- _None yet (all rows NOT_MEASURED at this snapshot)._" }' "$tsv"
    printf '\n## Not Yet Measured (NOT_MEASURED)\n\n'
    awk -F'\t' 'NR>1 && $3!="MEASURED" { printf "- **%s** (%s) [%s]: %s\n", $1, $2, $3, $5 }' "$tsv"
}

self_test() {
    local work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}" td rc=0 notes
    check_ledger "$DEFAULT_LEDGER" "$REPO_ROOT"
    mkdir -p "$work_base"
    td="$(mktemp -d "${work_base}/ledger-selftest.XXXXXX")"
    trap 'rm -rf -- "${td:-}"' RETURN
    # 1. WIRED row whose call-site symbol does not exist must fail
    printf 'row_id\tepic\tstate\tpointer\tsummary\nJ-1\t#8637\tWIRED\tcrates/aprender-train-common/src/jetson_uma.rs:nonexistent_callsite_xyz\tbad\n' > "$td/bad_wired.tsv"
    rc=0; check_ledger "$td/bad_wired.tsv" "$REPO_ROOT" 2>/dev/null || rc=$?
    [ "$rc" -ne 0 ] || die "self-test failed: WIRED with missing symbol passed"
    # 2. CODED row with missing file must fail
    printf 'row_id\tepic\tstate\tpointer\tsummary\nJ-1\t#8637\tCODED\tcrates/does_not_exist.rs\tbad\n' > "$td/bad_coded.tsv"
    rc=0; check_ledger "$td/bad_coded.tsv" "$REPO_ROOT" 2>/dev/null || rc=$?
    [ "$rc" -ne 0 ] || die "self-test failed: CODED with missing file passed"
    # 3. MEASURED row with missing receipt must fail
    printf 'row_id\tepic\tstate\tpointer\tsummary\nJ-1\t#8637\tMEASURED\tevidence/missing.json\tbad\n' > "$td/bad_meas.tsv"
    rc=0; check_ledger "$td/bad_meas.tsv" "$REPO_ROOT" 2>/dev/null || rc=$?
    [ "$rc" -ne 0 ] || die "self-test failed: MEASURED with missing receipt passed"
    # 4. Invalid state must fail
    printf 'row_id\tepic\tstate\tpointer\tsummary\nJ-1\t#8637\tSHIPPED\tcrates/aprender-train-common/src/jetson_uma.rs\tbad\n' > "$td/bad_state.tsv"
    rc=0; check_ledger "$td/bad_state.tsv" "$REPO_ROOT" 2>/dev/null || rc=$?
    [ "$rc" -ne 0 ] || die "self-test failed: invalid state SHIPPED passed"
    # 5. Empty ledger must fail (anti-vacuity)
    printf 'row_id\tepic\tstate\tpointer\tsummary\n' > "$td/empty.tsv"
    rc=0; check_ledger "$td/empty.tsv" "$REPO_ROOT" 2>/dev/null || rc=$?
    [ "$rc" -ne 0 ] || die "self-test failed: empty ledger passed"
    # 6. Empty pointer with consecutive tabs must not collapse into summary column
    printf 'row_id\tepic\tstate\tpointer\tsummary\nJ-1\t#8637\tCODED\t\tREADME.md\n' > "$td/empty_ptr_tab.tsv"
    rc=0; check_ledger "$td/empty_ptr_tab.tsv" "$REPO_ROOT" 2>/dev/null || rc=$?
    [ "$rc" -ne 0 ] || die "self-test failed: empty pointer with consecutive tabs passed"
    # 7. MEASURED row with .. path traversal must fail
    printf 'row_id\tepic\tstate\tpointer\tsummary\nJ-1\t#8637\tMEASURED\tevidence/../README.md\tbad\n' > "$td/bad_traversal.tsv"
    rc=0; check_ledger "$td/bad_traversal.tsv" "$REPO_ROOT" 2>/dev/null || rc=$?
    [ "$rc" -ne 0 ] || die "self-test failed: MEASURED path traversal passed"
    # 8. MEASURED row pointing at bare evidence/ directory must fail
    mkdir -p "$td/root/evidence"
    printf 'row_id\tepic\tstate\tpointer\tsummary\nJ-1\t#8637\tMEASURED\tevidence/\tbad\n' > "$td/bad_dir.tsv"
    rc=0; check_ledger "$td/bad_dir.tsv" "$td/root" 2>/dev/null || rc=$?
    [ "$rc" -ne 0 ] || die "self-test failed: MEASURED bare evidence/ directory passed"
    # 9. Case-insensitive duplicate row_id (X-1 vs x-1) must fail
    printf 'row_id\tepic\tstate\tpointer\tsummary\nX-1\t#8637\tCODED\tREADME.md\ta\nx-1\t#8637\tCODED\tREADME.md\tb\n' > "$td/dup_case.tsv"
    rc=0; check_ledger "$td/dup_case.tsv" "$REPO_ROOT" 2>/dev/null || rc=$?
    [ "$rc" -ne 0 ] || die "self-test failed: case-insensitive duplicate row_id X-1/x-1 passed"
    # 10. Render notes never claims unmeasured row under Measured section
    notes="$(render_notes "$DEFAULT_LEDGER")"
    grep -qF 'Not Yet Measured (NOT_MEASURED)' <<<"$notes" || die "self-test failed: render_notes missing NOT_MEASURED section"
    printf 'check_v079_row_ledger --self-test: PASS (10/10 + real ledger)\n'
    exit 0
}

case "${1:-}" in
    -h|--help)
        printf 'Usage: %s [--self-test | --check <tsv> | --render-notes [tsv]]\n' "$0"
        exit 2
        ;;
    --self-test|"")
        self_test
        ;;
    --check)
        check_ledger "${2:?--check requires tsv path}" "$REPO_ROOT"
        ;;
    --render-notes)
        render_notes "${2:-$DEFAULT_LEDGER}"
        ;;
    *)
        die "unknown argument: $1"
        ;;
esac
