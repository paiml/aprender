#!/usr/bin/env bash
# check_v079_spec_no_status.sh — fail-closed doc guard (#8978 I-04):
# Ensures docs/specifications/v0.79.0-speed-parity-spec.md carries requirements
# only and no batch status words (OPEN, MERGED, NEXT) or "Shipped & Planned Batch Map".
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
    hits="$(grep -nE 'Shipped & Planned Batch Map|(^|[^[:alnum:]_])(OPEN|MERGED|NEXT)([^[:alnum:]_]|$)' "$md" || true)"
    if [ -n "$hits" ]; then
        printf 'FAIL: %s contains forbidden batch status prose (status belongs in docs/release/v0.79.0-row-ledger.tsv):\n%s\n' "$md" "$hits" >&2
        return 1
    fi
    printf 'PASS: %s contains no batch status prose\n' "$md"
    return 0
}

self_test() {
    local work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}" td rc=0
    check_spec "$DEFAULT_SPEC"
    mkdir -p "$work_base"
    td="$(mktemp -d "${work_base}/spec-status-selftest.XXXXXX")"
    trap 'rm -rf -- "${td:-}"' RETURN
    for word in OPEN MERGED NEXT; do
        printf '# Spec\n- Batch 1 (%s)\n' "$word" > "$td/$word.md"
        rc=0; check_spec "$td/$word.md" 2>/dev/null || rc=$?
        [ "$rc" -ne 0 ] || die "self-test failed: $word was not rejected"
    done
    printf '# Spec\n## 4. Shipped & Planned Batch Map\n' > "$td/heading.md"
    rc=0; check_spec "$td/heading.md" 2>/dev/null || rc=$?
    [ "$rc" -ne 0 ] || die "self-test failed: Shipped & Planned Batch Map heading was not rejected"
    : > "$td/empty.md"
    rc=0; check_spec "$td/empty.md" 2>/dev/null || rc=$?
    [ "$rc" -ne 0 ] || die "self-test failed: empty spec was not rejected"
    printf 'check_v079_spec_no_status --self-test: PASS (5/5 + real spec)\n'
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
