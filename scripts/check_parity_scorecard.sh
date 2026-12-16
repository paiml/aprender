#!/usr/bin/env bash
# check_parity_scorecard.sh — PR-path cargo-free guard verifying:
#   1. I-07 (#8978): contracts/hardware-parity-matrix-v1.yaml and scripts/parity_scorecard.sh
#   2. D-12 (#8978): spec §3 cell table, contract required_cells, and empty-receipt scorecard
#      agree on the exact 9 hardware cells (incl. jetson_uma, wasm_webgpu, wasm_simd128).
# Discovered and executed by `scripts/guard_tree.sh --no-cargo` on every PR inside `pr-light`.
#
# Usage:
#   bash scripts/check_parity_scorecard.sh              # run all checks + self-test
#   bash scripts/check_parity_scorecard.sh --self-test  # run all checks + self-test
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
die() { printf 'check_parity_scorecard: error: %s\n' "$*" >&2; exit 1; }

extract_contract_cells() {
    awk '
        /^[[:space:]]*required_cells:/ { in_rc=1; next }
        in_rc && /^[[:space:]]*-[[:space:]]+/ {
            v = $0
            sub(/^[[:space:]]*-[[:space:]]+/, "", v)
            sub(/[[:space:]]*#.*$/, "", v)
            gsub(/["'\''[:space:]]/, "", v)
            if (v != "") print v
            next
        }
        in_rc && /^[[:space:]]*[^-[:space:]#]/ { in_rc=0 }
    ' "$1" | sort
}

extract_spec_cells() {
    awk '
        /^## 3\./ { in_s3=1; next }
        in_s3 && /^## / { in_s3=0 }
        in_s3 && /^\|[[:space:]]*`[a-z0-9_]+`[[:space:]]*\|/ {
            v = $0
            sub(/^\|[[:space:]]*`/, "", v)
            sub(/`.*$/, "", v)
            print v
        }
    ' "$1" | sort
}

check_spec_contract_sync() {
    local spec="$1" contract="$2" c_cells s_cells c_cnt
    [ -f "$spec" ] || die "spec not found: $spec"
    [ -f "$contract" ] || die "contract not found: $contract"
    c_cells="$(extract_contract_cells "$contract")"
    s_cells="$(extract_spec_cells "$spec")"
    [ -n "$c_cells" ] || die "anti-vacuity: 0 cells parsed from $contract"
    [ -n "$s_cells" ] || die "anti-vacuity: 0 cells parsed from §3 of $spec"
    c_cnt="$(printf '%s\n' "$c_cells" | wc -l | tr -d '[:space:]')"
    [ "$c_cnt" -eq 9 ] || die "expected 9 cells in $contract, got $c_cnt"
    if [ "$c_cells" != "$s_cells" ]; then
        printf 'check_parity_scorecard: spec §3 and contract cells differ:\n--- contract ---\n%s\n--- spec §3 ---\n%s\n' "$c_cells" "$s_cells" >&2
        return 1
    fi
    return 0
}

check_empty_scorecard() {
    local contract="$1" work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}" td out_md rows wasm_rows nm_rows
    mkdir -p "$work_base"
    td="$(mktemp -d "${work_base}/d12-empty.XXXXXX")"
    trap 'rm -rf -- "${td:-}"' RETURN
    mkdir -p "$td/receipts"
    PARITY_CONTRACT="$contract" bash "$SCRIPT_DIR/parity_scorecard.sh" \
        --receipts-dir "$td/receipts" --out-json "$td/out.json" --out-md "$td/out.md" >/dev/null
    out_md="$td/out.md"
    rows="$(grep -cE '^\| `[a-z0-9_]+` \|' "$out_md" || true)"
    wasm_rows="$(grep -cE '^\| `wasm_[a-z0-9_]+` \|' "$out_md" || true)"
    nm_rows="$(grep -cE '^\| `[a-z0-9_]+` \|.*NOT_MEASURED' "$out_md" || true)"
    [ "$rows" -eq 9 ] || die "empty-receipt scorecard printed $rows rows, want 9"
    [ "$wasm_rows" -eq 2 ] || die "empty-receipt scorecard printed $wasm_rows wasm rows, want 2"
    [ "$nm_rows" -eq 9 ] || die "empty-receipt scorecard printed $nm_rows NOT_MEASURED rows, want 9"
}

self_test_d12() {
    local spec="$REPO_ROOT/docs/specifications/v0.79.0-speed-parity-spec.md"
    local contract="$REPO_ROOT/contracts/hardware-parity-matrix-v1.yaml"
    local work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}" td rc=0
    check_spec_contract_sync "$spec" "$contract"
    check_empty_scorecard "$contract"
    mkdir -p "$work_base"
    td="$(mktemp -d "${work_base}/d12-selftest.XXXXXX")"
    trap 'rm -rf -- "${td:-}"' RETURN
    # Mutant 1: rename jetson_uma -> jetson in spec must fail
    sed 's/`jetson_uma`/`jetson`/' "$spec" > "$td/spec_jetson.md"
    rc=0; check_spec_contract_sync "$td/spec_jetson.md" "$contract" 2>/dev/null || rc=$?
    [ "$rc" -ne 0 ] || die "D-12 self-test failed: renamed jetson_uma->jetson was not rejected"
    # Mutant 2: drop wasm_simd128 from spec must fail
    grep -v '`wasm_simd128`' "$spec" > "$td/spec_drop_wasm.md"
    rc=0; check_spec_contract_sync "$td/spec_drop_wasm.md" "$contract" 2>/dev/null || rc=$?
    [ "$rc" -ne 0 ] || die "D-12 self-test failed: dropped wasm_simd128 was not rejected"
    # Mutant 3: empty spec must fail (anti-vacuity)
    : > "$td/spec_empty.md"
    rc=0; check_spec_contract_sync "$td/spec_empty.md" "$contract" 2>/dev/null || rc=$?
    [ "$rc" -ne 0 ] || die "D-12 self-test failed: empty spec was not rejected"
    printf 'check_parity_scorecard D-12: PASS (9/9 spec<->contract sync + 2 WASM + 3/3 mutants killed)\n'
}

case "${1:-}" in
    -h|--help)
        printf 'Usage: %s [--self-test]\n' "$0"
        exit 2
        ;;
    --self-test|"")
        bash "$SCRIPT_DIR/parity_scorecard.sh" --verify-scorecard
        self_test_d12
        ;;
    *)
        printf 'check_parity_scorecard: unknown argument: %s\n' "$1" >&2
        exit 2
        ;;
esac
