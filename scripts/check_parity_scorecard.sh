#!/usr/bin/env bash
# check_parity_scorecard.sh — PR-path cargo-free guard verifying:
#   1. I-07 (#8978): contracts/hardware-parity-matrix-v1.yaml and scripts/parity_scorecard.sh
#   2. D-12 (#8978): spec §3 cell table, contract required_cells, and empty-but-valid scorecard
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
        /^[[:space:]]*explicit_not_measured_hardware_matrix:/ { in_eq = 1; next }
        in_eq && /^[[:space:]]{2}[a-z0-9_]+:/ { in_eq = 0 }
        in_eq && /^[[:space:]]*domain:[[:space:]]*"required_cells in \{/ {
            if (index($0, "}") == 0) { exit 2 }
            line = $0
            sub(/^.*\{/, "", line)
            sub(/\}.*$/, "", line)
            n = split(line, arr, ",")
            for (i = 1; i <= n; i++) {
                gsub(/^[[:space:]]+|[[:space:]]+$/, "", arr[i])
                if (arr[i] != "") print arr[i]
            }
            exit 0
        }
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
    [ -f "$spec" ] || { printf 'check_parity_scorecard: error: spec not found: %s\n' "$spec" >&2; return 1; }
    [ -f "$contract" ] || { printf 'check_parity_scorecard: error: contract not found: %s\n' "$contract" >&2; return 1; }
    c_cells="$(extract_contract_cells "$contract")"
    s_cells="$(extract_spec_cells "$spec")"
    [ -n "$c_cells" ] || { printf 'check_parity_scorecard: error: anti-vacuity: 0 cells parsed from %s\n' "$contract" >&2; return 1; }
    [ -n "$s_cells" ] || { printf 'check_parity_scorecard: error: anti-vacuity: 0 cells parsed from §3 of %s\n' "$spec" >&2; return 1; }
    c_cnt="$(printf '%s\n' "$c_cells" | wc -l | tr -d '[:space:]')"
    [ "$c_cnt" -eq 9 ] || { printf 'check_parity_scorecard: error: expected 9 cells in %s, got %s\n' "$contract" "$c_cnt" >&2; return 1; }
    if [ "$c_cells" != "$s_cells" ]; then
        printf 'check_parity_scorecard: spec §3 and contract cells differ:\n--- contract ---\n%s\n--- spec §3 ---\n%s\n' "$c_cells" "$s_cells" >&2
        return 1
    fi
    return 0
}

check_empty_scorecard() {
    local contract="$1" work_base="${TMPDIR:-${RUNNER_TEMP:-/mnt/nvme-raid0/tmp}}" td out_md rows wasm_rows nm_rows
    mkdir -p "$work_base"
    td="$(mktemp -d "${work_base}/d12-empty.XXXXXX")"
    trap 'rm -rf -- "${td:-}"' RETURN
    mkdir -p "$td/receipts"
    printf '{"cell":"cuda_x64","state":"NOT_MEASURED"}\n' > "$td/receipts/placeholder.json"
    out_md="$(bash "$SCRIPT_DIR/parity_scorecard.sh" --contract "$contract" --dir "$td/receipts" --format markdown)"
    rows="$(printf '%s\n' "$out_md" | grep -cE '^\| `[a-z0-9_]+` \|' || true)"
    wasm_rows="$(printf '%s\n' "$out_md" | grep -cE '^\| `wasm_[a-z0-9_]+` \|' || true)"
    nm_rows="$(printf '%s\n' "$out_md" | grep -cE '^\| `[a-z0-9_]+` \|.*NOT_MEASURED' || true)"
    [ "$rows" -eq 9 ] || die "empty-but-valid scorecard printed $rows rows, want 9"
    [ "$wasm_rows" -eq 2 ] || die "empty-but-valid scorecard printed $wasm_rows wasm rows, want 2"
    [ "$nm_rows" -eq 9 ] || die "empty-but-valid scorecard printed $nm_rows NOT_MEASURED rows, want 9"
}

self_test_d12() {
    local spec="$REPO_ROOT/docs/specifications/v0.79.0-speed-parity-spec.md"
    local contract="$REPO_ROOT/contracts/hardware-parity-matrix-v1.yaml"
    local work_base="${TMPDIR:-${RUNNER_TEMP:-/mnt/nvme-raid0/tmp}}" td rc=0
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
