#!/usr/bin/env bash
# check_parity_scorecard.sh — PR-path cargo-free guard verifying
# contracts/hardware-parity-matrix-v1.yaml and scripts/parity_scorecard.sh
# (#8978 I-07). Discovered and executed by `scripts/guard_tree.sh --no-cargo`
# on every PR inside `pr-light`.
#
# Usage:
#   bash scripts/check_parity_scorecard.sh              # run --verify-scorecard (13/13)
#   bash scripts/check_parity_scorecard.sh --self-test  # run --verify-scorecard (13/13)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case "${1:-}" in
    -h|--help)
        printf 'Usage: %s [--self-test]\n' "$0"
        exit 2
        ;;
    --self-test|"")
        exec bash "$SCRIPT_DIR/parity_scorecard.sh" --verify-scorecard
        ;;
    *)
        printf 'check_parity_scorecard: unknown argument: %s\n' "$1" >&2
        exit 2
        ;;
esac
