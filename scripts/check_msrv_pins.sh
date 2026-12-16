#!/usr/bin/env bash
# check_msrv_pins.sh — PR-path cargo-free guard verifying every workspace package
# manifest (root Cargo.toml + crates/*/Cargo.toml) pins `rust-version.workspace = true`
# (#8467 KZN-MSRV). Discovered and executed by `scripts/guard_tree.sh --no-cargo`
# on every PR inside `pr-light`.
#
# Usage:
#   bash scripts/check_msrv_pins.sh              # check workspace package pins
#   bash scripts/check_msrv_pins.sh --self-test  # run check_msrv.sh --self-test (8/8)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case "${1:-}" in
    -h|--help)
        printf 'Usage: %s [--self-test]\n' "$0"
        exit 2
        ;;
    --self-test)
        exec bash "$SCRIPT_DIR/check_msrv.sh" --self-test
        ;;
    "")
        exec bash "$SCRIPT_DIR/check_msrv.sh" --check-pins
        ;;
    *)
        printf 'check_msrv_pins: unknown argument: %s\n' "$1" >&2
        exit 2
        ;;
esac
