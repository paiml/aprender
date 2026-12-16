#!/usr/bin/env bash
# check_msrv.sh — verify workspace package `rust-version.workspace = true` pins
# via `aprender-ci-tools::msrv_pins` (real `toml` parser, zero jq) and MSRV build (#8467 KZN-MSRV).
# Usage: check_msrv.sh [--check-pins | --self-test | --help]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
die() { printf 'check_msrv: error: %s\n' "$*" >&2; exit 2; }

run_pin_tests() {
    cargo test --manifest-path "$REPO_ROOT/Cargo.toml" -p aprender-ci-tools --lib msrv_pins
}

case "${1:-}" in
    -h|--help) printf 'Usage: %s [--check-pins | --self-test | --help]\n' "$0"; exit 2 ;;
    --self-test|--check-pins) run_pin_tests; exit $? ;;
esac

cd "$REPO_ROOT"
run_pin_tests
MSRV="$(awk '/^\[workspace\.package\]/{f=1;next}/^\[/{f=0}f&&/^rust-version[[:space:]]*=/{s=$0;sub(/^[^"]*"/,"",s);sub(/".*$/,"",s);print s;exit}' Cargo.toml)"
[ -n "$MSRV" ] || die "could not read [workspace.package] rust-version from Cargo.toml"
echo "Declared MSRV (Cargo.toml rust-version): $MSRV"
if ! grep -q "^${MSRV}" <<< "$(rustup toolchain list 2>/dev/null)" ; then
    rustup toolchain install "${MSRV}" --profile minimal --no-self-update
fi
cargo "+${MSRV}" check --workspace
