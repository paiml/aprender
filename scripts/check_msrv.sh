#!/usr/bin/env bash
# check_msrv.sh — verify workspace MSRV pins via aprender-ci-tools::msrv_pins and MSRV build (#8467 KZN-MSRV).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
run_pins() { cargo test --manifest-path "$REPO_ROOT/Cargo.toml" -p aprender-ci-tools --lib msrv_pins; }
case "${1:-}" in
    -h|--help) printf 'Usage: %s [--check-pins | --self-test | --help]\n' "$0"; exit 2 ;;
    --self-test|--check-pins) run_pins; exit $? ;;
esac
cd "$REPO_ROOT"; run_pins
MSRV="$(awk '/^\[workspace\.package\]/{f=1;next}/^\[/{f=0}f&&/^rust-version[[:space:]]*=/{sub(/^[^"]*"/,"");sub(/".*$/,"");print;exit}' Cargo.toml)"
[ -n "$MSRV" ] || { printf 'check_msrv: missing [workspace.package].rust-version\n' >&2; exit 2; }
grep -q "^${MSRV}" <<< "$(rustup toolchain list 2>/dev/null)" || rustup toolchain install "${MSRV}" --profile minimal --no-self-update
cargo "+${MSRV}" check --workspace
