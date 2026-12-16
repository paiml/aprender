#!/usr/bin/env bash
# check_msrv.sh — verify every workspace package resolves to the declared workspace MSRV
# via `cargo metadata --no-deps --format-version 1` and builds on that MSRV (#8467 KZN-MSRV).
# Usage: check_msrv.sh [--check-pins [dir] | --self-test | --help]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
die() { printf 'check_msrv: error: %s\n' "$*" >&2; exit 2; }

declared_workspace_msrv() {
    awk '
        /^[[:space:]]*\[workspace\.package\][[:space:]]*(#.*)?$/ { in_wp = 1; next }
        /^[[:space:]]*\[/ { in_wp = 0 }
        in_wp && /^[[:space:]]*rust-version[[:space:]]*=[[:space:]]*"[0-9]+\.[0-9]+(\.[0-9]+)?"/ {
            s = $0; sub(/^[^"]*"/, "", s); sub(/".*$/, "", s); print s; exit 0
        }
    ' "$1"
}

check_pins() {
    local root="${1:-$REPO_ROOT}" root_toml msrv meta total bad
    root_toml="$root/Cargo.toml"
    [ -f "$root_toml" ] || die "root Cargo.toml not found under $root"
    msrv=$(declared_workspace_msrv "$root_toml")
    [ -n "$msrv" ] || { printf 'check_msrv: %s lacks [workspace.package] rust-version = "X.Y"\n' "$root_toml" >&2; return 1; }
    meta=$(cargo metadata --no-deps --format-version 1 --offline --manifest-path "$root_toml") \
        || { printf 'check_msrv: cargo metadata failed for %s\n' "$root_toml" >&2; return 1; }
    total=$(jq -r '.packages | length' <<<"$meta")
    [ "${total:-0}" -gt 0 ] || die "anti-vacuity: 0 workspace packages under $root"
    bad=$(jq -r --arg m "$msrv" '.packages[] | select(.rust_version != $m) | "\(.name): rust_version=\(.rust_version // "null") (want \($m))"' <<<"$meta")
    if [ -n "$bad" ]; then
        printf 'check_msrv: MSRV mismatch under %s:\n%s\n' "$root" "$bad" >&2
        return 1
    fi
    printf 'check_msrv --check-pins: PASS (%s workspace packages match MSRV %s via cargo metadata)\n' "$total" "$msrv"
}

self_test() {
    local work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}" td; mkdir -p "$work_base"
    td=$(mktemp -d "${work_base}/msrv-selftest.XXXXXX")
    trap 'rm -rf -- "${td:-}"' RETURN
    t() {
        local name="$1" want="$2" root_body="$3" pkg_body="${4:-}" rc=0
        mkdir -p "$td/$name"
        printf '%b' "$root_body" > "$td/$name/Cargo.toml"
        if [ -n "$pkg_body" ]; then
            mkdir -p "$td/$name/crates/a/src"
            printf 'pub fn f() {}\n' > "$td/$name/crates/a/src/lib.rs"
            printf '%b' "$pkg_body" > "$td/$name/crates/a/Cargo.toml"
        fi
        if grep -q '^\[package\]' "$td/$name/Cargo.toml"; then
            mkdir -p "$td/$name/src"; printf 'pub fn r() {}\n' > "$td/$name/src/lib.rs"
        fi
        (check_pins "$td/$name") >/dev/null 2>&1 || rc=$?
        if [ "$want" = 0 ]; then [ "$rc" -eq 0 ] || die "self-test $name: wanted 0, got $rc"
        else [ "$rc" -ne 0 ] || die "self-test $name: expected refusal, got 0"; fi
    }
    local wp='[workspace]\nresolver = "2"\nmembers = ["crates/a"]\n[workspace.package]\nrust-version = "1.91"\n'
    t ok        0 "$wp" '[package]\nname = "a"\nversion = "0.1.0"\nedition = "2021"\nrust-version.workspace = true\n'
    t spacedpkg 0 "$wp" '[ package ]\nname = "a"\nversion = "0.1.0"\nedition = "2021"\nrust-version = { workspace = true }\n'
    t lit       1 "$wp" '[package]\nname = "a"\nversion = "0.1.0"\nedition = "2021"\nrust-version = "1.75"\n'
    t miss      1 "$wp" '[package]\nname = "a"\nversion = "0.1.0"\nedition = "2021"\n'
    t rootlit   1 "${wp}[package]\nname = \"r\"\nversion = \"0.1.0\"\nedition = \"2021\"\nrust-version = \"1.10\"\n" \
                  '[package]\nname = "a"\nversion = "0.1.0"\nedition = "2021"\nrust-version.workspace = true\n'
    t uesc      1 "$wp" '["\\u0070ackage"]\nname = "a"\nversion = "0.1.0"\nedition = "2021"\nrust-version = "1.10"\n'
    t dotlit    1 "$wp" 'package.name = "a"\npackage.version = "0.1.0"\npackage.edition = "2021"\npackage.rust-version = "1.10"\n'
    t empty     1 '[workspace]\nresolver = "2"\nmembers = []\n[workspace.package]\nrust-version = "1.91"\n' ''
    printf 'check_msrv --self-test: PASS (8/8 via cargo metadata)\n'
    exit 0
}

case "${1:-}" in
    -h|--help) printf 'Usage: %s [--check-pins [root] | --self-test | --help]\n' "$0"; exit 2 ;;
    --self-test) self_test ;;
    --check-pins) check_pins "${2:-$REPO_ROOT}"; exit $? ;;
esac

cd "$REPO_ROOT"
check_pins "$REPO_ROOT"
MSRV="$(declared_workspace_msrv Cargo.toml)"
[ -n "$MSRV" ] || die "could not read rust-version from Cargo.toml"
echo "Declared MSRV (Cargo.toml rust-version): $MSRV"
if ! grep -q "^${MSRV}" <<< "$(rustup toolchain list 2>/dev/null)" ; then
    rustup toolchain install "${MSRV}" --profile minimal --no-self-update
fi
cargo "+${MSRV}" check --workspace
