#!/usr/bin/env bash
# check_msrv.sh — verify workspace `rust-version.workspace = true` pins and MSRV build (#8467 KZN-MSRV).
# Usage: check_msrv.sh [--check-pins [dir] | --self-test | --help]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
die() { printf 'check_msrv: error: %s\n' "$*" >&2; exit 2; }

check_pkg_manifest() {
    awk '
        /^[[:space:]]*#/ { next }
        /^[[:space:]]*\[/ {
            if ($0 ~ /\\/) { bad = 1 }
            if ($0 ~ /^\[workspace(\.package)?\]([[:space:]]|#|$)/) { has_ws = 1; in_wp = ($0 ~ /^\[workspace\.package\]/); in_pkg = 0; next }
            if ($0 ~ /^\[package\]([[:space:]]|#|$)/) { has_pkg = 1; in_pkg = 1; in_wp = 0; next }
            in_pkg = 0; in_wp = 0; next
        }
        /^[[:space:]]*["'\'']?package["'\'']?[[:space:]]*(=|\.)/ { bad = 1 }
        /rust-version/ {
            if (in_wp && $0 ~ /^rust-version(\.workspace[[:space:]]*=[[:space:]]*true|[[:space:]]*=[[:space:]]*"[0-9]+\.[0-9]+(\.[0-9]+)?")([[:space:]]|#|$)/) { next }
            if (in_pkg && $0 ~ /^rust-version\.workspace[[:space:]]*=[[:space:]]*true([[:space:]]|#|$)/) { ws = 1; next }
            bad = 1
        }
        END {
            if (bad) exit 2
            if (!has_pkg) { if (has_ws) exit 3; exit 1 }
            if (!ws) exit 1
            exit 0
        }
    ' "$1"
}

check_pins() {
    local root="${1:-$REPO_ROOT}" root_toml="$1/Cargo.toml" count=0 bad=0 rc f
    [ -n "${1:-}" ] || root_toml="$REPO_ROOT/Cargo.toml"
    [ -f "$root_toml" ] || die "root Cargo.toml not found under $root"
    awk '
        /^[[:space:]]*\[workspace\.package\][[:space:]]*(#.*)?$/ { in_wp = 1; next }
        /^[[:space:]]*\[/ { in_wp = 0 }
        in_wp && /^[[:space:]]*rust-version[[:space:]]*=[[:space:]]*"[0-9]+\.[0-9]+(\.[0-9]+)?"/ { found = 1; exit 0 }
        END { exit(found ? 0 : 1) }
    ' "$root_toml" || { printf 'check_msrv: %s lacks [workspace.package] rust-version = "X.Y"\n' "$root_toml" >&2; return 1; }
    for f in "$root_toml" "$root"/crates/*/Cargo.toml; do
        [ -f "$f" ] || continue
        rc=0; check_pkg_manifest "$f" || rc=$?
        [ "$rc" -eq 3 ] && continue
        count=$((count + 1))
        if [ "$rc" -eq 1 ]; then printf 'check_msrv: %s [package] lacks `rust-version.workspace = true`\n' "$f" >&2; bad=$((bad + 1))
        elif [ "$rc" -eq 2 ]; then printf 'check_msrv: %s [package] has literal `rust-version = ...`\n' "$f" >&2; bad=$((bad + 1)); fi
    done
    [ "$count" -gt 0 ] || die "anti-vacuity: 0 package Cargo.toml manifests found under $root"
    [ "$bad" -eq 0 ] || return 1
    printf 'check_msrv --check-pins: PASS (%s package manifests pinned)\n' "$count"
}

self_test() {
    local work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}" td; mkdir -p "$work_base"
    td=$(mktemp -d "${work_base}/msrv-selftest.XXXXXX")
    trap 'rm -rf -- "${td:-}"' RETURN
    t() {
        local name="$1" want="$2" root_body="$3" pkg_body="${4:-}" rc=0
        mkdir -p "$td/$name/crates"
        printf '%b' "$root_body" > "$td/$name/Cargo.toml"
        if [ -n "$pkg_body" ]; then mkdir -p "$td/$name/crates/a"; printf '%b' "$pkg_body" > "$td/$name/crates/a/Cargo.toml"; fi
        (check_pins "$td/$name") >/dev/null 2>&1 || rc=$?
        if [ "$want" = 0 ]; then [ "$rc" -eq 0 ] || die "self-test $name: wanted 0, got $rc"
        else [ "$rc" -ne 0 ] || die "self-test $name: expected refusal, got 0"; fi
    }
    local wp='[workspace.package]\nrust-version = "1.91"\n'
    t ok      0 "$wp" '[package]\nname = "a"\nrust-version.workspace = true\n'
    t lit     1 "$wp" '[package]\nname = "a"\nrust-version = "1.75"\n'
    t miss    1 "$wp" '[package]\nname = "a"\n'
    t empty   1 "$wp" ''
    t both    1 "$wp" '[package]\nname = "a"\nrust-version.workspace = true\nrust-version = "1.70"\n'
    t noroot  1 '[workspace.package]\nedition = "2021"\n' '[package]\nname = "a"\nrust-version.workspace = true\n'
    t decoy   1 "$wp" '[package]\nname = "a"\n[dependencies.x]\nrust-version.workspace = true\n'
    t rootlit 1 "${wp}[package]\nname = \"r\"\nrust-version = \"1.10\"\n" '[package]\nname = "a"\nrust-version.workspace = true\n'
    t indquot 1 "$wp" '[package]\nname = "a"\nrust-version.workspace = true\n  "rust-version" = "1.70"\n'
    t spcpkg  1 "$wp" '[ package ]\nname = "a"\nrust-version = "1.10"\n'
    t inlpkg  1 "$wp" 'package = { name = "a", rust-version = "1.10" }\n'
    t dotws   1 "$wp" '[workspace.metadata]\nx = 1\npackage.rust-version = "1.10"\n'
    t uesc    1 "$wp" '["\\u0070ackage"]\nname = "a"\nrust-version = "1.10"\n'
    printf 'check_msrv --self-test: PASS (13/13)\n'
    exit 0
}

case "${1:-}" in
    -h|--help) printf 'Usage: %s [--check-pins [root] | --self-test | --help]\n' "$0"; exit 2 ;;
    --self-test) self_test ;;
    --check-pins) check_pins "${2:-$REPO_ROOT}"; exit $? ;;
esac

cd "$REPO_ROOT"
check_pins "$REPO_ROOT"
MSRV="$(grep -m1 '^rust-version' Cargo.toml | grep -oE '[0-9]+\.[0-9]+(\.[0-9]+)?')"
[ -n "$MSRV" ] || die "could not read rust-version from Cargo.toml"
echo "Declared MSRV (Cargo.toml rust-version): $MSRV"
if ! grep -q "^${MSRV}" <<< "$(rustup toolchain list 2>/dev/null)" ; then
    rustup toolchain install "${MSRV}" --profile minimal --no-self-update
fi
cargo "+${MSRV}" check --workspace
