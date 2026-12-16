#!/usr/bin/env bash
# check_msrv.sh — verify workspace member `rust-version.workspace = true` pins
# and that the workspace builds on its DECLARED MSRV (PMAT-MSRV-GATE-001, #8467 KZN-MSRV).
#
# Usage:
#   bash scripts/check_msrv.sh                # full toolchain build check
#   bash scripts/check_msrv.sh --check-pins [dir]  # verify every crates/*/Cargo.toml pins rust-version.workspace = true
#   bash scripts/check_msrv.sh --self-test    # offline self-test (valid, missing, literal, vacuous)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

die() { printf 'check_msrv: error: %s\n' "$*" >&2; exit 2; }

check_pkg_manifest() {
    local f="$1"
    awk '
        /^\[package\]/ { in_pkg = 1; has_pkg = 1; next }
        /^\[/ { in_pkg = 0 }
        in_pkg && /^rust-version\.workspace[[:space:]]*=[[:space:]]*true([[:space:]]|$)/ { ws = 1 }
        in_pkg && /^rust-version[[:space:]]*=/ { lit = 1 }
        END {
            if (!has_pkg) exit 3
            if (!ws) exit 1
            if (lit) exit 2
            exit 0
        }
    ' "$f"
}

check_pins() {
    local root="${1:-$REPO_ROOT}"
    local root_toml="$root/Cargo.toml"
    [ -f "$root_toml" ] || die "root Cargo.toml not found under $root"
    if ! awk '
        /^\[workspace\.package\]/ { in_wp = 1; next }
        /^\[/ { in_wp = 0 }
        in_wp && /^rust-version[[:space:]]*=[[:space:]]*"[0-9]+\.[0-9]+(\.[0-9]+)?"/ { found = 1; exit 0 }
        END { exit(found ? 0 : 1) }
    ' "$root_toml"; then
        printf 'check_msrv: %s lacks [workspace.package] rust-version = "X.Y"\n' "$root_toml" >&2
        return 1
    fi
    local count=0 bad=0 rc f
    # Check root Cargo.toml [package] when root is also a workspace package member.
    rc=0
    check_pkg_manifest "$root_toml" || rc=$?
    if [ "$rc" -ne 3 ]; then
        count=$((count + 1))
        if [ "$rc" -eq 1 ]; then
            printf 'check_msrv: %s [package] lacks `rust-version.workspace = true`\n' "$root_toml" >&2
            bad=$((bad + 1))
        elif [ "$rc" -eq 2 ]; then
            printf 'check_msrv: %s [package] carries a literal `rust-version = ...` beside the workspace pin\n' "$root_toml" >&2
            bad=$((bad + 1))
        fi
    fi
    for f in "$root"/crates/*/Cargo.toml; do
        [ -f "$f" ] || continue
        rc=0
        check_pkg_manifest "$f" || rc=$?
        # Virtual sub-workspaces (no [package] table, e.g. facades/aprender-present/aprender-test)
        if [ "$rc" -eq 3 ]; then
            continue
        fi
        count=$((count + 1))
        if [ "$rc" -eq 1 ]; then
            printf 'check_msrv: %s [package] lacks `rust-version.workspace = true`\n' "$f" >&2
            bad=$((bad + 1))
        elif [ "$rc" -eq 2 ]; then
            printf 'check_msrv: %s [package] carries a literal `rust-version = ...` beside the workspace pin\n' "$f" >&2
            bad=$((bad + 1))
        fi
    done
    [ "$count" -gt 0 ] || die "anti-vacuity: 0 member Cargo.toml manifests found under $root"
    [ "$bad" -eq 0 ] || return 1
    printf 'check_msrv --check-pins: PASS (%s member manifests pinned to rust-version.workspace = true)\n' "$count"
}

self_test() {
    local work_base="${TMPDIR:-/mnt/nvme-raid0/tmp}"
    mkdir -p "$work_base"
    local td
    td=$(mktemp -d "${work_base}/msrv-selftest.XXXXXX")
    trap 'rm -rf -- "${td:-}"' RETURN

    # 1. Valid workspace pin passes.
    mkdir -p "$td/ok/crates/a"
    printf '[workspace.package]\nrust-version = "1.91"\n' > "$td/ok/Cargo.toml"
    printf '[package]\nname = "a"\nrust-version.workspace = true\n' > "$td/ok/crates/a/Cargo.toml"
    check_pins "$td/ok" >/dev/null || die "self-test: valid pin refused"

    # 2. Literal rust-version = "1.75" must fail closed.
    mkdir -p "$td/lit/crates/a"
    printf '[workspace.package]\nrust-version = "1.91"\n' > "$td/lit/Cargo.toml"
    printf '[package]\nname = "a"\nrust-version = "1.75"\n' > "$td/lit/crates/a/Cargo.toml"
    if check_pins "$td/lit" >/dev/null 2>&1; then
        die "self-test: literal rust-version was not refused"
    fi

    # 3. Missing rust-version must fail closed.
    mkdir -p "$td/miss/crates/a"
    printf '[workspace.package]\nrust-version = "1.91"\n' > "$td/miss/Cargo.toml"
    printf '[package]\nname = "a"\n' > "$td/miss/crates/a/Cargo.toml"
    if check_pins "$td/miss" >/dev/null 2>&1; then
        die "self-test: missing rust-version was not refused"
    fi

    # 4. Anti-vacuity: 0 manifests must fail closed.
    mkdir -p "$td/empty/crates"
    printf '[workspace.package]\nrust-version = "1.91"\n' > "$td/empty/Cargo.toml"
    if (check_pins "$td/empty") >/dev/null 2>&1; then
        die "self-test: empty crates dir was not refused"
    fi

    # 5. Literal rust-version beside rust-version.workspace = true must fail closed.
    mkdir -p "$td/both/crates/a"
    printf '[workspace.package]\nrust-version = "1.91"\n' > "$td/both/Cargo.toml"
    printf '[package]\nname = "a"\nrust-version.workspace = true\nrust-version = "1.70"\n' > "$td/both/crates/a/Cargo.toml"
    if check_pins "$td/both" >/dev/null 2>&1; then
        die "self-test: literal rust-version beside workspace pin was not refused"
    fi

    # 6. Missing root [workspace.package] rust-version must fail closed.
    mkdir -p "$td/noroot/crates/a"
    printf '[workspace.package]\nedition = "2021"\n' > "$td/noroot/Cargo.toml"
    printf '[package]\nname = "a"\nrust-version.workspace = true\n' > "$td/noroot/crates/a/Cargo.toml"
    if check_pins "$td/noroot" >/dev/null 2>&1; then
        die "self-test: missing root workspace rust-version was not refused"
    fi

    # 7. Decoy pin under [dependencies] without [package] pin must fail closed.
    mkdir -p "$td/decoy/crates/a"
    printf '[workspace.package]\nrust-version = "1.91"\n' > "$td/decoy/Cargo.toml"
    printf '[package]\nname = "a"\n[dependencies.x]\nrust-version.workspace = true\n' > "$td/decoy/crates/a/Cargo.toml"
    if check_pins "$td/decoy" >/dev/null 2>&1; then
        die "self-test: decoy pin under [dependencies] was not refused"
    fi

    # 8. Root Cargo.toml [package] with literal rust-version = "1.10" must fail closed.
    mkdir -p "$td/rootlit/crates/a"
    printf '[workspace.package]\nrust-version = "1.91"\n[package]\nname = "root"\nrust-version = "1.10"\n' > "$td/rootlit/Cargo.toml"
    printf '[package]\nname = "a"\nrust-version.workspace = true\n' > "$td/rootlit/crates/a/Cargo.toml"
    if check_pins "$td/rootlit" >/dev/null 2>&1; then
        die "self-test: root [package] literal rust-version was not refused"
    fi

    printf 'check_msrv --self-test: PASS (8/8)\n'
    exit 0
}

case "${1:-}" in
    -h|--help)
        printf 'Usage: %s [--check-pins [root] | --self-test | --help]\n' "$0"
        exit 0
        ;;
    --self-test)
        self_test
        ;;
    --check-pins)
        check_pins "${2:-$REPO_ROOT}"
        exit $?
        ;;
esac

cd "$REPO_ROOT"
check_pins "$REPO_ROOT"
MSRV="$(grep -m1 '^rust-version' Cargo.toml | grep -oE '[0-9]+\.[0-9]+(\.[0-9]+)?')"
[ -n "$MSRV" ] || die "could not read rust-version from Cargo.toml"
echo "Declared MSRV (Cargo.toml rust-version): $MSRV"

if ! grep -q "^${MSRV}" <<< "$(rustup toolchain list 2>/dev/null)" ; then
    echo "Installing rust ${MSRV} toolchain ..."
    rustup toolchain install "${MSRV}" --profile minimal --no-self-update
fi

echo "→ cargo +${MSRV} check --workspace"
if cargo "+${MSRV}" check --workspace; then
    echo "✓ workspace builds on its declared MSRV ${MSRV}"
else
    echo "✗ MSRV DRIFT: workspace does NOT build on declared rust-version ${MSRV}." >&2
    exit 1
fi
